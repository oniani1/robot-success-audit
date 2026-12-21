"""Read original demo arrays from cached HDF5 ranges. Never fetch missing bytes."""
import csv
import itertools
import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import h5py
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, "../libero")
from fetch import Ranges, TASKS

class Cached(Ranges):
    def __init__(self, name):
        self.directory = Path("../libero/cache", name)
        self.size = int((self.directory / "size").read_text())
        self.pos = 0
        self.blocks = [(int(p.name.split("-")[0]), p.read_bytes())
                       for p in self.directory.glob("[0-9]*-[0-9]*")]

    def block(self, start, length):
        raise EOFError(f"Range absent at {start} in {self.directory}")


def model(xml):
    root = ET.fromstring(xml)
    for el in list(root):
        if el.tag not in ("worldbody", "compiler", "option"):
            root.remove(el)
    for el in root.iter():
        el.attrib.pop("material", None)
        for child in list(el):
            if "mesh" in child.attrib or child.tag in ("camera", "light"):
                el.remove(child)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def read(demo):
    s = demo["states"][:]
    assert np.allclose(np.diff(s[:, 0]), .05)
    for key in ("rewards", "dones"):
        assert np.array_equal(demo[key][:], np.arange(len(s)) == len(s)-1)
    m = model(demo.attrs["model_file"])
    assert s.shape[1] == 1 + m.nq + m.nv
    return m, s[:, 1:1+m.nq]


def rot(q):
    return Rotation.from_quat(q, scalar_first=True).as_matrix()


signs = np.array(list(itertools.product([-1, 1], repeat=3)))


def vertices(g):
    assert g.type[0] == mj.mjtGeom.mjGEOM_BOX
    return g.pos + (signs * g.size) @ rot(g.quat).T


def book(task, i, demo):
    m, q = read(demo)
    slot = task.rstrip("2")
    c = m.body("desk_caddy_1_main")
    assert not c.jntnum[0] and c.parentid[0] == 0
    R = rot(c.quat)
    assert np.allclose(R, np.diag([-1,-1,1]))
    b = m.geom("black_book_1_g1")
    j = m.joint("black_book_1_joint0")
    assert j.type[0] == mj.mjtJoint.mjJNT_FREE and b.bodyid[0] == m.jnt_bodyid[j.id]
    k = j.qposadr[0]
    origin = (q[:, k:k+3] - c.pos) @ R
    corners = origin[:, None, :] + vertices(b) @ rot(q[:, k+3:k+7]).transpose(0,2,1) @ R
    bottom = corners[:,:,2].min(axis=1)
    site = m.site(f"desk_caddy_1_{slot}_contain_region")
    assert site.bodyid == c.id
    bound = abs(rot(site.quat) @ site.size)
    delta = origin - site.pos
    hit = ((delta < bound) & (delta > -bound - [0,0,.01])).all(axis=1)
    local = delta @ rot(site.quat)
    assert np.array_equal(hit, (abs(local) < site.size).all(1) | (
        (abs(delta[:,:2]) < bound[:2]).all(1) & (delta[:,2] <= -bound[2]) & (delta[:,2] > -bound[2]-.01)))
    ids = np.flatnonzero(hit)
    f = ids[0]
    assert hit[-1]
    def height(num):
        g = m.geom(f"desk_caddy_1_g{num}")
        assert g.bodyid == c.id
        return vertices(g)[:,2].max()
    divider, wall = height(5), height(4 if slot=="back" else 8)
    assert np.allclose([divider, wall, site.pos[2]+bound[2]],
                       [.09865, .16829, .14604] if slot=="back" else [.09865, .07407, .07649])
    gap = 1000*(bottom - divider)
    d = mj.MjData(m)
    pads, contact, dist, touches = [], [], [], []
    caddy = np.flatnonzero((m.geom_bodyid == c.id) & (m.geom_contype != 0))
    for t in ids:
        d.qpos[:] = q[t]
        mj.mj_fwdPosition(m,d)
        assert np.allclose((d.geom(b.id).xpos-c.pos) @ R, corners[t].mean(0))
        others = {int(x+y-b.id) for x,y in d.contact.geom if b.id in (x,y)}
        pads.append(sum("_pad_collision" in m.geom(a).name for a in others))
        contact.append(bool(others.intersection(caddy)))
        if contact[-1]:
            touches.append(str(t) + "-" + "+".join(sorted(m.geom(a).name.split("_")[-1] for a in others.intersection(caddy))))
        dist.append(min(mj.mj_geomDistance(m,d,b.id,int(a),.25,None) for a in caddy)*1000)
    return dict(task=task,demo=i,frames=len(q),first=f,hits=len(ids),loss=len(q)-f-len(ids),
                first_mm=gap[f],end_mm=gap[-1],min_mm=gap[hit].min(),
                own_wall_mm=1000*(bottom[f]-wall), cap76=int(any(hit & (origin[:,2]<.07649))),
                first_pads=pads[0],end_pads=pads[-1],min_pads=min(pads),
                first_contact=int(contact[0]),end_contact=int(contact[-1]),any_contact=int(any(contact)),
                min_distance_mm=min(dist),last11=int(hit[-11:].all()),
                contacts=" ".join(touches))


def run(task, fn):
    with h5py.File(Cached(task), "r") as hf:
        data = hf["data"]
        assert len(data)==50 and data.attrs["bddl_file_name"].endswith(TASKS[task]+".bddl")
        assert json.loads(data.attrs["problem_info"])["language_instruction"] == TASKS[task].split("SCENE")[1].split("_",1)[1].replace("_"," ")
        return [fn(task,i,data[f"demo_{i}"]) for i in range(50)]


if __name__ == "__main__":
    with open("depth.csv","w",newline="") as out:
        for task in ["back","front","back2","front2"]:
            rows = run(task,book)
            if task=="back":
                writer = csv.DictWriter(out,rows[0])
                writer.writeheader()
            writer.writerows(rows)
            print(task, sum(r["frames"] for r in rows), "frames, median", round(np.median([r["first_mm"] for r in rows]), 2))
            print("first>0, end>0, minimum>5, above outer, passes cap, last 11",
                  *(sum(int(r[k]>v) for r in rows) for k,v in
                    [("first_mm",0),("end_mm",0),("min_mm",5),("own_wall_mm",0),("cap76",0),("last11",0)]))
            for when in ("end","all"):
                print(when, [r["demo"] for r in rows if r["min_mm"]>5 and
                       r["end_pads" if when=="end" else "min_pads"]==2 and
                       not r["end_contact" if when=="end" else "any_contact"]])

