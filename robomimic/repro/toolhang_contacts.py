"""ToolHang: at each demo's first credited state, list every robot-tool contact
(the checker only looks at the two fingerpad geoms) and the contact forces,
expressed as a fraction of the tool's weight.

Usage: python -B toolhang_contacts.py
Writes results/tool_hang_contacts_first.csv
"""
import csv
import os

import h5py
import mujoco
import numpy as np
import pandas as pd

from common import OUT_ROOT, Probe, dataset_path, make_env, reset_to


def main():
    env, _ = make_env("tool_hang")
    raw = env.env
    f = h5py.File(dataset_path("tool_hang"), "r")
    demos = pd.read_csv(os.path.join(OUT_ROOT, "tool_hang_demos.csv"))
    rows = []
    p = None
    for _, row in demos.iterrows():
        dk = row["demo"]
        k = int(row["first_succ_state"])
        g = f["data"][dk]
        states = g["states"][()]
        if reset_to(env, states[0], g.attrs["model_file"]) or p is None:
            p = Probe(env, "tool_hang")
            m = raw.sim.model._model
            tool_body = p.obj_body["tool"]
            # all bodies in the tool subtree
            sub = [b for b in range(m.nbody) if b == tool_body or m.body_rootid[b] == m.body_rootid[tool_body]]
            tool_mass = float(sum(m.body_mass[b] for b in sub))
            weight = tool_mass * 9.81
        reset_to(env, states[k])
        d = raw.sim.data._data
        m = raw.sim.model._model
        robot = set().union(*p.robot_geoms)
        pads = set().union(*p.pad_geoms)
        tool = p.obj_geoms["tool"]
        names = set()
        fz_up = 0.0
        fnorm = 0.0
        pad_touch = False
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in robot and g2 in tool) or (g2 in robot and g1 in tool):
                rg = g1 if g1 in robot else g2
                names.add(m.geom(rg).name)
                pad_touch |= rg in pads
                fr = np.zeros(6)
                mujoco.mj_contactForce(m, d, i, fr)
                # contact frame row 0 is the normal; world force on geom2 is frame^T @ f
                world = c.frame.reshape(3, 3).T @ fr[:3]
                # force applied BY robot ON tool
                on_tool = world if g2 in tool else -world
                fz_up += on_tool[2]
                fnorm += abs(fr[0])
        rows.append(dict(demo=dk, k=k, robot_tool_geoms="|".join(sorted(names)), n_geoms=len(names),
                         pad_touch=int(pad_touch), normal_force_N=round(fnorm, 4),
                         robot_lift_force_N=round(fz_up, 4), tool_weight_N=round(weight, 4),
                         lift_frac_of_weight=round(fz_up / weight, 4), succ=int(raw._check_success())))
    out = os.path.join(OUT_ROOT, "tool_hang_contacts_first.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    df = pd.DataFrame(rows)
    t = df[df.n_geoms > 0]
    print("demos with robot-tool contact at first credit:", len(t), "of", len(df))
    print(t.robot_tool_geoms.value_counts().to_string())
    print("lift fraction of tool weight (robot->tool +z):", t.lift_frac_of_weight.describe().round(3).to_dict())
    print("tool weight N:", df.tool_weight_N.iloc[0])


if __name__ == "__main__":
    main()
