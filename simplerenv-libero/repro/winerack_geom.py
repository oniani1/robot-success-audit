"""Wine-rack goal (LIBERO-Goal task 9): where does SiteObject.under() accept the bottle?

under() maps the world offset d with R (site-to-world) instead of R.T before comparing it
with the site half-sizes. For the rack's top_region site, which is tilted ~62.5 deg about x,
R != R.T, so the accepted slab is not the drawn slab. This script reports, for every
saved state of the 50 released demos: the official verdict (LIBERO code path), the verdict
with R.T, and rack-bottle contact.

usage: winerack_geom.py DEMOROOT OUT.csv
"""
import csv
import os
import re
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_shim as L  # noqa: E402

root, out = sys.argv[1], sys.argv[2]
t = L.suite_tasks("libero_goal")[9]
env = L.ControlEnv(bddl_file_name=t["bddl"], has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
env.reset()
E = env.env
m, dta = E.sim.model._model, E.sim.data._data
site = E.object_sites_dict["wine_rack_1_top_region"]
S = E.object_states_dict["wine_rack_1_top_region"]
size = np.array(site.size, float)
bottle_bid = E.obj_body_id["wine_bottle_1"]
fix_bodies = {f: E.sim.model.body_name2id(E.fixtures_dict[f].root_body) for f in E.fixtures_dict}
print("site size", size, "site quat (local)", site.site_quat)


def place_fixtures(xml):
    for f, bid in fix_bodies.items():
        name = E.fixtures_dict[f].root_body
        tag = re.search(r'<body[^>]*name="%s"[^>]*>' % re.escape(name), xml).group(0)
        E.sim.model.body_pos[bid] = np.array(re.search(r'pos="([^"]+)"', tag).group(1).split(), float)
        q = re.search(r'quat="([^"]+)"', tag)
        E.sim.model.body_quat[bid] = np.array(q.group(1).split(), float) if q else np.array([1, 0, 0, 0.0])


def verdicts():
    p = E.sim.data.get_site_xpos("wine_rack_1_top_region").copy()
    R = E.sim.data.get_site_xmat("wine_rack_1_top_region").copy()
    o = E.sim.data.body_xpos[bottle_bid].copy()
    d = o - p
    bug, loc = R @ d, R.T @ d

    def inside(v):
        return bool(size[2] - 0.005 < v[2] < size[2] + 0.10 and np.all(np.abs(v[:2]) < size[:2]))

    contact = E.check_contact(E.get_object("wine_rack_1"), E.get_object("wine_bottle_1"))
    official = E._check_success()
    return official, inside(bug), inside(loc), contact, loc, bug


rows = []
ddir = os.path.join(root, "libero_goal", t["name"])
files = sorted([f for f in os.listdir(ddir) if f.endswith(".npz")], key=lambda s: int(s[5:-4]))
for fname in files:
    z = np.load(os.path.join(ddir, fname))
    place_fixtures(str(z["model_file"]))
    st = z["states"]
    first = {"official": None, "fixed": None}
    for j, s in enumerate(st):
        E.sim.set_state_from_flattened(s)
        q = s[1:1 + m.nq].copy()
        mujoco.mj_integratePos(m, q, s[1 + m.nq:1 + m.nq + m.nv], -m.opt.timestep)
        dta.qpos[:] = q  # pre-integration configuration (what _check_success sees during eval)
        E.sim.forward()
        off, bugin, locin, con, loc, bug = verdicts()
        assert off == (bugin and con), (fname, j)
        if off and first["official"] is None:
            first["official"] = j
        if locin and con and first["fixed"] is None:
            first["fixed"] = j
        if j == len(st) - 1:
            rows.append(dict(demo=fname[:-4], n=len(st), official_end=int(off), fixed_end=int(locin and con),
                             contact_end=int(con), first_official=first["official"], first_fixed=first["fixed"],
                             loc_x=loc[0], loc_y=loc[1], loc_z=loc[2], bug_x=bug[0], bug_y=bug[1], bug_z=bug[2]))
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
R = E.sim.data.get_site_xmat("wine_rack_1_top_region")
print("site world R=\n", np.round(R, 4))
print("angle between R and R.T (deg):", np.degrees(np.arccos(np.clip((np.trace(R @ R) - 1) / 2, -1, 1))))
print("demos", len(rows), "official pass at end", sum(r["official_end"] for r in rows),
      "fixed-transform pass at end", sum(r["fixed_end"] for r in rows))
for r in rows[:50]:
    print(r["demo"], r["official_end"], r["fixed_end"], "loc", np.round([r["loc_x"], r["loc_y"], r["loc_z"]], 3),
          "bug", np.round([r["bug_x"], r["bug_y"], r["bug_z"]], 3))
env.close()
