"""Re-run init states whose objects moved > THRESH mm during the hold-still wait, under the
MuJoCo version of the interpreter running this script. Records penetration at t0, every
object's displacement after WAIT steps, whether it left the table top, and goal objects.

usage: rerun_flagged.py SCAN_CSV[,SCAN_CSV...] OUT.csv THRESH_MM WAIT
"""
import csv
import os
import sys
from collections import defaultdict

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_shim as L  # noqa: E402

scans, out, thresh, wait = sys.argv[1].split(","), sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
flag = defaultdict(list)
for p in scans:
    for r in csv.DictReader(open(p, newline="", encoding="utf-8-sig")):
        if float(r["max_xy_disp_mm"] or 0) > thresh:
            flag[(r["suite"], int(r["index"]))].append((int(r["init"]), int(r["seed"])))
rows = []
for (suite, idx), eps in sorted(flag.items()):
    t = L.suite_tasks(suite)[idx]
    env = L.ControlEnv(bddl_file_name=t["bddl"], has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    E = env.env
    m, d = E.sim.model._model, E.sim.data._data
    inits = L.load_init_states(t["init"])
    goal_objs = {a for g in E.parsed_problem["goal_state"] for a in g[1:] if a in E.objects_dict}
    objs = list(E.objects_dict)
    for i, seed in eps:
        np.random.seed(seed)
        env.reset()
        env.set_init_state(inits[i])
        pen, pair = 0.0, ""
        for ci in range(d.ncon):
            c = d.contact[ci]
            b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or ""
            b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or ""
            if -c.dist > pen and not any(x.startswith(("robot0", "gripper0", "mount0")) for x in (b1, b2)):
                pen, pair = -c.dist, f"{b1}|{b2}"
        p0 = {o: E.sim.data.body_xpos[E.obj_body_id[o]].copy() for o in objs}
        z_table = min(p[2] for p in p0.values())
        bq0 = int(d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
        for k in range(wait):
            env.step(L.DUMMY_OPENVLA)
        for o in objs:
            p1 = E.sim.data.body_xpos[E.obj_body_id[o]]
            disp = float(np.linalg.norm((p1 - p0[o])[:2]))
            if disp * 1000 > thresh:
                rows.append(dict(mujoco=mujoco.__version__, suite=suite, index=idx, task=t["name"], init=i, seed=seed,
                                 object=o, goal_object=int(o in goal_objs), xy_disp_mm=round(1000 * disp, 1),
                                 z_end=round(float(p1[2]), 3), dz_mm=round(1000 * float(p1[2] - p0[o][2]), 1),
                                 pen_t0_mm=round(1000 * pen, 2), pen_pair=pair,
                                 badqacc=int(d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number) - bq0))
    env.close()
    print(suite, idx, len(eps), "episodes", flush=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["none"])
    w.writeheader()
    w.writerows(rows)
