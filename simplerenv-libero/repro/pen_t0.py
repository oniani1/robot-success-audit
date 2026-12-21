"""Penetration between non-robot bodies in each stored init state (after set_init_state, no step).

usage: pen_t0.py OUT.csv suite:index [...]
"""
import csv
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_shim as L  # noqa: E402

rows = []
for spec in sys.argv[2:]:
    suite, idx = spec.split(":")
    t = L.suite_tasks(suite)[int(idx)]
    env = L.ControlEnv(bddl_file_name=t["bddl"], has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    E = env.env
    m, d = E.sim.model._model, E.sim.data._data
    inits = L.load_init_states(t["init"])
    np.random.seed(0)
    env.reset()
    for i in range(len(inits)):
        env.set_init_state(inits[i])
        worst = {}
        for ci in range(d.ncon):
            c = d.contact[ci]
            b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or ""
            b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or ""
            if any(x.startswith(("robot0", "gripper0", "mount0")) for x in (b1, b2)):
                continue
            key = "|".join(sorted((b1, b2)))
            worst[key] = max(worst.get(key, 0.0), -c.dist)
        for key, pen in worst.items():
            if pen > 0.0005:
                rows.append(dict(suite=suite, index=idx, task=t["name"], init=i, pair=key, pen_mm=round(1000 * pen, 2)))
    env.close()
    print(spec, "done", flush=True)
with open(sys.argv[1], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["suite", "index", "task", "init", "pair", "pen_mm"])
    w.writeheader()
    w.writerows(rows)
by = {}
for r in rows:
    by.setdefault((r["suite"], r["index"], r["pair"]), []).append(r["pen_mm"])
for k, v in sorted(by.items()):
    print(k, f"{len(v)}/50 init states, max {max(v)} mm, median {np.median(v):.2f} mm")
