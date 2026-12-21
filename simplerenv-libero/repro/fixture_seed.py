"""Does a 'fixed' LIBERO initial state fix the scene? Fixtures vs objects across reset seeds.

For each task and init state, reset with several global-NumPy seeds (as evaluation scripts do
via env.seed / np.random.seed), set the same init state, hold still for WAIT steps with the
OpenVLA dummy action, and record: fixture body poses, the target object's pose in the frame of
the fixture it starts on, its tilt, and the goal predicates.

usage: fixture_seed.py OUT.csv WAIT NSEEDS NINIT suite:index:object:fixture [...]
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_shim as L  # noqa: E402

out, wait, nseeds, ninit = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
specs = [s.split(":") for s in sys.argv[5:]]
rows = []
for suite, idx, obj, fix in specs:
    t = L.suite_tasks(suite)[int(idx)]
    env = L.ControlEnv(bddl_file_name=t["bddl"], has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    E = env.env
    inits = L.load_init_states(t["init"])
    ob, fb = E.obj_body_id[obj], E.obj_body_id[fix]
    for i in range(ninit):
        for s in range(nseeds):
            np.random.seed(s)
            env.reset()
            env.set_init_state(inits[i])
            p_obj0 = E.sim.data.body_xpos[ob].copy()
            R0 = E.sim.data.body_xmat[ob].reshape(3, 3).copy()
            up = int(np.argmax(np.abs(R0[2, :])))
            sgn = np.sign(R0[2, up])
            for k in range(wait):
                env.step(L.DUMMY_OPENVLA)
            fpos = E.sim.data.body_xpos[fb].copy()
            fR = E.sim.data.body_xmat[fb].reshape(3, 3).copy()
            opos = E.sim.data.body_xpos[ob].copy()
            oR = E.sim.data.body_xmat[ob].reshape(3, 3)
            rel = fR.T @ (opos - fpos)
            # GSO meshes are y-up (rotated 90 deg about x when placed), so measure tilt of the body
            # axis that pointed up in the init state rather than of body z.
            tilt = np.degrees(np.arccos(np.clip(sgn * oR[2, up], -1, 1)))
            rows.append(dict(suite=suite, index=idx, task=t["name"], object=obj, fixture=fix, init=i, seed=s,
                             fix_x=fpos[0], fix_y=fpos[1], obj0_x=p_obj0[0], obj0_y=p_obj0[1],
                             obj_x=opos[0], obj_y=opos[1], obj_z=opos[2], rel_x=rel[0], rel_y=rel[1], rel_z=rel[2],
                             zaxis_tilt_deg=tilt, success=int(E._check_success())))
        print(suite, idx, "init", i, "done", flush=True)
    env.close()
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
