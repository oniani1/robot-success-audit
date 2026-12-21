"""Why is an object ejected right after set_init_state? Report deepest contacts at t=0 and
the object's trajectory, for several reset seeds (fixture placement) of the same init state.

usage: explode_probe.py suite index object init [seeds...]
"""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_shim as L  # noqa: E402

suite, idx, obj, init = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
seeds = [int(s) for s in sys.argv[5:]] or [0, 1, 2]
t = L.suite_tasks(suite)[idx]
env = L.ControlEnv(bddl_file_name=t["bddl"], has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
E = env.env
m, d = E.sim.model._model, E.sim.data._data
inits = L.load_init_states(t["init"])
ob = E.obj_body_id[obj]


def gname(g):
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
    return f"{n or g}@{b}"


for s in seeds:
    np.random.seed(s)
    env.reset()
    env.set_init_state(inits[init])
    fx = {f: np.round(E.sim.data.body_xpos[E.obj_body_id[f]][:2], 4).tolist() for f in E.fixtures_dict if f in E.obj_body_id}
    cons = sorted([(d.contact[i].dist, gname(d.contact[i].geom1), gname(d.contact[i].geom2)) for i in range(d.ncon)])[:5]
    print(f"seed {s} fixtures {fx}")
    print("  deepest contacts at t0:", [(round(c[0] * 1000, 2), c[1], c[2]) for c in cons])
    p0 = E.sim.data.body_xpos[ob].copy()
    traj, resets = [], []
    w0 = int(d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
    for k in range(int(os.environ.get("NSTEP", "15"))):
        env.step(L.DUMMY_OPENVLA)
        traj.append(np.linalg.norm(E.sim.data.body_xpos[ob] - p0))
        wn = int(d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
        if wn > w0:
            dof = int(d.warning[mujoco.mjtWarning.mjWARN_BADQACC].lastinfo)
            jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.dof_jntid[dof]))
            resets.append((k + 1, dof, jn))
            w0 = wn
    print("  mujoco", mujoco.__version__, "bad-QACC resets (step, dof, joint):", resets)
    print("  displacement mm by step:", [round(1000 * x, 1) for x in traj])
    print("  final pos", np.round(E.sim.data.body_xpos[ob], 3), "success", E._check_success())
env.close()
