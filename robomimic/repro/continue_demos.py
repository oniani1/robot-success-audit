"""Continue PH demonstrations from their first credited state (or the last saved
state) under scripted interventions, using the pinned robosuite 1.4.1 env and
its own OSC controller.

Modes (all 20 Hz env steps, zero arm delta unless stated):
  hold  : keep the last recorded gripper command
  open  : command the gripper open
  away  : teleport every robot to its frame-0 joint configuration, zero its
          velocities, gripper open (a diagnostic, physically impossible move)
  ghost : switch off collisions of every robot geom (contype/conaffinity 0),
          gripper open: the cleanest 'robot removed' test
  carry : keep the gripper closed and move the end effector straight up
          2.5 cm per step for 8 steps, then hold (a never-release policy)

Before the interventions, one live env.step from saved state k-1 with the
recorded action k-1 checks the reconstruction against the checker's own
moment (contacts in MuJoCo are computed before the last 2 ms integration).

Usage: python -B continue_demos.py <task> [first|final] [seconds] [mode,mode,...]
Writes results/<task>_continue_<start>.csv
"""
import csv
import os
import sys

import h5py
import numpy as np
import pandas as pd

from common import OUT_ROOT, Probe, dataset_path, make_env, reset_to

SUBSTEPS = 25


def gripper_state(actions_upto, arm_index):
    """Panda gripper's internal current_action after replaying recorded gripper
    commands (robosuite updates it every 2 ms substep at speed 0.01)."""
    ca = np.zeros(2)
    col = 6 if arm_index == 0 else 13
    for a in actions_upto:
        s = np.sign(a[col])
        for _ in range(SUBSTEPS):
            ca = np.clip(ca + np.array([-1.0, 1.0]) * 0.01 * s, -1.0, 1.0)
    return ca


def restore(env, p, states, actions, k, model):
    reset_to(env, states[k], model)
    raw = env.env
    for i, r in enumerate(raw.robots):
        r.gripper.current_action = gripper_state(actions[:k], i)
        r.controller.update(force=True)
        r.controller.reset_goal()


def main_obj(task):
    return {"lift": "cube", "can": "can", "square": "nut", "tool_hang": "tool", "transport": "payload"}[task]


def run(task, start="first", seconds=2.0, modes=("hold", "open", "away", "carry")):
    env, _ = make_env(task)
    raw = env.env
    f = h5py.File(dataset_path(task), "r")
    demos = pd.read_csv(os.path.join(OUT_ROOT, f"{task}_demos.csv"))
    n_arm = len(raw.robots)
    adim = 7 * n_arm
    nsteps = int(round(seconds * 20))
    obj = main_obj(task)
    rows = []
    p = None
    for _, row in demos.iterrows():
        dk = row["demo"]
        g = f["data"][dk]
        states = g["states"][()]
        actions = g["actions"][()]
        model = g.attrs["model_file"]
        k = int(row["first_succ_state"]) if start == "first" else len(states) - 1
        if k < 1:
            continue
        reloaded = reset_to(env, states[0], model)
        if reloaded or p is None:
            p = Probe(env, task)
        robot_q0 = [np.array(states[0][1:][r._ref_joint_pos_indexes]) for r in raw.robots]
        allrobot = set().union(*p.robot_geoms)
        og = p.obj_geoms[obj]

        # live one-step check of the checker's moment
        restore(env, p, states, actions, k - 1, None)
        raw.step(actions[k - 1])
        live_succ = bool(raw._check_success())
        live_obj = p.obj_pos(obj)
        reset_to(env, states[k])
        recon_succ = bool(raw._check_success())
        recon_obj = p.obj_pos(obj)
        step_err_mm = float(np.linalg.norm(live_obj - recon_obj) * 1000)

        for mode in modes:
            restore(env, p, states, actions, k, None)
            z0 = p.obj_pos(obj).copy()
            if mode == "away":
                for i, r in enumerate(raw.robots):
                    raw.sim.data.qpos[r._ref_joint_pos_indexes] = robot_q0[i]
                    raw.sim.data.qvel[r._ref_joint_vel_indexes] = 0.0
                    raw.sim.data.qvel[r._ref_gripper_joint_vel_indexes] = 0.0
                raw.sim.forward()
                for r in raw.robots:
                    r.controller.update(force=True)
                    r.controller.reset_goal()
            m = raw.sim.model._model
            saved_col = None
            if mode == "ghost":
                ids = np.array(sorted(allrobot))
                saved_col = (m.geom_contype[ids].copy(), m.geom_conaffinity[ids].copy())
                m.geom_contype[ids] = 0
                m.geom_conaffinity[ids] = 0
                raw.sim.forward()
            away_touch = p.touching([tuple(x) for x in p.contacts()], allrobot, set().union(*p.obj_geoms.values()))
            succ_trace = []
            touch_trace = []
            for s in range(nsteps):
                a = np.zeros(adim)
                for i in range(n_arm):
                    gcol = 6 + 7 * i
                    if mode == "hold":
                        a[gcol] = actions[k - 1][gcol]
                    elif mode in ("open", "away", "ghost"):
                        a[gcol] = -1.0
                    elif mode == "carry":
                        a[gcol] = 1.0
                        if s < 8:
                            a[2 + 7 * i] = 0.5
                raw.step(a)
                succ_trace.append(bool(raw._check_success()))
                touch_trace.append(p.touching([tuple(x) for x in p.contacts()], allrobot, og))
            if saved_col is not None:
                m.geom_contype[ids], m.geom_conaffinity[ids] = saved_col
                raw.sim.forward()
            st = np.array(succ_trace)
            rows.append(dict(
                demo=dk, start=start, k=k, mode=mode, recon_succ_k=int(recon_succ), live_succ_k=int(live_succ),
                live_step_obj_err_mm=round(step_err_mm, 3),
                succ_end=int(st[-1]), succ_1s=int(st[min(19, nsteps - 1)]), frac_succ=round(float(st.mean()), 3),
                ever_fail=int((~st).any()), first_fail_step=int(np.flatnonzero(~st)[0]) + 1 if (~st).any() else -1,
                obj_dz_mm=round(float((p.obj_pos(obj)[2] - z0[2]) * 1000), 2),
                obj_disp_mm=round(float(np.linalg.norm(p.obj_pos(obj) - z0) * 1000), 2),
                robot_touch_end=int(touch_trace[-1]), away_start_touch=int(away_touch),
            ))
        if len(rows) % 100 == 0:
            print(task, dk, flush=True)
    out = os.path.join(OUT_ROOT, f"{task}_continue_{start}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, len(rows))


if __name__ == "__main__":
    task = sys.argv[1]
    start = sys.argv[2] if len(sys.argv) > 2 else "first"
    seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    modes = sys.argv[4].split(",") if len(sys.argv) > 4 else ("hold", "open", "away", "carry")
    run(task, start, seconds, modes)
