"""Experiment 1: is any LIBERO goal satisfied at, or shortly after, a fixed initial state?

Protocol mirrors the common VLA evaluation loop (OpenVLA run_libero_eval.py): reset, set the
fixed init state, then hold still with [0,0,0,0,0,0,-1]. LIBERO's env.step returns
done = _check_success() evaluated right after mj_step, which is what we record.

usage: initscan.py OUT.csv WAIT LONG NLONG suite:index [suite:index ...]
"""
import csv
import os
import sys
import time

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_shim as L  # noqa: E402

out, wait, long_n, n_long = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
specs = sys.argv[5:]
all_tasks = {s: L.suite_tasks(s) for s in {x.split(":")[0] for x in specs}}

fields = ["suite", "index", "task", "init", "seed", "goal", "succ_t0", "pred_t0", "succ_steps",
          "first_succ", "pred_wait", "max_xy_disp_mm", "max_disp_obj", "long_first_succ",
          "long_end_succ", "pred_long", "fixture_xy", "pen_t0_mm", "pen_pair", "badqacc"]
new = not os.path.exists(out)
fh = open(out, "a", newline="")
w = csv.DictWriter(fh, fieldnames=fields)
if new:
    w.writeheader()

for spec in specs:
    suite, idx = spec.split(":")
    t = all_tasks[suite][int(idx)]
    t0 = time.time()
    # hard_reset=False only skips recompiling the XML each episode; reset() still re-samples
    # placements, and set_init_state then overwrites qpos/qvel exactly as in evaluation.
    env = L.ControlEnv(bddl_file_name=t["bddl"], has_offscreen_renderer=False,
                       use_camera_obs=False, hard_reset=False)
    E = env.env
    goal = E.parsed_problem["goal_state"]
    inits = L.load_init_states(t["init"])
    objs = list(E.objects_dict.keys())
    fixtures = [f for f in E.fixtures_dict.keys()]

    def preds():
        return "".join("1" if E._eval_predicate(g) else "0" for g in goal)

    def opos():
        return np.array([E.sim.data.body_xpos[E.obj_body_id[o]].copy() for o in objs])

    for i in range(min(len(inits), int(os.environ.get("NINIT", "50")))):
        seed = 100000 * L.SUITES.index(suite) + 1000 * int(idx) + i
        np.random.seed(seed)
        env.reset()
        env.set_init_state(inits[i])
        fx = ";".join(f"{f}={E.sim.data.body_xpos[E.obj_body_id[f]][0]:.4f},{E.sim.data.body_xpos[E.obj_body_id[f]][1]:.4f}"
                      for f in fixtures if f in E.obj_body_id)
        m_, d_ = E.sim.model._model, E.sim.data._data
        pen, pair = 0.0, ""
        for ci in range(d_.ncon):
            con = d_.contact[ci]
            b1 = mujoco.mj_id2name(m_, mujoco.mjtObj.mjOBJ_BODY, m_.geom_bodyid[con.geom1]) or ""
            b2 = mujoco.mj_id2name(m_, mujoco.mjtObj.mjOBJ_BODY, m_.geom_bodyid[con.geom2]) or ""
            if -con.dist > pen and not any(x.startswith(("robot0", "gripper0", "mount0")) for x in (b1, b2)):
                pen, pair = -con.dist, f"{b1}|{b2}"
        bq0 = int(d_.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
        p0 = opos()
        row = dict(suite=suite, index=idx, task=t["name"], init=i, seed=seed, goal=str(goal),
                   succ_t0=int(E._check_success()), pred_t0=preds(), fixture_xy=fx)
        steps = []
        disp = np.zeros(len(objs))
        for k in range(wait):
            _, _, done, _ = env.step(L.DUMMY_OPENVLA)
            steps.append("1" if done else "0")
            disp = np.maximum(disp, np.linalg.norm((opos() - p0)[:, :2], axis=1))
        row["succ_steps"] = "".join(steps)
        row["pen_t0_mm"] = f"{1000 * pen:.2f}"
        row["pen_pair"] = pair
        row["badqacc"] = int(d_.warning[mujoco.mjtWarning.mjWARN_BADQACC].number) - bq0
        row["first_succ"] = (steps.index("1") + 1) if "1" in steps else ""
        row["pred_wait"] = preds()
        j = int(np.argmax(disp)) if len(objs) else 0
        row["max_xy_disp_mm"] = f"{1000 * disp[j]:.2f}" if len(objs) else ""
        row["max_disp_obj"] = objs[j] if len(objs) else ""
        if i < n_long:
            first = ""
            for k in range(wait, long_n):
                _, _, done, _ = env.step(L.DUMMY_OPENVLA)
                if done and first == "" and "1" not in steps:
                    first = k + 1
            row["long_first_succ"] = first
            row["long_end_succ"] = int(done)
            row["pred_long"] = preds()
        w.writerow(row)
        fh.flush()
    env.close()
    print(f"{spec} {t['name'][:60]} done in {time.time() - t0:.0f}s", flush=True)
fh.close()


