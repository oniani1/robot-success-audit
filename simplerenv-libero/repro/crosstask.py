"""Experiment 2: does a LIBERO-Goal demonstration of task A satisfy task B's goal?

All 10 LIBERO-Goal BDDLs share objects, fixtures, regions and the 79-d state layout
(goal_scene_check.py), so one env evaluates every goal. Each saved demo state is restored
with the demo's own fixture poses (parsed from its model XML) and every goal is evaluated
at two moments: the saved configuration, and the pre-integration configuration that
LIBERO's _check_success actually sees (q - dt*qvel, see audit/other-sims M1).

usage: crosstask.py DEMOROOT OUT.csv [suite]
"""
import csv
import os
import re
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_shim as L  # noqa: E402
import libero.libero.envs.bddl_utils as B  # noqa: E402

root, out = sys.argv[1], sys.argv[2]
suite = sys.argv[3] if len(sys.argv) > 3 else "libero_goal"
tasks = L.suite_tasks(suite)
goals = [B.robosuite_parse_problem(t["bddl"])["goal_state"] for t in tasks]

env = L.ControlEnv(bddl_file_name=tasks[0]["bddl"], has_offscreen_renderer=False,
                   use_camera_obs=False, hard_reset=False)
env.reset()
E = env.env
m, dta = E.sim.model._model, E.sim.data._data
dt = m.opt.timestep
fix_bodies = {f: E.sim.model.body_name2id(E.fixtures_dict[f].root_body) for f in E.fixtures_dict}


def place_fixtures(xml):
    for f, bid in fix_bodies.items():
        name = E.fixtures_dict[f].root_body
        mm = re.search(r'<body[^>]*name="%s"[^>]*>' % re.escape(name), xml)
        if mm is None:
            raise RuntimeError(f"no {name} in demo xml")
        tag = mm.group(0)
        pos = re.search(r'pos="([^"]+)"', tag)
        quat = re.search(r'quat="([^"]+)"', tag)
        E.sim.model.body_pos[bid] = np.array(pos.group(1).split(), float)
        E.sim.model.body_quat[bid] = np.array(quat.group(1).split(), float) if quat else np.array([1, 0, 0, 0.0])


def eval_goals():
    return [all(E._eval_predicate(g) for g in goal) for goal in goals]


fields = ["demo_task", "demo_task_name", "demo", "n_frames", "goal_task", "goal_task_name",
          "any_post", "any_pre", "first_post", "first_pre", "last_post", "last_pre", "n_true_post", "n_true_pre"]
fh = open(out, "w", newline="")
w = csv.DictWriter(fh, fieldnames=fields)
w.writeheader()
for a, ta in enumerate(tasks):
    ddir = os.path.join(root, suite, ta["name"])
    files = sorted([f for f in os.listdir(ddir) if f.endswith(".npz")], key=lambda s: int(s[5:-4]))
    for fname in files:
        z = np.load(os.path.join(ddir, fname))
        states = z["states"]
        place_fixtures(str(z["model_file"]))
        post = np.zeros((len(states), len(tasks)), bool)
        pre = np.zeros((len(states), len(tasks)), bool)
        for j, s in enumerate(states):
            E.sim.set_state_from_flattened(s)
            E.sim.forward()
            post[j] = eval_goals()
            q = dta.qpos.copy()
            mujoco.mj_integratePos(m, q, dta.qvel, -dt)
            dta.qpos[:] = q
            E.sim.forward()
            pre[j] = eval_goals()
        for b, tb in enumerate(tasks):
            fp = np.flatnonzero(post[:, b])
            fq = np.flatnonzero(pre[:, b])
            w.writerow(dict(demo_task=a, demo_task_name=ta["name"], demo=fname[:-4], n_frames=len(states),
                            goal_task=b, goal_task_name=tb["name"], any_post=int(fp.size > 0), any_pre=int(fq.size > 0),
                            first_post=int(fp[0]) if fp.size else "", first_pre=int(fq[0]) if fq.size else "",
                            last_post=int(post[-1, b]), last_pre=int(pre[-1, b]),
                            n_true_post=int(fp.size), n_true_pre=int(fq.size)))
        fh.flush()
    print("demo task", a, ta["name"], "done", flush=True)
fh.close()
env.close()
