"""Reproduce how robomimic 0.3.0 labels the LAST transition of each demo.

dataset_states_to_obs.py fills every r(s') from reset_to(states[t]) except the
last one, which it gets by env.step(actions[-1]) from reset_to(states[-1]).
reset_to with a model does a robosuite hard reset first, which rebuilds the
gripper model, so the Panda gripper's internal command state (current_action,
ramped 0.01 per 2 ms substep) restarts at 0 instead of the demo's value. This
script steps the last action both ways and compares with the stored label and
the stored final next_obs gripper position.

Usage: python -B final_label.py <task> [<task> ...]
Writes results/<task>_final_label.csv
"""
import csv
import os
import sys

import h5py
import numpy as np

from common import OUT_ROOT, dataset_path, demo_keys, make_env, reset_to
from continue_demos import gripper_state


def step_last(env, states, actions, model, mode):
    raw = env.env
    reset_to(env, states[-1], model)
    for i, r in enumerate(raw.robots):
        if mode == "stale":
            r.gripper.current_action = np.zeros(2)
        else:
            r.gripper.current_action = gripper_state(actions[:-1], i)
        r.controller.update(force=True)
        r.controller.reset_goal()
    raw.step(actions[-1])
    succ = bool(raw._check_success())
    q = np.concatenate([raw.sim.data.qpos[r._ref_gripper_joint_pos_indexes] for r in raw.robots])
    return succ, q


def main(task):
    env, _ = make_env(task)
    f = h5py.File(dataset_path(task), "r")
    rows = []
    for dk in demo_keys(f):
        g = f["data"][dk]
        states, actions = g["states"][()], g["actions"][()]
        model = g.attrs["model_file"]
        label = float(g["rewards"][-1])
        keys = ["robot0_gripper_qpos"] + (["robot1_gripper_qpos"] if "robot1_gripper_qpos" in g["next_obs"] else [])
        stored_q = np.concatenate([g["next_obs"][k][-1] for k in keys])
        s_stale, q_stale = step_last(env, states, actions, model, "stale")
        s_fix, q_fix = step_last(env, states, actions, model, "fixed")
        reset_to(env, states[-1])
        rows.append(dict(
            demo=dk, label_last=int(label > 0.5), saved_last_state_succ=int(bool(env.env._check_success())),
            live_stale_gripper_succ=int(s_stale), live_replayed_gripper_succ=int(s_fix),
            stored_vs_stale_gripper_mm=round(float(np.abs(stored_q - q_stale).max() * 1000), 3),
            stored_vs_replayed_gripper_mm=round(float(np.abs(stored_q - q_fix).max() * 1000), 3),
            last_gripper_cmd=float(actions[-1][6]),
        ))
    out = os.path.join(OUT_ROOT, f"{task}_final_label.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    a = {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "demo"}
    print(task, "n", len(rows),
          "| label=1:", a["label_last"].sum(),
          "| stale-gripper live step succ:", a["live_stale_gripper_succ"].sum(),
          "| replayed-gripper live step succ:", a["live_replayed_gripper_succ"].sum(),
          "| label==stale:", int((a["label_last"] == a["live_stale_gripper_succ"]).sum()),
          "| median |stored-stale| mm:", np.median(a["stored_vs_stale_gripper_mm"]),
          "| median |stored-replayed| mm:", np.median(a["stored_vs_replayed_gripper_mm"]))


if __name__ == "__main__":
    for t in sys.argv[1:]:
        main(t)
