"""HandManipulatePen*: are the goals whose exact pose is rejected reachable from anywhere nearby?

For each seed whose exact goal pose is rejected by `_is_success`, sample orientations whose true
angle to the goal is below the 0.1 rad threshold, plus an arbitrary spin about the pen's own axis
(which the task is meant to ignore), and count how many the env credits.

Usage: python pen_neighbourhood.py [N_SEEDS] [SAMPLES_PER_GOAL] [OUT_CSV]
"""
import csv
import sys

import gymnasium as gym
import mujoco
import numpy as np

import gymnasium_robotics

gym.register_envs(gymnasium_robotics)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
M = int(sys.argv[2]) if len(sys.argv) > 2 else 500
OUT = sys.argv[3] if len(sys.argv) > 3 else "pen_neighbourhood.csv"
rng = np.random.default_rng(0)


def qmul(a, b):
    r = np.zeros(4)
    mujoco.mju_mulQuat(r, np.asarray(a, float), np.asarray(b, float))
    return r


def axis_angle(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.concatenate([[np.cos(ang / 2)], np.sin(ang / 2) * axis])


rows = []
for env_id in ("HandManipulatePenRotate-v1", "HandManipulatePen-v1"):
    env = gym.make(env_id)
    u = env.unwrapped
    for s in range(N):
        obs, _ = env.reset(seed=s)
        g = obs["desired_goal"].copy()
        exact_ok = float(u._is_success(g.copy(), g.copy()))
        credited = 0
        credited_spin_only = 0
        for k in range(M):
            spin = axis_angle([0, 0, 1], rng.uniform(-np.pi, np.pi))  # about the pen's body z axis
            tilt_axis = rng.normal(size=3)
            tilt = axis_angle(tilt_axis, rng.uniform(0, 0.09))
            q = qmul(tilt, qmul(g[3:], spin))  # world-frame tilt of a spun pen
            q *= rng.choice([-1.0, 1.0])  # MuJoCo may report either sign
            a = g.copy()
            a[3:] = q
            credited += float(u._is_success(a.copy(), g.copy()))
            a2 = g.copy()
            a2[3:] = qmul(g[3:], spin)
            credited_spin_only += float(u._is_success(a2.copy(), g.copy()))
        rows.append(dict(env_id=env_id, seed=s, exact_goal_credited=int(exact_ok),
                         nearby_samples=M, nearby_credited=int(credited),
                         spin_only_credited=int(credited_spin_only)))
    env.close()
    rej = [r for r in rows if r["env_id"] == env_id and r["exact_goal_credited"] == 0]
    acc = [r for r in rows if r["env_id"] == env_id and r["exact_goal_credited"] == 1]
    print(f"{env_id}: {len(rej)}/{N} goals reject their exact pose; nearby poses credited for those goals: "
          f"{sum(r['nearby_credited'] for r in rej)}/{len(rej) * M}; spin-only credited: "
          f"{sum(r['spin_only_credited'] for r in rej)}/{len(rej) * M}. For the other goals: nearby credited "
          f"{sum(r['nearby_credited'] for r in acc)}/{len(acc) * M}, spin-only credited "
          f"{sum(r['spin_only_credited'] for r in acc)}/{len(acc) * M}", flush=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
