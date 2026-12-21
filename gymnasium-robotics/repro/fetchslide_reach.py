"""FetchSlide-v4: can the (blocked-closed) gripper itself reach each sampled goal at puck height?

For each seed the gripper is driven straight toward (goal_x, goal_y, puck-height + 0.02) with a
proportional controller for 50 steps (one episode's budget), ignoring the puck. A goal counts as
inside the arm's reach when the grip site ends within 3 cm (horizontal) of it. The paper says the
target is "outside of the robot's reach so that it has to hit the puck".

Usage: python fetchslide_reach.py [N_SEEDS] [OUT_CSV]
"""
import csv
import sys

import gymnasium as gym
import numpy as np

import gymnasium_robotics

gym.register_envs(gymnasium_robotics)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
OUT = sys.argv[2] if len(sys.argv) > 2 else "fetchslide_reach.csv"
env = gym.make("FetchSlide-v4")
rows = []
for s in range(N):
    obs, _ = env.reset(seed=s)
    g = obs["desired_goal"].copy()
    target = np.array([g[0], g[1], obs["observation"][5] + 0.02])
    # lift over the puck first so the gripper does not shove it on the way
    for t in range(50):
        p = obs["observation"][:3]
        tgt = target.copy()
        if t < 8:
            tgt = np.array([p[0], p[1], target[2] + 0.08])
        elif t < 40:
            tgt[2] = target[2] + 0.08
        a = np.clip((tgt - p) * 20.0, -1, 1)
        obs, *_ = env.step(np.append(a, 0.0))
    p = obs["observation"][:3]
    dxy = float(np.linalg.norm(p[:2] - target[:2]))
    rows.append(dict(seed=s, goal_x=round(float(g[0]), 4), goal_y=round(float(g[1]), 4),
                     grip_x=round(float(p[0]), 4), grip_y=round(float(p[1]), 4), grip_z=round(float(p[2]), 4),
                     horiz_dist_to_goal=round(dxy, 4), reachable_3cm=int(dxy < 0.03)))
env.close()
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
r = np.array([x["reachable_3cm"] for x in rows])
print(f"FetchSlide-v4: gripper reaches within 3 cm of the goal (horizontal) in {r.sum()}/{N} = {100 * r.mean():.1f}% of sampled goals")
