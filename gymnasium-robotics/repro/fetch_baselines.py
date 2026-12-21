"""Fetch v4: success without doing the task, and how much of FetchSlide's goal region the arm can reach.

Part 1: zero-action and uniform-random policies, N seeds each, 50-step episodes. Reports success at
reset, at the final step (the HER/baselines convention) and at any step.
Part 2: FetchSlide workspace. The gripper is driven with full-speed actions toward far points at
puck height and the farthest x it reaches is recorded; FetchSlide goals closer than that (and
inside the reachable y band) could be reached by pushing the puck and staying with it, which the
environment description says should not be possible ("target position which is outside of the
robot's workspace").

Usage: python fetch_baselines.py [N_SEEDS] [OUT_DIR]
"""
import csv
import os
import sys

import gymnasium as gym
import numpy as np

import gymnasium_robotics

gym.register_envs(gymnasium_robotics)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT, exist_ok=True)


def run(env_id, policy):
    env = gym.make(env_id)
    rng = np.random.default_rng(12345)
    at_reset = final = anystep = 0
    for s in range(N):
        obs, _ = env.reset(seed=s)
        u = env.unwrapped
        at_reset += float(u._is_success(obs["achieved_goal"], obs["desired_goal"]))
        hit = False
        for t in range(50):
            a = np.zeros(4) if policy == "zero" else rng.uniform(-1, 1, 4)
            obs, r, term, trunc, info = env.step(a)
            hit |= bool(info["is_success"])
        final += float(info["is_success"])
        anystep += hit
    env.close()
    return dict(env_id=env_id, policy=policy, n=N, success_at_reset_pct=round(100 * at_reset / N, 2),
                success_final_step_pct=round(100 * final / N, 2), success_any_step_pct=round(100 * anystep / N, 2))


def slide_reach():
    env = gym.make("FetchSlide-v4")
    obs, _ = env.reset(seed=0)
    u = env.unwrapped
    g0 = u.initial_gripper_xpos.copy()
    reach = {}
    for name, d in (("+x", [1, 0, 0]), ("+x+y", [1, 1, 0]), ("+x-y", [1, -1, 0]), ("+y", [0, 1, 0]), ("-y", [0, -1, 0])):
        env.reset(seed=0)
        best = None
        for t in range(50):
            obs, *_ = env.step(np.array(d + [0.0], float))
        reach[name] = obs["observation"][:3].copy()
    goals = []
    for s in range(N):
        obs, _ = env.reset(seed=s)
        goals.append(obs["desired_goal"].copy())
    env.close()
    goals = np.array(goals)
    return g0, reach, goals


def main():
    rows = []
    for env_id in ("FetchReach-v4", "FetchPush-v4", "FetchSlide-v4", "FetchPickAndPlace-v4"):
        for pol in ("zero", "random"):
            rows.append(run(env_id, pol))
            print(rows[-1], flush=True)
    with open(os.path.join(OUT, "fetch_trivial_policies.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    g0, reach, goals = slide_reach()
    print("initial gripper", np.round(g0, 3))
    for k, v in reach.items():
        print(f"  drive {k:5s} for 50 steps -> gripper {np.round(v, 3)}")
    xmax = reach["+x"][0]
    frac = float(np.mean(goals[:, 0] < xmax))
    print(f"FetchSlide goals with x below the farthest straight-ahead gripper x ({xmax:.3f}): {100 * frac:.1f}% "
          f"(goal x range {goals[:, 0].min():.3f}..{goals[:, 0].max():.3f})")
    np.savetxt(os.path.join(OUT, "fetchslide_goals.csv"), goals, delimiter=",", header="x,y,z", comments="")


if __name__ == "__main__":
    main()
