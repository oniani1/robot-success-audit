"""RollBall-v1: what happens after the official RL demonstrations end?

The official demos (HF haosulab/ManiSkill_Demonstrations, demos/RollBall-v1/rl, generated on
physx_cuda by the published PPO checkpoint) are cut at the first success. This script reads each
demo's last recorded state, then lets physics continue on the CPU sim with "hold still" actions
(zero joint deltas) until the 80-step horizon, and records whether the ball is still inside the
goal disk at step 80 and whether it has fallen off the table.

Usage: python -I rollball_demo_forward.py H5 JSON OUT.csv [max_episodes]
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ms_helpers import gym  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


def main():
    h5p, jsp, out = sys.argv[1:4]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    meta = json.load(open(jsp))
    T = meta["env_info"]["max_episode_steps"]
    f = h5py.File(h5p, "r")
    env = gym.make("RollBall-v1", obs_mode="state", control_mode="pd_joint_delta_pos",
                   sim_backend="physx_cpu", max_episode_steps=10_000)
    u = env.unwrapped
    rows = []
    for ep in meta["episodes"][:limit]:
        g = f[f"traj_{ep['episode_id']}"]
        succ = g["success"][:]
        L = len(succ)
        first = int(np.argmax(succ)) + 1 if succ.any() else None
        ball = g["env_states/actors/ball"][:]
        goal = g["env_states/actors/goal_region"][:]
        state = {"actors": {k: torch.from_numpy(g[f"env_states/actors/{k}"][L][None]).float()
                            for k in g["env_states/actors"].keys()},
                 "articulations": {k: torch.from_numpy(g[f"env_states/articulations/{k}"][L][None]).float()
                                   for k in g["env_states/articulations"].keys()}}
        env.reset(seed=ep["episode_seed"])
        u.set_state_dict(state)
        in_goal, fell, t_left = [], False, None
        for t in range(L + 1, T + 1):
            _, _, _, _, info = env.step(torch.zeros(1, 8))
            s = bool(info["success"][0])
            in_goal.append(s)
            if not s and t_left is None:
                t_left = t
            if float(u.ball.pose.p[0, 2]) < -0.1:
                fell = True
        b_end = u.ball.pose.p[0].numpy()
        rows.append(dict(
            episode_id=ep["episode_id"], demo_len=L, first_success_step=first,
            success_steps_in_demo=int(succ.sum()),
            ball_speed_at_first_success=round(float(np.linalg.norm(ball[first, 7:9])), 3) if first else None,
            dist_to_goal_at_first_success=round(float(np.linalg.norm(ball[first, :2] - goal[first, :2])), 3) if first else None,
            success_at_step_T_after_hold=int(in_goal[-1]) if in_goal else int(succ[-1]),
            left_goal_at_step=t_left, ball_fell_off_table=int(fell),
            ball_end_x=round(float(b_end[0]), 3), ball_end_y=round(float(b_end[1]), 3), ball_end_z=round(float(b_end[2]), 3)))
        print(rows[-1], flush=True)
    env.close()
    n = len(rows)
    print(f"demos {n}; still in goal at step {T}: {sum(r['success_at_step_T_after_hold'] for r in rows)}; "
          f"ball fell off table: {sum(r['ball_fell_off_table'] for r in rows)}; "
          f"median ball speed at first success {np.median([r['ball_speed_at_first_success'] for r in rows]):.3f} m/s")
    with open(out, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
