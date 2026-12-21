"""Roll out a published ManiSkill PPO checkpoint (the ones on the HF dataset
haosulab/ManiSkill_Demonstrations used to generate the official RL demos) on the CPU sim,
for the full episode (terminations ignored, as ManiSkill's own PPO evaluation does), and log
per-step success plus task-specific ground truth.

The network matches examples/baselines/ppo/ppo.py (3x256 tanh MLP, deterministic = mean action).

Usage:
  python -I run_published_ppo.py --env RollBall-v1 --ckpt PATH --control pd_joint_delta_pos \
      --seeds 100 --start 0 --csv out.csv
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ms_helpers import gym, peg_axis  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                         nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, o))


class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.critic = mlp(obs_dim, 1)
        self.actor_mean = mlp(obs_dim, act_dim)
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))


def diag_liftpeg(u):
    ax = peg_axis(u.peg.pose.q[0].numpy())
    return dict(peg_z=float(u.peg.pose.p[0, 2]),
                tilt_deg=float(np.degrees(np.arccos(min(1.0, abs(ax[2]))))),
                grasped=int(u.agent.is_grasping(u.peg)[0]))


def diag_rollball(u):
    b = u.ball.pose.p[0].numpy()
    g = u.goal_region.pose.p[0].numpy()
    v = u.ball.linear_velocity[0].numpy()
    return dict(ball_x=float(b[0]), ball_y=float(b[1]), ball_z=float(b[2]),
                dist_to_goal=float(np.linalg.norm(b[:2] - g[:2])),
                ball_speed=float(np.linalg.norm(v[:2])), goal_y=float(g[1]))


def diag_pushcube(u):
    o, g = u.obj.pose.p[0].numpy(), u.goal_region.pose.p[0].numpy()
    return dict(cube_dist_to_goal=float(np.linalg.norm(o[:2] - g[:2])), cube_z=float(o[2]),
                cube_x_minus_goal_x=float(o[0] - g[0]))


DIAG = {"LiftPegUpright-v1": diag_liftpeg, "RollBall-v1": diag_rollball, "PushCube-v1": diag_pushcube}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--csv")
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()
    kw = dict(obs_mode="state", control_mode=args.control, sim_backend="physx_cpu")
    if args.max_steps:
        kw["max_episode_steps"] = args.max_steps
    env = gym.make(args.env, **kw)
    if isinstance(env.action_space, gym.spaces.Dict):  # two-robot tasks, as ppo.py does
        from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper
        env = FlattenActionSpaceWrapper(env)
    from mani_skill.utils.registration import REGISTERED_ENVS
    T = args.max_steps or REGISTERED_ENVS[args.env].max_episode_steps
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    obs_dim = sd["actor_mean.0.weight"].shape[1]
    act_dim = sd["actor_mean.6.weight"].shape[0]
    agent = Agent(obs_dim, act_dim)
    agent.load_state_dict(sd)
    diag = DIAG.get(args.env, lambda u: {})
    rows = []
    for seed in range(args.start, args.start + args.seeds):
        obs, info = env.reset(seed=seed)
        u = env.unwrapped
        assert obs.shape[-1] == obs_dim, (obs.shape, obs_dim)
        for t in range(1, T + 1):
            with torch.no_grad():
                a = agent.actor_mean(obs.float())
            obs, rew, term, trunc, info = env.step(a)
            extra = {k: int(v[0]) for k, v in info.items()
                     if k.startswith("is_") and hasattr(v, "dtype") and v.dtype == torch.bool}
            rows.append(dict(seed=seed, step=t, success=int(info["success"][0]),
                             reward=float(rew[0]), **extra, **diag(u)))
        ep = [r for r in rows if r["seed"] == seed]
        print(seed, "success_once", int(any(r["success"] for r in ep)), "success_at_end", ep[-1]["success"],
              {k: round(v, 3) for k, v in ep[-1].items() if k not in ("seed", "step", "success")}, flush=True)
    env.close()
    seeds = sorted({r["seed"] for r in rows})
    so = sum(any(r["success"] for r in rows if r["seed"] == s) for s in seeds)
    se = sum([r for r in rows if r["seed"] == s][-1]["success"] for s in seeds)
    print(f"{args.env} {args.control}: {len(seeds)} episodes x {T} steps; success_once {so}, success_at_end {se}")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
