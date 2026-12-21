"""Evaluate published ManiSkill PPO checkpoints the way ManiSkill's own PPO script evaluates:
GPU sim (physx_cuda), ManiSkillVectorEnv(ignore_terminations=True, record_metrics=True), full-length
episodes, deterministic actions, metrics read from final_info["episode"].

Needs a CUDA build of torch (a separate venv; the project's CPU venv cannot run physx_cuda).
Usage: python -I gpu_eval_published_ppo.py CKPT_ROOT OUT.csv [num_envs]
CKPT_ROOT holds <EnvId>/rl/ppo_pd_joint_delta_pos_ckpt.pt as on the HF dataset.
"""
import csv
import os
import sys
from collections import defaultdict

os.environ.setdefault("MS_ASSET_DIR", r"<data>\downloads\maniskill-discover\assets")

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import mani_skill.envs  # noqa: E402,F401
from mani_skill.utils.registration import REGISTERED_ENVS  # noqa: E402
from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper  # noqa: E402
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv  # noqa: E402

TASKS = ["PushCube-v1", "PullCube-v1", "RollBall-v1", "LiftPegUpright-v1", "StackCube-v1",
         "PushT-v1", "PokeCube-v1", "PickCube-v1", "TwoRobotPickCube-v1", "TwoRobotStackCube-v1"]


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                         nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, o))


class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.critic = mlp(obs_dim, 1)
        self.actor_mean = mlp(obs_dim, act_dim)
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))


def evaluate(env_id, ckpt, num_envs):
    env = gym.make(env_id, num_envs=num_envs, obs_mode="state", control_mode="pd_joint_delta_pos",
                   sim_backend="physx_cuda", render_mode=None, render_backend="none",
                   reconfiguration_freq=1)
    if isinstance(env.action_space, gym.spaces.Dict):
        env = FlattenActionSpaceWrapper(env)
    env = ManiSkillVectorEnv(env, num_envs, ignore_terminations=True, record_metrics=True)
    sd = torch.load(ckpt, map_location="cuda", weights_only=True)
    agent = Agent(sd["actor_mean.0.weight"].shape[1], sd["actor_mean.6.weight"].shape[0]).cuda()
    agent.load_state_dict(sd)
    T = REGISTERED_ENVS[env_id].max_episode_steps
    obs, _ = env.reset(seed=0)
    metrics = defaultdict(list)
    for _ in range(T):
        with torch.no_grad():
            obs, _, _, trunc, info = env.step(agent.actor_mean(obs.float()))
        if trunc.any():
            for k, v in info["final_info"]["episode"].items():
                metrics[k].append(v.float().cpu().numpy())
    env.close()
    return {k: float(np.concatenate(v).mean()) for k, v in metrics.items()}, T


def main():
    root, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    rows = []
    for t in TASKS:
        ckpt = os.path.join(root, t, "rl", "ppo_pd_joint_delta_pos_ckpt.pt")
        if not os.path.exists(ckpt):
            continue
        m, T = evaluate(t, ckpt, n)
        rows.append(dict(env_id=t, episodes=n, horizon=T, success_once=round(m["success_once"], 4),
                         success_at_end=round(m["success_at_end"], 4)))
        print(rows[-1], flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
