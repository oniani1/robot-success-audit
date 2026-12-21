"""TDMPC2.act / plan / _estimate_value from tdmpc2 commit 58a95e4, vectorised over N environments.

Per environment the computation and the random draws are the same as the release code. With N = 1 the
draws happen in the same order and shapes, so actions match agent.act to float32 rounding
(test_batched_plan.py: 21 of 24 calls identical, the rest within 1.3e-5). With N > 1 the release's
per-call Q-pair choice is shared by the N environments of that call, which leaves each environment's
distribution unchanged.
"""
import sys

import numpy as np
import torch

sys.path.append(r'<data>\downloads\tdmpc2\release-58a95e4\tdmpc2')
from common import math  # noqa: E402


@torch.no_grad()
def estimate_value(agent, z, actions):
    cfg, m = agent.cfg, agent.model
    G, discount = 0, 1
    for t in range(cfg.horizon):
        reward = math.two_hot_inv(m.reward(z, actions[t], None), cfg)
        z = m.next(z, actions[t], None)
        G += discount * reward
        discount *= agent.discount
    return G + discount * m.Q(z, m.pi(z, None)[1], None, return_type='avg')


@torch.no_grad()
def act(agent, obs, t0, eval_mode, prev_mean):
    """obs: (N, obs_dim) tensor. Returns actions (N, A) on the CPU and the new prev_mean (N, H, A)."""
    cfg, m = agent.cfg, agent.model
    H, S, P, A, E = cfg.horizon, cfg.num_samples, cfg.num_pi_trajs, cfg.action_dim, cfg.num_elites
    dev = agent.device
    z = m.encode(obs.to(dev, non_blocking=True), None)
    N = z.shape[0]

    _z = z.repeat_interleave(P, 0)
    pi_actions = torch.empty(H, N * P, A, device=dev)
    for t in range(H - 1):
        pi_actions[t] = m.pi(_z, None)[1]
        _z = m.next(_z, pi_actions[t], None)
    pi_actions[-1] = m.pi(_z, None)[1]

    z = z.repeat_interleave(S, 0)
    mean = torch.zeros(N, H, A, device=dev)
    std = cfg.max_std * torch.ones(N, H, A, device=dev)
    if not t0:
        mean[:, :-1] = prev_mean[:, 1:]
    actions = torch.empty(H, N, S, A, device=dev)
    actions[:, :, :P] = pi_actions.view(H, N, P, A)

    for _ in range(cfg.iterations):
        noise = torch.randn(H, N, S - P, A, device=dev)
        actions[:, :, P:] = (mean.transpose(0, 1).unsqueeze(2) + std.transpose(0, 1).unsqueeze(2) * noise).clamp(-1, 1)
        value = estimate_value(agent, z, actions.view(H, N * S, A)).nan_to_num_(0).view(N, S)
        elite_idxs = torch.topk(value, E, dim=1).indices
        elite_value = torch.gather(value, 1, elite_idxs).unsqueeze(-1)                          # (N, E, 1)
        elite_actions = torch.gather(actions, 2, elite_idxs.view(1, N, E, 1).expand(H, N, E, A))  # (H, N, E, A)
        max_value = elite_value.max(1, keepdim=True)[0]
        score = torch.exp(cfg.temperature * (elite_value - max_value))
        score /= score.sum(1, keepdim=True)                                                     # (N, E, 1)
        w = score.transpose(0, 1).unsqueeze(0)                                                  # (1, E, N, 1)
        ea = elite_actions.transpose(1, 2)                                                      # (H, E, N, A)
        denom = score.sum(1).unsqueeze(0) + 1e-9                                                # (1, N, 1)
        mean_hna = torch.sum(w * ea, dim=1) / denom                                             # (H, N, A)
        std_hna = torch.sqrt(torch.sum(w * (ea - mean_hna.unsqueeze(1)) ** 2, dim=1) / denom).clamp_(cfg.min_std, cfg.max_std)
        mean, std = mean_hna.transpose(0, 1), std_hna.transpose(0, 1)                           # (N, H, A)

    score = score.squeeze(-1).cpu().numpy()
    out = torch.empty(N, A, device=dev)
    for n in range(N):
        pick = np.random.choice(np.arange(score.shape[1]), p=score[n])
        out[n] = elite_actions[0, n, pick]
    if not eval_mode:
        out += std[:, 0] * torch.randn(N, A, device=dev)
    return out.clamp_(-1, 1).cpu(), mean
