"""Claim 6 (optional): retrain fits with the published recipe and compare with the shipped weights.

Run with pokecube/.venv (torch 2.7.1+cpu, numpy 1.26.4), the authors' stated training environment.
Usage: retrain.py <data_dir> <label> <seed> [--no-clock]
Writes nothing into the project; prints a JSON comparison.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]


def features(o, t, clock=True):
    if not clock:
        t = np.zeros_like(t)
    hand, ball = o[..., :3], o[..., 4:7]
    return np.concatenate(((hand - ball) * 10, (ball - o[..., -3:]) * 5, o[..., 3:4],
                           hand[..., 2:3] * 5, np.asarray(t)[..., None] / 100), axis=-1).astype(np.float32)


def fit(data_dir, label, seed, clock):
    torch.set_num_threads(1)
    with np.load(Path(data_dir) / f"{label}-data.npz") as data:
        obs = data["x"].reshape(-1, 39)
        t = np.arange(len(obs)) % 500
        x = torch.from_numpy(features(obs, t, clock))
        y = torch.tensor(data["a"].reshape(-1, 4), dtype=torch.float32)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(9, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 4))
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    for step in range(4000):
        if step == 3200:
            opt.param_groups[0]["lr"] = .0002
        idx = torch.randint(len(x), (256,))
        loss = (net(x[idx]) - y[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        mse = float((net(x) - y).square().mean())
    return [p.detach().numpy().copy() for p in net.parameters()], mse


if __name__ == "__main__":
    data_dir, label, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    clock = "--no-clock" not in sys.argv
    mine, mse = fit(data_dir, label, seed, clock)
    shipped_dir = ROOT / "learning" if clock else ROOT / "learning/no-clock"
    with np.load(shipped_dir / f"{label}-{seed}.npz") as f:
        shipped = [f[f"arr_{i}"] for i in range(6)]
    res = dict(label=label, seed=seed, clock=clock, train_mse=mse, torch=torch.__version__, numpy=np.__version__,
               identical=[bool(np.array_equal(a, b)) for a, b in zip(mine, shipped)],
               max_abs_diff=[float(np.abs(a - b).max()) for a, b in zip(mine, shipped)],
               max_abs_weight=[float(np.abs(b).max()) for b in shipped])
    print(json.dumps(res))
