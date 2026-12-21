"""Train equal-budget imitation policies. CPU only."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from model import DATA, ROOT, SOURCES, features, load_policy


def fit(label):
    torch.set_num_threads(1)
    with np.load(DATA/f'{label}-data.npz') as data:
        obs = data['x'].reshape(-1,39)
        t = np.arange(len(obs)) % 500
        x = torch.from_numpy(features(obs, t))
        y = torch.tensor(data['a'].reshape(-1,4), dtype=torch.float32)
    for seed in range(5):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(9,128), nn.ReLU(), nn.Linear(128,128), nn.ReLU(), nn.Linear(128,4))
        opt = torch.optim.Adam(net.parameters(), lr=.001)
        for step in range(4000):
            if step == 3200:
                opt.param_groups[0]['lr'] = .0002
            idx = torch.randint(len(x),(256,))
            loss = (net(x[idx])-y[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            np.savez(ROOT/f'{label}-{seed}.npz', *[p.numpy() for p in net.parameters()])
            predict = load_policy(label,seed)
            out = net(x)
            np.testing.assert_allclose(np.stack([predict(obs[j],t[j]) for j in range(0,len(x),125)]),
                                       out[::125].clamp(-1,1).numpy(), atol=1e-5)
            print(label, seed, 'train mse', float((out-y).square().mean()),flush=True)


if __name__ == '__main__':
    ROOT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(fit, SOURCES))
