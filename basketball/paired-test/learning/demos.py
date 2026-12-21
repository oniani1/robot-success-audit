"""Collect paired v3 demonstrations and read the published v2 archive."""
from pathlib import Path
import sys
import h5py
import metaworld
import numpy as np
from metaworld.policies import ENV_POLICY_MAP
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'basketball-check'))
from audit import action, NAME


def demo(mode):
    bench = metaworld.MT1(NAME, seed=42)
    env = bench.train_classes[NAME]()
    observations, actions, hits = [], [], []
    for i, task in enumerate(bench.train_tasks):
        env.set_task(task)
        o, _ = env.reset(seed=42+i)
        policy = ENV_POLICY_MAP[NAME]()
        first = 0
        for t in range(1,501):
            a = np.clip(action(policy, o, mode, t-first if first else 0), -1, 1)
            observations.append(o.copy())
            actions.append(a)
            o, _, _, _, info = env.step(a)
            if not first and info['success']:
                first = t
        hits.append(first)
    env.close()
    return np.array(observations).reshape(50,500,39), np.array(actions).reshape(50,500,4), np.array(hits)


if __name__ == '__main__':
    with ProcessPoolExecutor(2) as pool:
        script, center = list(pool.map(demo, ['script','center']))
    assert np.array_equal(script[2], center[2]) and script[2].min() > 0
    for i, n in enumerate(script[2]):
        for k in (0,1):
            assert np.array_equal(script[k][i,:n], center[k][i,:n])
    with h5py.File(ROOT.parent/'traces/expert.hdf5') as f:
        episodes = [f[f'episode_{i}'] for i in range(50)]
        mini = np.stack([e['observations'][:-1] for e in episodes]), np.stack([e['actions'][:] for e in episodes])
    for label, (x, a, *_) in zip(['script','center','minari'], [script,center,mini]):
        assert np.isfinite(x).all() and np.isfinite(a).all()
        np.savez(ROOT/f'{label}-data.npz', x=x, a=np.clip(a,-1,1))
    print('shared prefix lengths', script[2])
    print('same starts as Minari', np.allclose(script[0][:,0],mini[0][:,0]))
