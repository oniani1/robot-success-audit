"""Replay each task's saved 500-command tape over a regular grid spanning its full randomization box.

The grid covers every randomized dimension of _random_reset_space (tiny-span dimensions such as a
0.2 mm z jitter are held at their midpoint). The fraction of grid points with any success estimates
the open-loop success probability of that one tape under the task's own uniform layout distribution,
free of the 100-sample noise. Tasks are built with metaworld's own Task encoding.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
import csv, itertools, pickle, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import metaworld as mw
from metaworld import _env_dict
from metaworld.types import Task

ROOT = Path(__file__).resolve().parents[3]
REC = ROOT / 'breadth' / 'records'
OUT = Path(__file__).resolve().parents[1] / 'out'

# points per randomized dimension
PLAN = {
    'door-close-v3': 9, 'drawer-close-v3': 41, 'faucet-open-v3': 9, 'faucet-close-v3': 9,
    'handle-press-v3': 9, 'handle-press-side-v3': 9, 'button-press-wall-v3': 9,
    'plate-slide-side-v3': 9, 'plate-slide-back-v3': 41, 'plate-slide-back-side-v3': 41,
    'drawer-open-v3': 41, 'door-open-v3': 9, 'stick-push-v3': 5, 'window-close-v3': 41,
}


def make_task(name, vec):
    cls = _env_dict.ALL_V3_ENVIRONMENTS[name]
    kw = dict(_env_dict.ML1_ARGS_KWARGS[name]['kwargs'])
    kw.pop('task_id', None)
    kw.update(rand_vec=np.asarray(vec, dtype=np.float64), env_cls=cls, partially_observable=False)
    return Task(env_name=name, data=pickle.dumps(kw))


def scan(name):
    warnings.simplefilter('ignore')
    n = PLAN[name]
    with np.load(REC / (name + '.npz')) as z:
        tape = z['actions']
    b = mw.MT1(name, seed=8701)
    e = b.train_classes[name]()
    space = e._random_reset_space
    lo, hi = space.low.astype(float), space.high.astype(float)
    big = (hi - lo) > 0.005  # randomized by more than 5 mm
    axes = [np.linspace(lo[k], hi[k], n) if big[k] else [0.5 * (lo[k] + hi[k])] for k in range(len(lo))]
    rows = []
    for vec in itertools.product(*axes):
        e.set_task(make_task(name, vec))
        obs, _ = e.reset()
        assert np.allclose(e._last_rand_vec, vec)
        flags = []
        for t in range(500):
            obs, r, term, trunc, info = e.step(tape[t].copy())
            flags.append(bool(info['success']))
        flags = np.array(flags)
        rows.append(dict(task=name, **{f'v{k}': vec[k] for k in range(len(vec))},
                         any_hit=int(flags.any()), first=int(np.argmax(flags) + 1) if flags.any() else 0,
                         end_hit=int(flags[-1]), hit_steps=int(flags.sum())))
    e.close()
    return name, [int(x) for x in np.flatnonzero(big)], rows


if __name__ == '__main__':
    names = sys.argv[1:] or list(PLAN)
    allrows = []
    with ProcessPoolExecutor(4) as pool:
        for name, dims, rows in pool.map(scan, names):
            k = sum(r['any_hit'] for r in rows)
            print(f'{name:28s} randomized dims {dims} grid {len(rows)} any-hit {k} ({k/len(rows):.3f}) '
                  f'end-hit {sum(r["end_hit"] for r in rows)}', flush=True)
            allrows.extend(rows)
    keys = sorted({k for r in allrows for k in r}, key=lambda s: (s != 'task', s))
    out = OUT / ('grid_scan.csv' if len(sys.argv) == 1 else 'grid_scan_' + '_'.join(sys.argv[1:]) + '.csv')
    with out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(allrows)
