"""Does each task's scripted expert react to the goal coordinates at all?

Run the live expert on MT1 8701 index 0. At every step also query the policy with obs[-3:]
(the goal, observable in MT1) shifted by +3 cm on each axis; count steps where the command changes.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
import csv, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import metaworld as mw
from metaworld.policies import ENV_POLICY_MAP

OUT = Path(__file__).resolve().parents[1] / 'out'


def probe(name):
    warnings.simplefilter('ignore')
    b = mw.MT1(name, seed=8701)
    e = b.train_classes[name]()
    e.set_task(b.train_tasks[0])
    o, _ = e.reset()
    pol = ENV_POLICY_MAP[name]()
    changed = 0
    for t in range(500):
        a = np.clip(pol.get_action(o.copy()), -1, 1)
        o2 = o.copy()
        o2[-3:] += 0.03
        a2 = np.clip(pol.get_action(o2), -1, 1)
        changed += int(not np.array_equal(a, a2))
        o, *_ = e.step(a)
    e.close()
    return dict(task=name, goal_sensitive_steps=changed)


if __name__ == '__main__':
    names = sorted(mw.MT1.ENV_NAMES)
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(probe, names))
    with (OUT / 'goal_use.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r['task'], r['goal_sensitive_steps'])
