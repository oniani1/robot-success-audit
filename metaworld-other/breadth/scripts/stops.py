"""During the saved open-loop replays, does the articulated part actually stop at its joint limit?

Replays each task's saved tape on the 100 test layouts (MT1 8701/8702) and records the object
joint value every step. Reports, per task: joint value at first success, maximum excursion past the
nearer limit, final value, and whether success at step 500 coincides with resting at/over a limit.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
import csv, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import metaworld as mw

ROOT = Path(__file__).resolve().parents[3]
REC = ROOT / 'breadth' / 'records'
OUT = Path(__file__).resolve().parents[1] / 'out'
TASKS = {  # task: (joint, limit the task drives toward: 'lo' or 'hi')
    'door-close-v3': ('doorjoint', 'hi'), 'drawer-close-v3': ('goal_slidey', 'hi'),
    'faucet-open-v3': ('knob_Joint_1', 'hi'), 'faucet-close-v3': ('knob_Joint_1', 'lo'),
    'handle-press-v3': (None, 'lo'), 'handle-press-side-v3': (None, 'lo'),
    'button-press-wall-v3': ('btnbox_joint', 'lo'), 'drawer-open-v3': ('goal_slidey', 'lo'),
    'window-close-v3': ('window_slide', 'lo'), 'door-open-v3': ('doorjoint', 'lo'),
    'lever-pull-v3': ('LeverAxis', 'lo'),
}


def joint_id(m, name):
    if name:
        return m.joint(name).id
    for j in range(m.njnt):
        if not m.joint(j).name.startswith(('right_j', 'r_close', 'l_close')) and m.jnt_type[j] in (2, 3):
            return j


def run(name):
    warnings.simplefilter('ignore')
    jn, side = TASKS[name]
    with np.load(REC / (name + '.npz')) as z:
        tape = z['actions']
        stored = np.unpackbits(z['flags'], axis=1, count=500).astype(bool)
    out = []
    for seed in (8701, 8702):
        b = mw.MT1(name, seed=seed)
        e = b.train_classes[name]()
        j = joint_id(e.model, jn)
        adr = e.model.jnt_qposadr[j]
        lo, hi = e.model.jnt_range[j]
        lim = hi if side == 'hi' else lo
        sign = 1 if side == 'hi' else -1
        for i, task in enumerate(b.train_tasks):
            e.set_task(task)
            e.reset()
            q, f = [], []
            for t in range(500):
                _, r, _, _, info = e.step(tape[t].copy())
                q.append(float(e.data.qpos[adr]))
                f.append(bool(info['success']))
            q, f = np.array(q), np.array(f)
            row = (seed - 8701) * 100 + 2 * i + 1
            assert np.array_equal(f, stored[row])
            over = sign * (q - lim)  # >0 means past the limit in the driven direction
            out.append(dict(task=name, seed=seed, index=i, lo=lo, hi=hi, driven_limit=lim,
                            any_hit=int(f.any()), end_hit=int(f[-1]),
                            q_first=q[np.argmax(f)] if f.any() else '',
                            max_past_limit=float(over.max()), final_past_limit=float(over[-1]),
                            q_final=float(q[-1])))
        e.close()
    return out


if __name__ == '__main__':
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(run, list(TASKS)):
            rows.extend(r)
            h = [x for x in r if x['any_hit']]
            unit = 'deg' if r[0]['task'] in ('door-close-v3', 'faucet-open-v3', 'faucet-close-v3', 'door-open-v3', 'lever-pull-v3') else 'mm'
            k = 57.29578 if unit == 'deg' else 1000
            mp = np.array([x['max_past_limit'] for x in r]) * k
            fp = np.array([x['final_past_limit'] for x in r]) * k
            print(f"{r[0]['task']:22s} driven limit {r[0]['driven_limit']:+.3f}  replay hits {len(h)}  end {sum(x['end_hit'] for x in r)}  "
                  f"max past limit [{unit}] median {np.median(mp):.2f} max {mp.max():.2f}  final past limit median {np.median(fp):.2f} "
                  f"(hits only: median {np.median([x['max_past_limit']*k for x in h]) if h else float('nan'):.2f})", flush=True)
    with (OUT / 'stops.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
