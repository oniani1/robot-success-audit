"""Re-run a sample of the saved breadth episodes in fresh processes and compare bit-for-bit.

Replay is run alone (no preceding live episode in the same env) to test for state carry-over.
Compares per-step success flags exactly and float32 rewards exactly against breadth/records/*.npz.
Also re-records the source tape (MT1 8711 index 0) and the four follow-up recordings (8712-8715)
for two tasks, replaying each on all 25 follow-up layouts (MT1 8703, indices 0-24).
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
import csv, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import metaworld as mw
from metaworld.policies import ENV_POLICY_MAP

ROOT = Path(__file__).resolve().parents[3]
REC = ROOT / 'breadth' / 'records'
REP = ROOT / 'breadth' / 'repeat'
OUT = Path(__file__).resolve().parents[1] / 'out'
SAMPLE = ['door-close-v3', 'drawer-close-v3', 'faucet-open-v3', 'plate-slide-side-v3', 'stick-push-v3',
          'basketball-v3', 'door-open-v3', 'faucet-close-v3', 'handle-press-v3', 'shelf-place-v3',
          'pick-place-v3', 'hammer-v3']
INDICES = list(range(0, 50, 5))  # 10 layouts per batch, 20 per task


def episode(e, task, name, tape=None):
    e.set_task(task)
    o, _ = e.reset()
    pol = ENV_POLICY_MAP[name]()
    acts, flags, rews = [], [], []
    for t in range(500):
        a = np.clip(pol.get_action(o), -1, 1) if tape is None else tape[t].copy()
        acts.append(a)
        o, r, term, trunc, info = e.step(a)
        flags.append(bool(info['success']))
        rews.append(r)
    return np.array(acts, dtype=float), np.array(flags), np.float32(rews)


def check(name):
    warnings.simplefilter('ignore')
    with np.load(REC / (name + '.npz')) as z:
        tape = z['actions']
        stored = np.unpackbits(z['flags'], axis=1, count=500).astype(bool)
        srw = z['rewards']
    res = dict(task=name)
    b = mw.MT1(name, seed=8711)
    e = b.train_classes[name]()
    src, _, _ = episode(e, b.train_tasks[0], name)
    e.close()
    res['source_tape_identical'] = int(np.array_equal(src, tape))
    fl_ok = rw_ok = lfl_ok = lrw_ok = n = 0
    for seed in (8701, 8702):
        b = mw.MT1(name, seed=seed)
        e = b.train_classes[name]()
        for i in INDICES:
            row = (seed - 8701) * 100 + 2 * i
            _, f, r = episode(e, b.train_tasks[i], name, tape)       # replay first, alone
            fl_ok += np.array_equal(f, stored[row + 1])
            rw_ok += np.array_equal(r, srw[row + 1])
            _, f, r = episode(e, b.train_tasks[i], name)             # then live
            lfl_ok += np.array_equal(f, stored[row])
            lrw_ok += np.array_equal(r, srw[row])
            n += 1
        e.close()
    res.update(episodes=n, replay_flags_equal=fl_ok, replay_rewards_equal=rw_ok,
               live_flags_equal=lfl_ok, live_rewards_equal=lrw_ok)
    return res


def followup(name):
    warnings.simplefilter('ignore')
    saved = list(csv.DictReader((REP / (name + '.csv')).open()))
    hold = mw.MT1(name, seed=8703)
    env = hold.train_classes[name]()
    counts, match = [], 0
    for k, seed in enumerate(range(8712, 8716)):
        b = mw.MT1(name, seed=seed)
        e = b.train_classes[name]()
        tape, _, _ = episode(e, b.train_tasks[0], name)
        e.close()
        c = 0
        for i in range(25):
            _, f, r = episode(env, hold.train_tasks[i], name, tape)
            s = saved[25 * k + i]
            match += int(int(f.any()) == int(s['any_hit']) and int(f.sum()) == int(s['hit_steps']))
            c += int(f.any())
        counts.append(c)
    env.close()
    return dict(task=name, recount=counts, rows_matching_saved=match)


if __name__ == '__main__':
    with ProcessPoolExecutor(4) as pool:
        res = list(pool.map(check, SAMPLE))
        fu = list(pool.map(followup, ['faucet-close-v3', 'handle-press-v3']))
    for r in res:
        print(r)
    for r in fu:
        print(r)
    with (OUT / 'determinism.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
    with (OUT / 'followup_recount.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(fu[0]))
        w.writeheader()
        w.writerows(fu)
