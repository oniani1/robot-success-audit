"""Recount the breadth headline numbers from the raw NPZ flag arrays (not from summary.csv).

Also: live-vs-replay identity per task, Wilson intervals per task, and a task-clustered
bootstrap for the pooled replay rate. No simulation.
"""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
REC = ROOT / 'breadth' / 'records'
REP = ROOT / 'breadth' / 'repeat'
OUT = Path(__file__).resolve().parents[1] / 'out'


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


tasks = sorted(p.stem for p in REC.glob('*.npz'))
assert len(tasks) == 50
rows = []
live_tot = rep_tot = 0
for t in tasks:
    with np.load(REC / (t + '.npz')) as z:
        flags = np.unpackbits(z['flags'], axis=1, count=500).astype(bool)
        rw = z['rewards']
        tape = z['actions']
        src_hit = int(z['source_hit'])
    live, rep = flags[0::2], flags[1::2]
    lrw, rrw = rw[0::2], rw[1::2]
    L, R = int(live.any(1).sum()), int(rep.any(1).sum())
    live_tot += L
    rep_tot += R
    same_flags = int(np.all(live == rep, axis=1).sum())
    same_rewards = int(np.all(lrw == rrw, axis=1).sum())
    lo, hi = wilson(R, 100)
    llo, lhi = wilson(L, 100)
    rows.append(dict(task=t, source_hit=src_hit, live=L, live_lo=round(llo, 3), live_hi=round(lhi, 3),
                     replay=R, replay_lo=round(lo, 3), replay_hi=round(hi, 3),
                     replay_end=int(rep[:, -1].sum()), live_end=int(live[:, -1].sum()),
                     batch1=int(rep[:50].any(1).sum()), batch2=int(rep[50:].any(1).sum()),
                     rows_identical_flags=same_flags, rows_identical_rewards=same_rewards,
                     tape_unique_rows=len(np.unique(tape, axis=0))))
print('live total', live_tot, 'replay total', rep_tot)

# Follow-up
fu = {}
for p in sorted(REP.glob('*.csv')):
    rs = list(csv.DictReader(p.open()))
    assert len(rs) == 100
    k = sum(int(r['any_hit']) for r in rs)
    per = [sum(int(r['any_hit']) for r in rs[25 * j:25 * j + 25]) for j in range(4)]
    fu[p.stem] = (k, per)
print('follow-up tasks', len(fu), 'hits', sum(v[0] for v in fu.values()), '/', 100 * len(fu))
for t, (k, per) in fu.items():
    print('  ', t, k, per)
plates = [t for t in fu if t.startswith('plate')]
print('follow-up without the 3 plate tasks', sum(fu[t][0] for t in fu if t not in plates), '/', 100 * (len(fu) - len(plates)))
for r in rows:
    r['follow_up'] = fu[r['task']][0] if r['task'] in fu else ''
    if r['task'] in fu:
        lo, hi = wilson(fu[r['task']][0], 100)
        r['follow_lo'], r['follow_hi'] = round(lo, 3), round(hi, 3)
    else:
        r['follow_lo'] = r['follow_hi'] = ''

# Primary-sample score of the ten follow-up tasks on their original 100 layouts
sel = [r for r in rows if r['task'] in fu]
print('ten selected tasks: primary replay', sum(r['replay'] for r in sel), '/', 100 * len(sel))

# Pooled replay rate and task-clustered bootstrap (tasks resampled with replacement)
rng = np.random.default_rng(20261218)
per_task = np.array([r['replay'] for r in rows]) / 100
boot = np.array([per_task[rng.integers(0, 50, 50)].mean() for _ in range(20000)])
print('pooled replay rate %.4f; naive binomial Wilson 95%% %s; task-clustered bootstrap 95%% [%.3f, %.3f]' % (
    rep_tot / 5000, tuple(round(x, 4) for x in wilson(rep_tot, 5000)), *np.percentile(boot, [2.5, 97.5])))
print('tasks by replay band: 100:', sum(r['replay'] == 100 for r in rows), ' >=80:', sum(r['replay'] >= 80 for r in rows),
      ' 0:', sum(r['replay'] == 0 for r in rows), ' 1-20:', sum(0 < r['replay'] <= 20 for r in rows))
print('tasks whose live rows equal replay rows in all 100 layouts (flags & rewards):',
      [r['task'] for r in rows if r['rows_identical_rewards'] == 100])
with (OUT / 'recount.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
