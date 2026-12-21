"""Alternative success rules on the same rollouts, plus event timing for the drop and the speed outlier.

Usage: python -I extra_policy_stats.py SUMMARY_JSON OUT_JSON file1.npz [file2.npz ...]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from insertion_geometry import geometry  # noqa: E402

SUMMARY, OUT, files = sys.argv[1], sys.argv[2], sys.argv[3:]
parts = [np.load(f) for f in files]
names = [str(x) for x in parts[0]['flag_names']]
I = {n: i for i, n in enumerate(names)}
data = {}
for p in parts:
    for i, s in enumerate(p['seeds']):
        data[int(s)] = dict(r=p['rewards'][i].astype(int), f=p['flags'][i], q=p['qpos'][i])
eps = {e['seed']: e for e in json.load(open(SUMMARY))['episodes']}


def longest(mask):
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


rules = {}
n = len(data)
for T in (400, 500):
    for name, fn in {
        'any_step_reward4 (official)': lambda r, f, dep: (r == 4).any(),
        'final_step_reward4': lambda r, f, dep: r[-1] == 4,
        '>=10_consecutive_reward4': lambda r, f, dep: longest(r == 4) >= 10,
        '>=25_consecutive_reward4': lambda r, f, dep: longest(r == 4) >= 25,
        'reward4_any_and_peg>=10mm_deep_at_end': lambda r, f, dep: (r == 4).any() and (f[-1, I['pin_any']] or dep[-1] >= 0.010),
        'reward4_any_and_peg>=15mm_deep_at_end': lambda r, f, dep: (r == 4).any() and (f[-1, I['pin_any']] or dep[-1] >= 0.015),
    }.items():
        k = 0
        for s, x in data.items():
            dep = geometry(x['q'][1:T + 1])[0]
            k += bool(fn(x['r'][:T], x['f'][:T], dep))
        rules[f'{name} @ {T} steps'] = dict(success=k, pct=round(100 * k / n, 1))

events = {}
for s in (1158, 1243):
    x = data[s]
    q = x['q']
    speed = np.linalg.norm(np.diff(q[:, 16:19], axis=0), axis=1) / 0.02
    f = x['f']
    t_fast = int(speed.argmax())
    held = f[:, I['peg_rightarm']]
    table = f[:, I['peg_table']]
    events[str(s)] = dict(
        success=bool((x['r'] == 4).any()), first4=int((x['r'] == 4).argmax() + 1) if (x['r'] == 4).any() else None,
        max_speed_m_s=round(float(speed.max()), 2), max_speed_step=t_fast + 1,
        peg_z_mm_around_max_speed=[round(1000 * float(v), 1) for v in q[max(0, t_fast - 2):t_fast + 4, 18]],
        last_right_arm_contact_step=int(np.flatnonzero(held)[-1] + 1) if held.any() else None,
        first_peg_table_after_first4=(int(np.flatnonzero(table[(x['r'] == 4).argmax():])[0] + (x['r'] == 4).argmax() + 1)
                                      if (x['r'] == 4).any() and table[(x['r'] == 4).argmax():].any() else None),
        rewards_400_500_hist={str(v): int((x['r'][400:] == v).sum()) for v in range(5)},
        steps_over_2m_s=[int(t + 1) for t in np.flatnonzero(speed > 2)][:20])

credited = [s for s, x in data.items() if (x['r'] == 4).any()]
runs = sorted(int(longest(data[s]["r"] == 4)) for s in credited)
out = dict(alternative_rules=rules, events=events,
           credited=len(credited), longest_consecutive_reward4_after_credit=runs,
           credited_with_final_reward4=int(sum(data[s]["r"][-1] == 4 for s in credited)))
json.dump(out, open(OUT, 'w'), indent=1)
print(json.dumps(out, indent=1))
