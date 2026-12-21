"""Classify full-length published-checkpoint rollouts saved by eval_ckpt.py.

Usage: python classify.py LABEL EVAL_INFO_JSON OUT_JSON file1.npz [file2.npz ...]
flags columns: L1, L2, any left-arm geom, R1, R2, any right-arm geom, table (cube contacts at each 50 Hz control step).
Left arm = receiver (blue in the article), right arm = donor (gold).
"""
import json
import sys
from math import sqrt

import numpy as np

LABEL, INFO, OUT, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
DWELL = 25          # 0.5 s at 50 Hz


def wilson(k, n, z=1.959964):
    c = (k + z * z / 2) / (n + z * z)
    h = z * sqrt(k * (1 - k / n) + z * z / 4) / (n + z * z)
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def longest(mask):
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


parts = [np.load(f) for f in files]
seeds = np.concatenate([p['seeds'] for p in parts])
R = np.concatenate([p['rewards'] for p in parts]).astype(int)
F = np.concatenate([p['flags'] for p in parts])
X = np.concatenate([p['xyz'] for p in parts])
S = np.concatenate([p['support'] for p in parts])
order = np.argsort(seeds)
seeds, R, F, X, S = seeds[order], R[order], F[order], X[order], S[order]
assert len(set(seeds.tolist())) == len(seeds)
published = {e['seed']: e for e in json.load(open(INFO))['per_episode']}

episodes = []
for i, seed in enumerate(seeds.tolist()):
    r, f, z = R[i], F[i], X[i, :, 2]
    l1, l2, left, r1, r2, right, table = f.T
    win = r == 4
    ep = dict(seed=seed, max_reward=int(r.max()), success=bool(win.any()))
    pub = published.get(seed)
    if pub is not None:
        ep['published_success'] = bool(pub['success'])
        ep['published_max_reward'] = pub['max_reward']
    if win.any():
        t1 = int(win.argmax())
        for zc in (0.05, 0.10):
            clear = (z > zc) & ~table
            recv = left & ~right & clear
            recv2 = l1 & l2 & ~right & clear
            ep[f'recv_end_{zc}'] = bool(recv[-1])
            ep[f'recv_bilateral_end_{zc}'] = bool(recv2[-1])
            ep[f'recv_dwell_{zc}'] = longest(recv[t1:])
            ep[f'recv_bilateral_dwell_{zc}'] = longest(recv2[t1:])
        lift = r1 & r2 & ~left & ~table & (z > 0.10)
        solo = l1 & l2 & ~right & ~table & (z > 0.10) & np.maximum.accumulate(lift)
        ep['study_ordered_transfer'] = bool(longest(solo) >= DWELL)
        released = np.flatnonzero(~right[t1:])
        ep['first4_step'] = t1 + 1
        ep['donor_touching_at_first4'] = bool(right[t1])
        ep['receiver_fingers_at_first4'] = int(l1[t1]) + int(l2[t1])
        ep['steps_first4_to_donor_release'] = int(released[0]) if released.size else None
        ep['n4'] = int(win.sum())
        ep['n4_with_donor_contact'] = int((win & right).sum())
        ep['final_reward'] = int(r[-1])
        ep['end'] = dict(L1=bool(l1[-1]), L2=bool(l2[-1]), left=bool(left[-1]), R1=bool(r1[-1]), R2=bool(r2[-1]),
                         right=bool(right[-1]), table=bool(table[-1]), z_m=round(float(z[-1]), 4))
        ep['support_first4_N'] = [round(float(v), 4) for v in S[i, t1]] if not np.isnan(S[i, t1]).any() else None
        ep['support_last_second_mean_N'] = [round(float(v), 4) for v in np.nanmean(S[i, -50:], axis=0)]
        on_table_end = bool(table[-1]) or z[-1] < 0.03
        if ep['recv_end_0.05']:
            cat = 'sustained: receiver alone holds cube at step 400'
        elif ep['recv_dwell_0.05'] >= DWELL:
            cat = 'sustained >=0.5 s, later lost'
        elif right[-1] and not on_table_end:
            cat = 'transient: donor still holds cube at step 400'
        elif on_table_end:
            cat = 'transient: cube dropped to table'
        else:
            cat = 'transient: other'
        ep['category'] = cat
    episodes.append(ep)

succ = [e for e in episodes if e['success']]
n, k = len(episodes), len(succ)
cats = {}
for e in succ:
    cats[e['category']] = cats.get(e['category'], 0) + 1
summary = dict(
    label=LABEL, episodes=n, seeds=[int(seeds.min()), int(seeds.max())],
    official_success=k, official_success_pct=round(100 * k / n, 1), official_success_wilson95=wilson(k, n),
    categories_among_successes=cats,
    sustained_any=sum(v for c, v in cats.items() if c.startswith('sustained')),
    strict_bilateral_receiver_end=sum(e['recv_bilateral_end_0.05'] for e in succ),
    strict_bilateral_receiver_dwell25=sum(e['recv_bilateral_dwell_0.05'] >= DWELL for e in succ),
    study_ordered_transfer=sum(e['study_ordered_transfer'] for e in succ),
    receiver_end_z10cm=sum(e['recv_end_0.1'] for e in succ),
    final_reward_4=sum(e['final_reward'] == 4 for e in succ),
    donor_touching_at_first4=sum(e['donor_touching_at_first4'] for e in succ),
    receiver_fingers_at_first4={str(j): sum(e['receiver_fingers_at_first4'] == j for e in succ) for j in (1, 2)},
    median_steps_first4_to_donor_release=float(np.median([e['steps_first4_to_donor_release'] for e in succ
                                                          if e['steps_first4_to_donor_release'] is not None])) if succ else None,
    never_released_after_first4=sum(e['steps_first4_to_donor_release'] is None for e in succ),
    max_reward_hist={str(v): sum(e['max_reward'] == v for e in episodes) for v in range(5)},
)
matched = [e for e in episodes if 'published_success' in e]
if matched:
    agree = sum(e['success'] == e['published_success'] for e in matched)
    summary['published_eval_info_match'] = dict(
        n=len(matched), agree=agree, published_success=sum(e['published_success'] for e in matched),
        ours_success=sum(e['success'] for e in matched),
        ours_only=[e['seed'] for e in matched if e['success'] and not e['published_success']],
        published_only=[e['seed'] for e in matched if e['published_success'] and not e['success']],
        max_reward_agree=sum(e['max_reward'] == e.get('published_max_reward') for e in matched))
json.dump(dict(summary=summary, episodes=episodes), open(OUT, 'w'), indent=1)
cols = ['seed', 'success', 'published_success', 'max_reward', 'published_max_reward', 'category', 'first4_step',
        'donor_touching_at_first4', 'receiver_fingers_at_first4', 'steps_first4_to_donor_release', 'n4',
        'n4_with_donor_contact', 'final_reward', 'recv_end_0.05', 'recv_dwell_0.05', 'recv_bilateral_end_0.05',
        'recv_bilateral_dwell_0.05', 'study_ordered_transfer', 'support_first4_N', 'support_last_second_mean_N', 'end']
with open(OUT.replace('.json', '.csv'), 'w', newline='') as fh:
    import csv
    wr = csv.DictWriter(fh, cols, extrasaction='ignore')
    wr.writeheader()
    for e in episodes:
        wr.writerow({c: e.get(c, '') for c in cols})
print(json.dumps(summary, indent=1))
