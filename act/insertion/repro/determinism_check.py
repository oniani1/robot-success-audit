"""Compare two independent runs of the same seeds over their common steps (GPU/render nondeterminism bound).

Usage: python -I determinism_check.py RUN_A.npz[,RUN_A2.npz] RUN_B.npz[,RUN_B2.npz] OUT_JSON
"""
import json
import sys

import numpy as np


def load(arg):
    parts = [np.load(f) for f in arg.split(',')]
    out = {}
    for p in parts:
        for i, s in enumerate(p['seeds']):
            out[int(s)] = dict(rewards=p['rewards'][i].astype(int), qpos=p['qpos'][i])
    return out


A, B = load(sys.argv[1]), load(sys.argv[2])
rows = []
for s in sorted(set(A) & set(B)):
    T = min(len(A[s]['rewards']), len(B[s]['rewards']))
    ra, rb = A[s]['rewards'][:T], B[s]['rewards'][:T]
    qa, qb = A[s]['qpos'][:T + 1], B[s]['qpos'][:T + 1]
    diff = np.abs(qa - qb).max(axis=1)
    first_div = int(np.argmax(diff > 0)) if (diff > 0).any() else None
    rows.append(dict(seed=s, steps=T, rewards_identical=bool((ra == rb).all()),
                     success_a=bool((ra == 4).any()), success_b=bool((rb == 4).any()),
                     first4_a=int((ra == 4).argmax() + 1) if (ra == 4).any() else 0,
                     first4_b=int((rb == 4).argmax() + 1) if (rb == 4).any() else 0,
                     max_reward_a=int(ra.max()), max_reward_b=int(rb.max()),
                     qpos_bit_identical=bool((diff == 0).all()), first_qpos_divergence_step=first_div,
                     max_abs_qpos_diff=float(diff.max())))
summary = dict(n=len(rows), bit_identical=sum(r['qpos_bit_identical'] for r in rows),
               rewards_identical=sum(r['rewards_identical'] for r in rows),
               success_agree=sum(r['success_a'] == r['success_b'] for r in rows),
               max_reward_agree=sum(r['max_reward_a'] == r['max_reward_b'] for r in rows))
json.dump(dict(summary=summary, seeds=rows), open(sys.argv[3], 'w'), indent=1)
print(json.dumps(summary))
for r in rows:
    print(r)
