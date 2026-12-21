"""Original D4RL (hand_dapg_v1) vs Minari D4RL/*-human-v2: does each human demo reach the success
threshold? door: obs[28] hinge angle >= 1.35 rad; hammer: obs[26] nail insertion > 0.081 m
(nail head within 1 cm of the goal site). D4RL episodes are split at `timeouts`.

Usage: python -I adroit_d4rl_vs_minari.py D4RL_DIR MINARI_ROOT OUT_CSV
"""
import csv
import os
import sys

import h5py
import numpy as np

D4RL, MIN, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SPEC = {"door": (28, 1.35), "hammer": (26, 0.081)}
rows = []
for task, (col, thr) in SPEC.items():
    with h5py.File(os.path.join(D4RL, f"{task}-human-v1.hdf5"), "r") as f:
        obs = f["observations"][()]
        ends = np.flatnonzero(f["timeouts"][()]) + 1
        starts = np.concatenate([[0], ends[:-1]])
        d4 = [obs[a:b, col] for a, b in zip(starts, ends)]
    with h5py.File(os.path.join(MIN, task, "human-v2", "data", "main_data.hdf5"), "r") as f:
        names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        mi = [f[n]["observations"][()][:, col] for n in names]
        mi_succ = [bool(f[n]["infos/success"][()].any()) for n in names]
    for i, (a, b, s) in enumerate(zip(d4, mi, mi_succ)):
        rows.append(dict(task=task, episode=i, d4rl_len=len(a), minari_len=len(b) - 1,
                         d4rl_max=round(float(a.max()), 4), minari_max=round(float(b.max()), 4),
                         d4rl_reaches_threshold=int(a.max() >= thr if task == "door" else a.max() > thr),
                         minari_success_label=int(s),
                         first_obs_abs_diff=round(float(abs(a[0] - b[0])), 6)))
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for task in SPEC:
    r = [x for x in rows if x["task"] == task]
    print(f"{task}: episodes D4RL={len(r)}; D4RL demos reaching threshold={sum(x['d4rl_reaches_threshold'] for x in r)}; "
          f"Minari demos labelled success={sum(x['minari_success_label'] for x in r)}; "
          f"median max D4RL={np.median([x['d4rl_max'] for x in r]):.4f} vs Minari={np.median([x['minari_max'] for x in r]):.4f}")
    for x in r[:6]:
        print("   ", x)
