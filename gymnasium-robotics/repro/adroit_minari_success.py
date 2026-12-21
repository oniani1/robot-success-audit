"""Minari D4RL Adroit human datasets: when is `infos/success` first set, and does it last?

Usage: python -I adroit_minari_success.py DATASET_ROOT OUT_CSV
"""
import csv
import os
import sys

import h5py
import numpy as np

ROOT, OUT = sys.argv[1], sys.argv[2]
rows = []
for task in ("door", "hammer", "pen", "relocate"):
    path = os.path.join(ROOT, task, "human-v2", "data", "main_data.hdf5")
    with h5py.File(path, "r") as f:
        for name in f.keys():
            s = f[name]["infos/success"][()].astype(bool)
            idx = np.flatnonzero(s)
            # longest run of consecutive successful steps
            best = run = 0
            for v in s:
                run = run + 1 if v else 0
                best = max(best, run)
            rows.append(dict(task=task, episode=name, steps=len(s) - 1, success_at_reset=int(s[0]),
                             ever=int(idx.size > 0), first=int(idx[0]) if idx.size else -1,
                             final=int(s[-1]), frac_steps=round(float(s.mean()), 3), longest_run=best))
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for task in ("door", "hammer", "pen", "relocate"):
    r = [x for x in rows if x["task"] == task]
    print(f"{task:9s} n={len(r):3d} success_at_reset={sum(x['success_at_reset'] for x in r):3d} "
          f"ever={sum(x['ever'] for x in r):3d} final={sum(x['final'] for x in r):3d} "
          f"ever_but_not_final={sum(1 for x in r if x['ever'] and not x['final']):3d} "
          f"longest_run<20={sum(1 for x in r if x['ever'] and x['longest_run'] < 20):3d} "
          f"median_first={np.median([x['first'] for x in r if x['ever']]):.0f}")
