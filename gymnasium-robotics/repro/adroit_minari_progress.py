"""Minari D4RL Adroit human demos: task progress vs the `success` label.

door: obs[28] = door hinge angle (success at >= 1.35 rad); hammer: obs[26] = nail insertion
nail_dir (success needs the nail head within 1 cm of the goal site, i.e. nail_dir > ~0.081 m).

Usage: python -I adroit_minari_progress.py DATASET_ROOT OUT_CSV
"""
import csv
import os
import sys

import h5py
import numpy as np

ROOT, OUT = sys.argv[1], sys.argv[2]
rows = []
for task, col in (("door", 28), ("hammer", 26)):
    with h5py.File(os.path.join(ROOT, task, "human-v2", "data", "main_data.hdf5"), "r") as f:
        for name in sorted(f.keys(), key=lambda s: int(s.split("_")[1])):
            o = f[name]["observations"][()]
            s = f[name]["infos/success"][()].astype(bool)
            x = o[:, col]
            rows.append(dict(task=task, episode=name, steps=len(x) - 1, start=round(float(x[0]), 4),
                             max=round(float(x.max()), 4), final=round(float(x[-1]), 4),
                             step_of_max=int(x.argmax()), success_ever=int(s.any())))
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r)
