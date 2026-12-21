"""Minari D4RL kitchen datasets: how open is each target subtask when its reward is first paid?

Reads the HDF5 files directly (no Minari install needed). For every episode and every target
subtask it finds the first step at which the stored reward counts the subtask (joint-space distance
to the goal < 0.3, the env's BONUS_THRESH), and records the joint value there, the largest opening
reached later in the episode, and the value at the last step.

Usage: python -I kitchen_minari_credit.py DATASET_ROOT OUT_DIR
  DATASET_ROOT contains kitchen/{complete,partial,mixed}-v2/data/main_data.hdf5
"""
import csv
import json
import os
import sys

import h5py
import numpy as np

ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
THRESH = 0.3
# index of the joint that carries the motion, and its reset value
PRIMARY = {"slide cabinet": 0, "microwave": 0, "hinge cabinet": 1, "light switch": 0,
           "bottom burner": 0, "top burner": 0}

rows = []
for name in ("complete-v2", "partial-v2", "mixed-v2"):
    path = os.path.join(ROOT, "kitchen", name, "data", "main_data.hdf5")
    with h5py.File(path, "r") as f:
        spec = json.loads(f.attrs["env_spec"])
        tasks = spec["kwargs"]["tasks_to_complete"]
        n_rew_mismatch = 0
        for ep_name in f.keys():
            ep = f[ep_name]
            ag = {t: ep["observations/achieved_goal"][t][()] for t in tasks}
            dg = {t: ep["observations/desired_goal"][t][()] for t in tasks}
            rew = ep["rewards"][()]
            sat = {t: np.linalg.norm(ag[t] - dg[t], axis=-1) < THRESH for t in tasks}
            recount = sum(sat[t][1:].astype(int) for t in tasks)
            n_rew_mismatch += int(np.any(np.abs(recount - rew) > 1e-9))
            for t in tasks:
                if t == "kettle":
                    continue
                i = PRIMARY[t]
                x = ag[t][:, i]
                goal = dg[t][0, i]
                x0 = x[0]
                direction = np.sign(goal - x0)
                hit = np.flatnonzero(sat[t])
                row = dict(dataset=name, episode=ep_name, task=t, steps=len(rew),
                           goal=float(goal), start=round(float(x0), 4),
                           credited=int(hit.size > 0))
                if hit.size:
                    k = int(hit[0])
                    prog = direction * (x - x0)
                    row.update(first_credit_step=k, value_at_first_credit=round(float(x[k]), 4),
                               max_opening_after=round(float(prog[k:].max()), 4),
                               final_value=round(float(x[-1]), 4),
                               credited_at_final_step=int(sat[t][-1]),
                               max_fraction_of_goal=round(float(prog.max() / abs(goal - x0)), 3))
                rows.append(row)
        print(f"{name}: tasks={tasks}, episodes={len(f.keys())}, episodes whose stored rewards "
              f"differ from the recount={n_rew_mismatch}")

keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0].keys()).index(k) if k in rows[0] else 99)
with open(os.path.join(OUT, "kitchen_minari_credit_per_episode.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)

print("\nPer dataset and subtask (credited episodes only):")
for name in ("complete-v2", "partial-v2", "mixed-v2"):
    for t in PRIMARY:
        cr = [r for r in rows if r["dataset"] == name and r["task"] == t and r["credited"]]
        if not cr:
            continue
        mx = np.array([r["max_fraction_of_goal"] for r in cr])
        fin = np.array([r["credited_at_final_step"] for r in cr])
        print(f"  {name:12s} {t:14s} credited in {len(cr):4d} episodes; peak opening < 50% of goal in "
              f"{int((mx < 0.5).sum()):3d}, < 75% in {int((mx < 0.75).sum()):3d}; "
              f"no longer credited at last step in {int((fin == 0).sum()):3d}; "
              f"median peak {np.median(mx):.2f} of goal")
