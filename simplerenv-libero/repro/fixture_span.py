"""Across the 50 evaluation episodes of each task (init-state scan), how far do fixture bodies move?
Objects are restored from the init file; fixtures are re-drawn at every reset."""
import csv
import glob
import os
import sys
from collections import defaultdict

import numpy as np

pos = defaultdict(lambda: defaultdict(list))
for p in sorted(glob.glob(os.path.join(sys.argv[1], "initscan_*.csv"))):
    for r in csv.DictReader(open(p, newline="", encoding="utf-8-sig")):
        for item in filter(None, r["fixture_xy"].split(";")):
            name, xy = item.split("=")
            pos[(r["suite"], int(r["index"]))][name].append([float(v) for v in xy.split(",")])
suite_max = defaultdict(float)
ntask = defaultdict(int)
for (s, i), fx in sorted(pos.items()):
    spans = {f: 1000 * np.ptp(np.array(v), axis=0) for f, v in fx.items()}
    m = max(float(np.max(v)) for v in spans.values())
    suite_max[s] = max(suite_max[s], m)
    ntask[s] += 1
print("suite: tasks with fixtures, max per-axis span of a fixture across 50 episodes (mm)")
for s in suite_max:
    print(f"  {s}: {ntask[s]} tasks, {suite_max[s]:.1f} mm")
