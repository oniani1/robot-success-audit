"""Per (task, init): spread across reset seeds of fixture pose, object world pose, and object pose
relative to the fixture it starts on, after the evaluation wait."""
import csv
import sys
from collections import defaultdict

import numpy as np

rows = list(csv.DictReader(open(sys.argv[1], newline="")))
g = defaultdict(list)
for r in rows:
    g[(r["suite"], r["index"], r["task"], r["init"])].append(r)
print("task init | fixture x/y span mm | object start x/y span mm | object settled x/y span mm | "
      "object-in-fixture-frame x/y span mm | tilt deg min..max | success")
for (s, i, t, k), rs in g.items():
    def span(a, b):
        x = np.array([float(r[a]) for r in rs]); y = np.array([float(r[b]) for r in rs])
        return f"{1000 * np.ptp(x):5.1f}/{1000 * np.ptp(y):5.1f}"
    tilt = [float(r["zaxis_tilt_deg"]) for r in rs]
    print(f"{s}:{i} {t[:40]:40s} init{k} | {span('fix_x', 'fix_y')} | {span('obj0_x', 'obj0_y')} | "
          f"{span('obj_x', 'obj_y')} | {span('rel_x', 'rel_y')} | {min(tilt):5.1f}..{max(tilt):5.1f} | "
          f"{sum(r['success'] == '1' for r in rs)}/{len(rs)}")
