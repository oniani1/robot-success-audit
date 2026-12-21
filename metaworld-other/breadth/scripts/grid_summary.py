"""Summarize out/grid_scan.csv: trapezoid-weighted success fraction (unbiased for a uniform layout
distribution on a regular grid with endpoints) and the location of failures. No simulation."""
import csv
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[1] / 'out'
rows = list(csv.DictReader((OUT / 'grid_scan.csv').open()))
res = []
for t in dict.fromkeys(r['task'] for r in rows):
    rs = [r for r in rows if r['task'] == t]
    vk = [k for k in rs[0] if k.startswith('v') and rs[0][k] != '']
    V = np.array([[float(r[k]) for k in vk] for r in rs])
    var = [j for j in range(V.shape[1]) if len(np.unique(V[:, j])) > 1]
    w = np.ones(len(rs))
    for j in var:
        u = np.unique(V[:, j])
        w *= np.where(np.isin(V[:, j], [u.min(), u.max()]), 0.5, 1.0)
    y = np.array([int(r['any_hit']) for r in rs])
    e = np.array([int(r['end_hit']) for r in rs])
    fails = V[y == 0][:, var] if (y == 0).any() else np.empty((0, len(var)))
    desc = ''
    if len(fails):
        lo, hi = V[:, var].min(0), V[:, var].max(0)
        rel = (fails - lo) / np.where(hi > lo, hi - lo, 1)
        desc = '; '.join(f'dim{vk[var[j]]} fail rel range [{rel[:, j].min():.2f},{rel[:, j].max():.2f}]' for j in range(len(var)))
    res.append(dict(task=t, grid_points=len(rs), any_hit=int(y.sum()), any_frac_plain=round(y.mean(), 3),
                    any_frac_trapezoid=round(float((w * y).sum() / w.sum()), 3),
                    end_frac_trapezoid=round(float((w * e).sum() / w.sum()), 3), failures=desc))
    print(res[-1])
with (OUT / 'grid_summary.csv').open('w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(res[0]))
    wr.writeheader()
    wr.writerows(res)
