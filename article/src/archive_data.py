"""data/archive_returns.csv from the pinned public archive (ml-jku/meta-world 2M/basketball-v2.npz, sha256 2cdabaee...).

Per episode: return, whether it ever reached the credited zone (reward 10), whether the ball centre crossed the rim plane
downward within 80 mm of the hoop axis (the audit's original screen), and whether it did so within 34 mm, the radius
inside which a ball clears the rim (through_hoop). One 80 mm crossing (episode 9830, 79.7 mm) passes outside the rim.
Run:  python -I x-article-v2/src/archive_data.py <data>/downloads/mljku/basketball-v2.npz
"""
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

PINNED = '2cdabaee538b47b0ee661d08d92cda0b47e660b2f55bcd5f7b293e078de3f7b6'
OUT = Path(__file__).resolve().parents[1] / 'data' / 'archive_returns.csv'


def main(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == PINNED, 'archive does not match the pinned file'
    with np.load(path, allow_pickle=False) as d:
        obs, nxt, rew = d['observations'].astype(np.float64), d['next_observations'].astype(np.float64), d['rewards'].astype(np.float64).ravel()
    E = len(rew) // 200
    O, N, R = obs.reshape(E, 200, 39), nxt.reshape(E, 200, 39), rew.reshape(E, 200)
    S = np.concatenate([O[:, :1], N], axis=1)
    ball, hoop = S[:, :, 4:7], S[:, 0, 36:39][:, None]
    z = ball[:, :, 2] - hoop[:, :, 2]
    radius = np.full(E, np.inf)
    for e in np.flatnonzero(((z[:, :-1] > 0) & (z[:, 1:] <= 0)).any(1)):
        i = np.flatnonzero((z[e, :-1] > 0) & (z[e, 1:] <= 0))
        f = z[e, i] / (z[e, i] - z[e, i + 1])
        xy = ball[e, i, :2] + f[:, None] * (ball[e, i + 1, :2] - ball[e, i, :2]) - hoop[e, 0, :2]
        radius[e] = np.linalg.norm(xy, axis=1).min()
    with OUT.open('w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['episode', 'ret', 'reached_zone', 'crossed_80mm', 'through_hoop', 'crossing_radius_mm'])
        for e in range(E):
            w.writerow([e, round(float(R[e].sum()), 2), int((R[e] == 10).any()), int(radius[e] <= 0.08), int(radius[e] <= 0.034),
                        '' if np.isinf(radius[e]) else round(float(radius[e]) * 1000, 1)])
    through = radius <= 0.034
    print(OUT.name, 'episodes', E, 'reached zone', int((R == 10).any(1).sum()), 'crossed 80 mm', int((radius <= 0.08).sum()),
          'through hoop', int(through.sum()), 'median return through', round(float(np.median(R.sum(1)[through])), 1))


if __name__ == '__main__':
    main(sys.argv[1])
