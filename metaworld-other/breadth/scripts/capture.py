"""Does replay success depend only on the distance between a test layout and the recording's layout?

For each task: distance d_i = ||rand_vec_i - rand_vec_source|| over randomized dimensions (Euclidean and
L-infinity). Report the best single-threshold rule 'success iff d < c' (accuracy, threshold), and where
the source layout sits inside the randomization box (0 = low edge, 1 = high edge, per dimension).
No simulation; reads out/layouts.csv.
"""
import csv, json
from pathlib import Path
import numpy as np
import metaworld as mw
from metaworld import _env_dict

OUT = Path(__file__).resolve().parents[1] / 'out'
rows = list(csv.DictReader((OUT / 'layouts.csv').open()))


def best_threshold(d, y):
    order = np.argsort(d)
    ds, ys = d[order], y[order]
    best = (((y == 0).mean()), 0.0)  # rule "never succeed"
    for k in range(1, len(ds) + 1):
        pred = np.zeros(len(ds), bool)
        pred[:k] = True
        acc = (pred == ys.astype(bool)).mean()
        thr = ds[k - 1] if k == len(ds) else 0.5 * (ds[k - 1] + ds[k])
        if acc > best[0]:
            best = (acc, thr)
    return best


res = []
for t in sorted({r['task'] for r in rows}):
    rs = [r for r in rows if r['task'] == t]
    src = np.array(json.loads([r for r in rs if r['seed'] == '8711'][0]['rand_vec']))
    test = [r for r in rs if r['seed'] != '8711']
    v = np.array([json.loads(r['rand_vec']) for r in test])
    y = np.array([int(r['replay_any']) for r in test])
    cls = _env_dict.ALL_V3_ENVIRONMENTS[t]
    e = cls()
    lo, hi = e._random_reset_space.low.astype(float), e._random_reset_space.high.astype(float)
    e.close()
    big = (hi - lo) > 0.005
    rel = (src - lo) / np.where(hi > lo, hi - lo, 1)
    d2 = np.linalg.norm((v - src)[:, big], axis=1)
    dinf = np.abs((v - src)[:, big]).max(1)
    a2, c2 = best_threshold(d2, y)
    ai, ci = best_threshold(dinf, y)
    res.append(dict(task=t, replay=int(y.sum()), randomized_dims=int(big.sum()),
                    source_position_in_box=' '.join(f'{x:.2f}' for x in rel[big]),
                    acc_euclid=round(a2, 2), thr_euclid_cm=round(c2 * 100, 2),
                    acc_linf=round(ai, 2), thr_linf_cm=round(ci * 100, 2),
                    base_rate_acc=round(max(y.mean(), 1 - y.mean()), 2)))
with (OUT / 'capture.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(res[0]))
    w.writeheader()
    w.writerows(res)
for r in sorted(res, key=lambda r: -r['replay']):
    print(f"{r['task']:28s} rep={r['replay']:3d} dims={r['randomized_dims']} src_pos=[{r['source_position_in_box']}] "
          f"euclid acc={r['acc_euclid']:.2f} thr={r['thr_euclid_cm']:.2f}cm  linf acc={r['acc_linf']:.2f} thr={r['thr_linf_cm']:.2f}cm  base={r['base_rate_acc']:.2f}")
