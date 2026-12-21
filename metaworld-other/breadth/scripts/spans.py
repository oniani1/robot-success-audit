"""Per-task randomization spans from out/layouts.csv (no simulation)."""
import csv, json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[1] / 'out'
rows = list(csv.DictReader((OUT / 'layouts.csv').open()))
tasks = sorted({r['task'] for r in rows})


def arr(rs, k):
    return np.array([json.loads(r[k]) for r in rs], dtype=float)


def maxpair(a):
    d = np.linalg.norm(a[:, None, :] - a[None, :, :], axis=2)
    return d.max()


res = []
for t in tasks:
    rs = [r for r in rows if r['task'] == t]
    src = [r for r in rs if r['seed'] == '8711'][0]
    test = [r for r in rs if r['seed'] != '8711']
    assert len(test) == 100
    rv = arr(test, 'rand_vec')
    span = rv.max(0) - rv.min(0)
    tp = arr(test, 'target_pos')
    o1 = arr(test, 'obj1')
    o2 = arr(test, 'obj2')
    hand = arr(test, 'hand')
    rv0 = np.array(json.loads(src['rand_vec']))
    dist_src = np.linalg.norm(rv - rv0, axis=1)
    rep = np.array([int(r['replay_any']) for r in test])
    live = np.array([int(r['live_any']) for r in test])
    off = tp - o1
    res.append(dict(
        task=t,
        rand_dims=int((span > 1e-9).sum()),
        rand_span=' '.join(f'{s*100:.1f}' for s in span),
        unique_rand_vec=len({r['rand_vec'] for r in test}),
        unique_physical=len({r['physical'] for r in test}),
        unique_layout_fp=len({r['layout'] for r in test}),
        target_span_cm=' '.join(f'{s*100:.1f}' for s in (tp.max(0) - tp.min(0))),
        target_maxpair_cm=round(maxpair(tp) * 100, 2),
        obj1_maxpair_cm=round(maxpair(o1) * 100, 2),
        obj2_maxpair_cm=round(maxpair(o2) * 100, 2),
        hand_maxpair_mm=round(maxpair(hand) * 1000, 3),
        target_minus_obj1_maxpair_cm=round(maxpair(off) * 100, 2),
        src_dist_cm_median=round(np.median(dist_src) * 100, 2),
        src_dist_cm_hit_median=round(np.median(dist_src[rep == 1]) * 100, 2) if rep.any() else '',
        src_dist_cm_miss_median=round(np.median(dist_src[rep == 0]) * 100, 2) if (rep == 0).any() else '',
        src_dist_cm_hit_max=round(dist_src[rep == 1].max() * 100, 2) if rep.any() else '',
        src_dist_cm_miss_min=round(dist_src[rep == 0].min() * 100, 2) if (rep == 0).any() else '',
        replay=int(rep.sum()), live=int(live.sum()),
    ))
with (OUT / 'spans.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(res[0]))
    w.writeheader()
    w.writerows(res)
for r in sorted(res, key=lambda r: -r['replay']):
    print(f"{r['task']:30s} rep={r['replay']:3d} live={r['live']:3d} dims={r['rand_dims']} span_cm=[{r['rand_span']}] "
          f"phys={r['unique_physical']:3d} tgt_pair={r['target_maxpair_cm']:6.2f} obj1_pair={r['obj1_maxpair_cm']:6.2f} "
          f"tgt-obj={r['target_minus_obj1_maxpair_cm']:6.2f} hit_max_d={r['src_dist_cm_hit_max']} miss_min_d={r['src_dist_cm_miss_min']}")
