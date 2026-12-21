"""Extra checks on my stock replays: tie details, backboard contact during the hold, statistics with
fits and layouts as units, return truncated at first success, and the observation-rate exit10 rule."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "out"
CACHE = OUT / "cache"


def load(kind, src, fit, seed):
    return dict(np.load(CACHE / f"{kind}-{src}-{fit}-{seed}.npz"))


def labels(kind):
    with open(OUT / f"labels_{kind}.csv", newline="") as f:
        return {(r["source"], int(r["fit"]), int(r["seed"]), int(r["task"])): r for r in csv.DictReader(f)}


def basket_step(positions, hoop_xy):
    """Re-typed from learning/basket_event.py (the article's proposed observation-rate check)."""
    x0, y0 = hoop_xy
    previous = None
    above = pending = False
    for step, (x, y, z) in enumerate(positions):
        if previous is not None:
            a, b, h = previous
            if z >= h:
                pending = False
            if above and h > .249 >= z:
                f = (h - .249) / (h - z)
                pending = np.hypot(a + f * (x - a) - x0, b + f * (y - b) - y0) < .010
            if pending and z < .208:
                return step
        above |= z > .290
        previous = x, y, z
    return None


def stats(kind):
    L = labels(kind)
    res = {}
    fits = range(5)
    lay = [(s, t) for s in (9017, 9018) for t in range(50)]
    S = np.array([[[int(L[(src, f, s, t)]["success"]) for (s, t) in lay] for f in fits] for src in ("script", "center")])
    P = np.array([[[int(L[(src, f, s, t)]["basket"]) for (s, t) in lay] for f in fits] for src in ("script", "center")])
    E = np.array([[[int(L[(src, f, s, t)]["end"]) for (s, t) in lay] for f in fits] for src in ("script", "center")])
    for name, X in (("success", S), ("basket", P), ("end", E)):
        rates = X.mean(2) * 100  # (arm, fit)
        d = rates[1] - rates[0]
        tcrit = 2.7764451051977987  # t(0.975, 4)
        ci = (d.mean() - tcrit * d.std(ddof=1) / np.sqrt(5), d.mean() + tcrit * d.std(ddof=1) / np.sqrt(5))
        # two-way bootstrap: resample fits and layouts independently (crossed design)
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(4000):
            fi = rng.integers(0, 5, 5)
            li = rng.integers(0, 100, 100)
            boots.append((X[1][np.ix_(fi, li)].mean() - X[0][np.ix_(fi, li)].mean()) * 100)
        res[name] = dict(rate_by_fit_A=rates[0].tolist(), rate_by_fit_B=rates[1].tolist(), diff_by_fit=d.tolist(),
                         mean_diff_pp=float(d.mean()), fit_t_ci95_pp=[float(ci[0]), float(ci[1])],
                         crossed_bootstrap_ci95_pp=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))])
    # layout-level consistency: per layout, number of B fits with a basket and A fits with a success
    res["B_baskets_per_layout_hist"] = Counter(P[1].sum(0).tolist())
    res["A_success_per_layout_hist"] = Counter(S[0].sum(0).tolist())
    return res


def main():
    res = {}
    # Ties, from my own replays
    ties = []
    tie_clean = 0
    tie_pads = 0
    tie_A10 = 0
    L = labels("clock")
    trunc_b_wins = 0
    joint = 0
    backboard = []
    first_shift = []
    for fit in range(5):
        for seed in (9017, 9018):
            A, B = load("clock", "script", fit, seed), load("clock", "center", fit, seed)
            for i in range(50):
                fa = int(A["succ"][i].argmax()) if A["succ"][i].any() else 0
                fb = int(B["succ"][i].argmax()) if B["succ"][i].any() else 0
                if fa:
                    # hold phase contact with the backboard / other scene geoms (bit 16) after first success
                    tf = A["tflag"][i][5 * fa:]
                    backboard.append(float(np.mean((tf & 16) > 0)))
                if not (fa and fb):
                    continue
                joint += 1
                first_shift.append(fb - fa)
                ra = sum(A["rew"][i][1:fa + 1].tolist())
                rb = sum(B["rew"][i][1:fb + 1].tolist())
                trunc_b_wins += int(rb >= ra)
                lab = L[("center", fit, seed, i)]
                if fa == fb:
                    cross_step = int(lab["cross_tick"]) // 5 + 1
                    ties.append((fit, seed, i, cross_step - fa))
                    tie_clean += int(lab["clean_4mm"])
                    tie_pads += int(min(A["oforce"][i][fa]) > 0 and min(B["oforce"][i][fb]) > 0)
                    tie_A10 += int(A["rew"][i][cross_step] == 10)
    d = np.array([t[3] for t in ties])
    res["ties"] = dict(n=len(ties), layouts=len({t[1:3] for t in ties}), clean=tie_clean, both_pads_both_arms_at_first=tie_pads,
                       A_ten_on_B_cross_step=tie_A10, delay=[int(d.min()), float(np.median(d)), int(d.max())])
    res["return_to_first_success"] = dict(joint=joint, B_ge_A=trunc_b_wins, A_gt_B=joint - trunc_b_wins)
    res["B_first_minus_A_first_steps"] = dict(min=int(min(first_shift)), median=float(np.median(first_shift)),
                                              max=int(max(first_shift)), same=int(sum(x == 0 for x in first_shift)))
    res["A_hold_fraction_of_ticks_touching_scene_geom_after_first"] = dict(
        median=float(np.median(backboard)), min=float(np.min(backboard)), max=float(np.max(backboard)))
    # observation-rate rule vs my tick-level detector, on every replay I have
    agree = Counter()
    for kind in ("clock", "noclock"):
        Lk = labels(kind)
        for src in ("script", "center", "minari"):
            for fit in range(5):
                for seed in (9017, 9018):
                    p = CACHE / f"{kind}-{src}-{fit}-{seed}.npz"
                    if not p.exists():
                        continue
                    D = dict(np.load(p))
                    for i in range(50):
                        if (src, fit, seed, i) not in Lk:
                            continue
                        s = basket_step(D["obs"][i], D["start"][i][36:38])
                        agree[(kind, src, s is not None, int(Lk[(src, fit, seed, i)]["basket"]))] += 1
    res["exit10_vs_my_detector"] = {str(k): v for k, v in sorted(agree.items())}
    res["stats_clock"] = stats("clock")
    if (OUT / "labels_noclock.csv").exists():
        res["stats_noclock"] = stats("noclock")
    (OUT / "extra.json").write_text(json.dumps(res, indent=1, default=lambda o: {str(k): v for k, v in o.items()}))
    print(json.dumps(res, indent=1, default=lambda o: {str(k): v for k, v in o.items()}))


if __name__ == "__main__":
    main()
