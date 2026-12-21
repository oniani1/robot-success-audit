"""Claims 3-5: compare my stock replays with the authors' rows and caches, and apply my own detector.

Usage: compare.py clock | noclock | pilot
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from detector import capsule_axes, label

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "out"
CACHE = OUT / "cache"


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def eq(a, b):
    return float(a) == float(b)


def learned(kind):
    cap_rel, axes = capsule_axes()
    ref_path = ROOT / ("learning/evaluation.csv" if kind == "clock" else "learning/no-clock/evaluation.csv")
    ref = {(r["source"], int(r["fit"]), int(r["seed"]), int(r["task"])): r for r in rows(ref_path)}
    labels = []
    mism = Counter()
    mism_examples = []
    lr_mism = Counter()
    tick_pad_gaps = []
    for src in ("script", "center", "minari"):
        for fit in range(5):
            for seed in (9017, 9018):
                path = CACHE / f"{kind}-{src}-{fit}-{seed}.npz"
                if not path.exists():
                    continue
                D = dict(np.load(path))
                if kind == "clock":
                    with np.load(ROOT / f"learn-review/cache/{src}-{fit}-{seed}.npz") as f:
                        LR = f["traces"]
                        LRs = f["starts"]
                    lr_mism["starts"] += int(not np.array_equal(LRs, D["start"]))
                else:
                    with np.load(ROOT / f"holdout-check/cache/{src}-{fit}-{seed}.npz") as f:
                        HO_obs, HO_ticks = f["obs"], f["ticks"]
                for i in range(50):
                    key = (src, fit, seed, i)
                    r = ref[key]
                    rew, succ = D["rew"][i], D["succ"][i]
                    first = int(succ.argmax()) if succ.any() else 0
                    held = (D["tforce"][i].min(axis=1) > 0)
                    mine = dict(first=first, success=int(succ.any()), end=int(succ[-1]), total=float(sum(rew[1:].tolist())),
                                tens=int((rew[1:] == 10).sum()), final_z=float(D["obs"][i, -1, 2]),
                                first_held=int(first > 0 and held[5 * first]), last_held=int(held[-1]),
                                ball_x=float(D["start"][i, 4]), ball_y=float(D["start"][i, 5]),
                                goal_x=float(D["start"][i, 36]), goal_y=float(D["start"][i, 37]))
                    for k, v in mine.items():
                        if not eq(v, r[k]):
                            mism[k] += 1
                            if len(mism_examples) < 10:
                                mism_examples.append((key, k, v, r[k]))
                    if kind == "clock":
                        tr = LR[i]
                        lr_mism["obs_xyz"] += int(not np.array_equal(tr[:, :3], D["obs"][i]))
                        lr_mism["reward"] += int(not np.array_equal(tr[1:, 3], rew[1:]))
                        lr_mism["success"] += int(not np.array_equal(tr[1:, 4].astype(bool), succ[1:]))
                        lr_mism["pad_force_obs"] += int(not np.allclose(tr[1:, 7:9], D["oforce"][i, 1:], rtol=0, atol=1e-9))
                    else:
                        lr_mism["obs_xyz"] += int(not np.array_equal(HO_obs[i, :, :3], D["obs"][i]))
                        lr_mism["reward"] += int(not np.array_equal(HO_obs[i, 1:, 3], rew[1:]))
                        lr_mism["ticks_xyz"] += int(not np.array_equal(HO_ticks[i, :, :3], D["ticks"][i]))
                        ho_mask = HO_ticks[i, :, 3].astype(int)
                        my_mask = ((D["tflag"][i] & 1) > 0).astype(int) | (((D["tflag"][i] & 0xFE) > 0).astype(int) << 1)
                        lr_mism["ticks_contactmask"] += int(not np.array_equal(ho_mask, my_mask))
                    hoop = np.r_[D["start"][i, 36:38], 0.25]
                    lab = label(D["ticks"][i], D["tflag"][i], hoop, cap_rel, axes)
                    # tick-level hold from first success to the end (script arm claim)
                    if first:
                        gap = ~held[5 * first:]
                        tick_gap = int(gap.sum())
                        obs_gap = int((D["oforce"][i, first:].min(axis=1) <= 0).sum())
                    else:
                        tick_gap = obs_gap = -1
                    labels.append(dict(source=src, fit=fit, seed=seed, task=i, success=mine["success"], first=first,
                                       end=mine["end"], total=mine["total"], their_through=int(r["through"]),
                                       their_clean=int(r["clean"]), their_down=int(r["down"]),
                                       tick_hold_gaps=tick_gap, obs_hold_gaps=obs_gap, **lab))
    return labels, dict(mismatch_vs_evaluation_csv=dict(mism), examples=mism_examples,
                        mismatch_vs_reviewer_cache=dict(lr_mism))


def pilot():
    cap_rel, axes = capsule_axes()
    ref = {(r["mode"], int(r["seed"]), int(r["task"])): r for r in rows(ROOT / "basketball-check/episodes.csv")}
    labels = []
    mism = Counter()
    examples = []
    for mode in ("script", "retreat", "release", "center"):
        for seed in (42, 2026):
            D = dict(np.load(CACHE / f"pilot-{mode}-0-{seed}.npz"))
            for i in range(50):
                r = ref[(mode, seed, i)]
                rew, succ = D["rew"][i], D["succ"][i]
                first = int(succ.argmax()) if succ.any() else 0
                mine = dict(first=first, passes=int(succ.sum()), tens=int((rew[1:] == 10).sum()),
                            final_pass=int(succ[-1]), down=None)
                for k in ("first", "passes", "tens", "final_pass"):
                    if not eq(mine[k], r[k]):
                        mism[k] += 1
                        if len(examples) < 10:
                            examples.append(((mode, seed, i), k, mine[k], r[k]))
                if abs(float(sum(rew[1:].tolist())) - float(r["total"])) > 1e-9 * max(1, abs(float(r["total"]))):
                    mism["total"] += 1
                hoop = np.r_[D["start"][i, 36:38], 0.25]
                lab = label(D["ticks"][i], D["tflag"][i], hoop, cap_rel, axes)
                labels.append(dict(source=mode, fit=0, seed=seed, task=i, success=int(succ.any()), first=first,
                                   end=int(succ[-1]), total=float(sum(rew[1:].tolist())), their_through=int(r["through"]),
                                   their_clean=int(r["clean"]), their_down=int(r["down"]), **lab))
    return labels, dict(mismatch_vs_pilot_csv=dict(mism), examples=examples)


def summarize(labels, extra, kind):
    res = dict(extra)
    by = defaultdict(list)
    for l in labels:
        by[l["source"]].append(l)
    for src, g in by.items():
        s = dict(n=len(g))
        for k in ("success", "end", "basket", "clean_geom", "clean_4mm", "overlap", "assisted_before",
                  "their_through", "their_clean"):
            s[k] = int(sum(l[k] for l in g))
        s["down_any_episodes"] = int(sum(l["down_any"] > 0 for l in g))
        s["agree_basket_vs_through"] = {str(k): v for k, v in Counter((l["basket"], l["their_through"]) for l in g).items()}
        s["agree_clean4mm_vs_clean"] = {str(k): v for k, v in Counter((l["clean_4mm"], l["their_clean"]) for l in g).items()}
        s["agree_cleangeom_vs_clean"] = {str(k): v for k, v in Counter((l["clean_geom"], l["their_clean"]) for l in g).items()}
        s["basket_without_success"] = int(sum(l["basket"] and not l["success"] for l in g))
        passed = [l for l in g if l["basket"]]
        if passed:
            s["cross_r_mm_max"] = max(l["cross_r_mm"] for l in passed)
            s["min_clear_mm_min"] = min(l["min_clear_mm"] for l in passed)
            s["delay_cross_minus_first_steps"] = [int(v) for v in np.percentile(
                [l["cross_tick"] // 5 + 1 - l["first"] for l in passed if l["first"]], [0, 50, 100])]
        if "tick_hold_gaps" in g[0]:
            cred = [l for l in g if l["success"]]
            s["credited_runs_with_tick_hold_gap"] = int(sum(l["tick_hold_gaps"] > 0 for l in cred))
            s["credited_runs_with_obs_hold_gap"] = int(sum(l["obs_hold_gaps"] > 0 for l in cred))
            s["tick_hold_gap_ticks_total"] = int(sum(l["tick_hold_gaps"] for l in cred))
        if len({l["fit"] for l in g}) > 1:
            s["by_fit"] = {f: dict(basket=sum(l["basket"] for l in g if l["fit"] == f),
                                   clean_geom=sum(l["clean_geom"] for l in g if l["fit"] == f),
                                   clean_4mm=sum(l["clean_4mm"] for l in g if l["fit"] == f),
                                   overlap=sum(l["overlap"] for l in g if l["fit"] == f)) for f in range(5)}
        res[src] = s
    disagreements = [l for l in labels if l["basket"] != l["their_through"] or l["clean_4mm"] != l["their_clean"]]
    res["disagreement_rows"] = [{k: l[k] for k in ("source", "fit", "seed", "task", "basket", "their_through",
                                                   "clean_4mm", "clean_geom", "their_clean", "cross_r_mm",
                                                   "min_clear_mm", "nearest_cross_mm")} for l in disagreements][:40]
    (OUT / f"compare_{kind}.json").write_text(json.dumps(res, indent=1, default=lambda o: dict(o) if isinstance(o, Counter) else float(o)))
    with open(OUT / f"labels_{kind}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, labels[0].keys())
        w.writeheader()
        w.writerows(labels)
    print(json.dumps(res, indent=1, default=lambda o: {str(k): v for k, v in o.items()} if isinstance(o, Counter) else float(o)))


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "pilot":
        labels, extra = pilot()
    else:
        labels, extra = learned(kind)
    summarize(labels, extra, kind)
