"""Claim 3: recompute the headline learning numbers from the authors' raw rows and cached traces.

Inputs (read-only): learning/evaluation.csv, learning/no-clock/evaluation.csv,
learning/{script,center}-data.npz, learn-review/cache/{script,center}-{fit}-{seed}.npz
(the per-step stock replay traces: x,y,z, reward, success, grip action, opening, L force, R force, contact code),
robot-study/pairs.csv, heights.csv, tie.csv.
"""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "out"
PLANE = 0.249


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def downward(z, plane=PLANE):
    return np.flatnonzero((z[:-1] > plane) & (z[1:] <= plane))


def main():
    res = {}
    ev = rows(ROOT / "learning/evaluation.csv")
    nc = rows(ROOT / "learning/no-clock/evaluation.csv")
    for name, table in (("clock", ev), ("noclock", nc)):
        agg = {}
        for src in sorted({r["source"] for r in table}):
            g = [r for r in table if r["source"] == src]
            agg[src] = {k: sum(int(r[k]) for r in g) for k in ("success", "through", "clean", "end", "first_held", "last_held")}
            agg[src]["n"] = len(g)
            agg[src]["mean_return"] = float(np.mean([float(r["total"]) for r in g]))
            agg[src]["by_fit_through"] = [sum(int(r["through"]) for r in g if r["fit"] == str(f)) for f in range(5)]
            agg[src]["by_fit_clean"] = [sum(int(r["clean"]) for r in g if r["fit"] == str(f)) for f in range(5)]
            agg[src]["by_fit_success"] = [sum(int(r["success"]) for r in g if r["fit"] == str(f)) for f in range(5)]
        res[name] = agg

    # Demonstration data: how many training targets differ, and how many of B's targets are the constant open action
    with np.load(ROOT / "learning/script-data.npz") as f:
        xs, us = f["x"], f["a"]
    with np.load(ROOT / "learning/center-data.npz") as f:
        xc, uc = f["x"], f["a"]
    diff = (us != uc).any(axis=2)
    first_hits = []
    for i in range(50):
        p = xs[i, :, 4:7] - xs[i, :, 36:39]
        p[:, 2] = 2 * (xs[i, :, 6] - 0.3)
        # index of the first pre-action observation that already satisfies success = first success step
        first_hits.append(int(np.flatnonzero(np.linalg.norm(p, axis=1) <= 0.08)[0]))
    first_hits = np.array(first_hits)
    const = (uc == np.array([0, 0, 0, -1.0])).all(axis=2)
    res["demos"] = dict(
        changed_targets=int(diff.sum()), total=int(diff.size), changed_fraction=float(diff.mean()),
        shared_prefix_actions=int(first_hits.sum()),
        first_success_step_min_median_max=[int(first_hits.min()), float(np.median(first_hits)), int(first_hits.max())],
        prefix_identical=bool(all((us[i, :n] == uc[i, :n]).all() and (xs[i, :n + 1] == xc[i, :n + 1]).all()
                                  for i, n in enumerate(first_hits))),
        all_suffix_actions_differ=bool(all(diff[i, n:].all() for i, n in enumerate(first_hits))),
        center_constant_open_actions=int(const.sum()), center_constant_open_fraction=float(const.mean()),
        script_grip_closed_fraction_after_success=float(np.mean(np.concatenate([us[i, n:, 3] for i, n in enumerate(first_hits)]) > 0)),
    )

    # Cached per-step traces of the stock replay
    def load(src, fit, seed):
        with np.load(ROOT / f"learn-review/cache/{src}-{fit}-{seed}.npz") as f:
            return f["starts"], f["traces"]

    joint = []
    ties = []
    pad_violations = []  # credited script runs where a pad force is not >0 at some step in [first, 500]
    pad_violations_center = []
    a_more_reward_on_cross = 0
    a_ten_on_cross = 0
    a_more_total = 0
    b_through_joint = 0
    counts = Counter()
    b_cross_delay = []
    per_pair = []
    for fit in range(5):
        for seed in (9017, 9018):
            sa, A = load("script", fit, seed)
            sb, B = load("center", fit, seed)
            assert np.array_equal(sa, sb)
            for i in range(50):
                fa = int(A[i, :, 4].argmax()) if A[i, :, 4].any() else 0
                fb = int(B[i, :, 4].argmax()) if B[i, :, 4].any() else 0
                counts[(bool(fa), bool(fb))] += 1
                goal = sa[i, 36:38]
                # pad force at every sampled step from first success to the end
                if fa:
                    held = (A[i, fa:, 7:9].min(axis=1) > 0)
                    if not held.all():
                        bad = np.flatnonzero(~held) + fa
                        pad_violations.append(dict(fit=fit, seed=seed, task=i, first=fa, n_bad=int(len(bad)),
                                                   first_bad=int(bad[0]), last_bad=int(bad[-1])))
                if fb:
                    heldb = (B[i, fb:, 7:9].min(axis=1) > 0)
                    pad_violations_center.append(int((~heldb).sum()))
                if not (fa and fb):
                    continue
                z = B[i, :, 2]
                idx = downward(z)
                rad = []
                for j in idx:
                    f = (z[j] - PLANE) / (z[j] - z[j + 1])
                    xy = B[i, j, :2] + f * (B[i, j + 1, :2] - B[i, j, :2])
                    rad.append(np.linalg.norm(xy - goal))
                ok = [j for j, r in zip(idx, rad) if r < 0.034]
                cross = int(ok[0]) + 1 if ok else 0  # step whose returned observation is first below the plane
                za = A[i, :, 2]
                a_down = len(downward(za))
                ra = A[i, cross, 3] if cross else np.nan
                rb = B[i, cross, 3] if cross else np.nan
                joint.append((fit, seed, i))
                if cross:
                    b_through_joint += 1
                    a_more_reward_on_cross += int(ra > rb)
                    a_ten_on_cross += int(ra == 10)
                tot_a, tot_b = A[i, 1:, 3].sum(), B[i, 1:, 3].sum()
                a_more_total += int(tot_a > tot_b)
                per_pair.append(dict(fit=fit, seed=seed, task=i, fa=fa, fb=fb, cross=cross, ra=float(ra), rb=float(rb),
                                     a_down=a_down, tot_a=float(tot_a), tot_b=float(tot_b)))
                if fa == fb:
                    ties.append((fit, seed, i, cross - fa))
    res["pairs"] = dict(counts={f"A{int(k[0])}B{int(k[1])}": v for k, v in counts.items()}, joint=len(joint),
                        b_cross_in_joint=b_through_joint, a_more_reward_on_b_cross=a_more_reward_on_cross,
                        a_ten_on_b_cross=a_ten_on_cross, a_more_total=a_more_total,
                        a_any_downward_crossing_in_joint=sum(p["a_down"] > 0 for p in per_pair),
                        a_reward_on_b_cross_not10=[(p["fit"], p["seed"], p["task"], p["ra"], p["rb"]) for p in per_pair
                                                   if p["cross"] and p["ra"] != 10],
                        min_total_margin=min(p["tot_a"] - p["tot_b"] for p in per_pair))
    delays = np.array([t[3] for t in ties])
    res["ties"] = dict(n=len(ties), layouts=len({(t[1], t[2]) for t in ties}),
                       delay_min_median_max=[int(delays.min()), float(np.median(delays)), int(delays.max())],
                       first_tie=ties[0][:3] if ties else None,
                       ties_by_fit=Counter(t[0] for t in ties))
    res["pad_claim"] = dict(credited_script_runs=sum(1 for p in per_pair) + counts[(True, False)],
                            script_runs_with_gap=len(pad_violations), examples=pad_violations[:10],
                            total_bad_steps=sum(v["n_bad"] for v in pad_violations))

    # Opening example
    sa, A = load("script", 0, 9017)
    sb, B = load("center", 0, 9017)
    i = 12
    fa, fb = int(A[i, :, 4].argmax()), int(B[i, :, 4].argmax())
    ex = dict(first_A=fa, first_B=fb,
              B_height_above_249_mm={t: round(1000 * (B[i, t, 2] - PLANE), 3) for t in (167, 168, 169, 170)},
              reward_A={t: float(A[i, t, 3]) for t in (168, 169)}, reward_B={t: float(B[i, t, 3]) for t in (168, 169)},
              pads_A_169=A[i, 169, 7:9].tolist(), pads_B_93=B[i, 93, 7:9].tolist(), pads_A_93=A[i, 93, 7:9].tolist(),
              return_A=float(A[i, 1:, 3].sum()), return_B=float(B[i, 1:, 3].sum()))
    res["opening_example"] = ex

    # Cross-check pairs.csv / heights.csv / tie.csv against the cache
    pr = rows(ROOT / "robot-study/pairs.csv")
    res["pairs_csv"] = dict(n=len(pr), same_positive_step=sum(int(r["same_positive_step"]) for r in pr),
                            joint=sum(int(r["script_first"]) > 0 and int(r["center_first"]) > 0 for r in pr))
    mism = 0
    for p in per_pair:
        r = next(r for r in pr if (int(r["fit"]), int(r["seed"]), int(r["task"])) == (p["fit"], p["seed"], p["task"]))
        if int(r["center_cross10"]) != p["cross"] or float(r["script_reward_at_center_cross"]) != p["ra"]:
            mism += 1
    res["pairs_csv"]["mismatch_vs_my_cross"] = mism
    tie = rows(ROOT / "robot-study/tie.csv")
    tA = np.array([[float(r["rel_z"]), float(r["reward"])] for r in tie if r["mode"] == "script"])
    tB = np.array([[float(r["rel_z"]), float(r["reward"])] for r in tie if r["mode"] == "center"])
    goal_z = sa[i, 38]
    res["tie_csv"] = dict(
        script_rewards_match_cache=bool(np.array_equal(tA[:, 1], A[i, 1:, 3])),
        center_rewards_match_cache=bool(np.array_equal(tB[:, 1], B[i, 1:, 3])),
        script_z_maxdiff_m=float(np.abs(tA[:, 0] - (A[i, 1:, 2] - (goal_z - 0.001))).max()),
        center_z_maxdiff_m=float(np.abs(tB[:, 0] - (B[i, 1:, 2] - (goal_z - 0.001))).max()),
        script_return=float(tA[:, 1].sum()), center_return=float(tB[:, 1].sum()))
    OUT.mkdir(exist_ok=True)
    (OUT / "recount.json").write_text(json.dumps(res, indent=1, default=str))
    with open(OUT / "pairs_mine.csv", "w", newline="") as f:
        w = csv.DictWriter(f, per_pair[0].keys())
        w.writeheader()
        w.writerows(per_pair)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
