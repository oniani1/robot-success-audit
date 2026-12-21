"""Claim 7: ml-jku basketball-v2 2M archive. Observation layout, episode segmentation, top-1000 crossings."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "out"
PINNED = "2cdabaee538b47b0ee661d08d92cda0b47e660b2f55bcd5f7b293e078de3f7b6"


def main():
    res = {}
    path = ROOT / "traces/2M.npz"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    res["sha256_matches_pin"] = h.hexdigest() == PINNED
    with np.load(path, allow_pickle=False) as data:
        res["keys"] = {k: [list(data[k].shape), str(data[k].dtype)] for k in data.files}
        dones = data["dones"].astype(bool).ravel()
        rewards = data["rewards"].astype(np.float64).ravel()
        obs_full = data["observations"]
        obs = obs_full[:, :].astype(np.float64)
        del obs_full
        nxt = data["next_observations"].astype(np.float64)
        extra = {k: data[k] for k in data.files if k not in ("observations", "next_observations", "rewards", "dones")}
    n = len(rewards)
    res["n_transitions"] = n
    res["done_positions_every_200"] = bool(np.array_equal(np.flatnonzero(dones), np.arange(199, n, 200)))
    E = n // 200
    O = obs.reshape(E, 200, 39)
    N = nxt.reshape(E, 200, 39)
    R = rewards.reshape(E, 200)
    res["within_episode_continuity"] = bool(np.array_equal(O[:, 1:], N[:, :-1]))
    # Across episode boundaries the next episode's first obs should NOT equal the previous next_obs (reset)
    res["boundary_resets"] = int(np.sum(np.any(O[1:, 0] != N[:-1, -1], axis=1)))
    # Layout checks for slot 4:7 = ball
    first = O[:, 0]
    res["first_obs_ball_z_min_max"] = [float(first[:, 6].min()), float(first[:, 6].max())]
    res["first_obs_ball_x_range"] = [float(first[:, 4].min()), float(first[:, 4].max())]
    res["first_obs_ball_y_range"] = [float(first[:, 5].min()), float(first[:, 5].max())]
    q = O[:, :, 7:11]
    res["slot7_11_unit_quaternion_maxdev"] = float(np.abs(np.linalg.norm(q, axis=2) - 1).max())
    res["slots11_18_all_zero"] = bool(np.all(O[:, :, 11:18] == 0))
    res["frame_stack_prev_ball_matches"] = bool(np.array_equal(O[:, 1:, 22:25], O[:, :-1, 4:7]))
    res["frame_stack_prev_hand_matches"] = bool(np.array_equal(O[:, 1:, 18:21], O[:, :-1, 0:3]))
    goal = O[:, :, 36:39]
    res["goal_constant_within_episode"] = bool(np.all(goal == goal[:, :1]))
    res["goal_z_values"] = sorted(set(np.round(goal[:, 0, 2], 6).tolist()))
    res["goal_xy_range"] = [float(goal[:, 0, 0].min()), float(goal[:, 0, 0].max()), float(goal[:, 0, 1].min()), float(goal[:, 0, 1].max())]
    # Hand-ball distance at first obs (hand is not at the ball at reset)
    # Reward recomputation from slot 4:7 of the next observation
    S = np.concatenate([O[:, :1], N], axis=1)  # (E, 201, 39): reset + 200 post-action states
    ball = S[:, :, 4:7]
    g = S[:, 0, 36:39][:, None]
    target = g + [0, 0, 0.05]
    dist = np.linalg.norm((ball[:, 1:] - target) * [1, 1, 2], axis=2)
    res["reward10_matches_distance_lt_0.08"] = bool(np.array_equal(dist < 0.08, R == 10))
    res["reward10_count"] = int((R == 10).sum())
    # Alternative slots as a falsification test: if slot 0:3 (hand) were used, would reward 10 still match?
    dist_hand = np.linalg.norm((S[:, 1:, 0:3] - target) * [1, 1, 2], axis=2)
    res["reward10_matches_if_hand_used"] = bool(np.array_equal(dist_hand < 0.08, R == 10))
    res["hand_vs_ball_slot_agreement_fraction"] = float(np.mean((dist_hand < 0.08) == (R == 10)))

    total = R.sum(1)
    order = np.argsort(total)
    top = order[-1000:]
    res["top1000_return_cutoff"] = float(total[top].min())
    res["return_at_rank_1001"] = float(total[order[-1001]])
    z = ball[:, :, 2] - g[:, :, 2]  # relative to 0.250
    out = {}
    for name, plane in (("site_0.250", 0.0), ("capsule_0.249", -0.001), ("capsule_top_0.259", 0.009),
                        ("zone_bottom_0.260", 0.010)):
        down = (z[:, :-1] > plane) & (z[:, 1:] <= plane)
        any_down = down.any(1)
        out[name] = dict(all=int(any_down.sum()), top1000=int(any_down[top].sum()),
                         ever10=int(any_down[(R == 10).any(1)].sum()))
    res["downward_crossings_episodes"] = out
    # How close does a top-1000 ball get to the plane after first being above it?
    above = z > 0
    mins = []
    for e in top:
        idx = np.flatnonzero(above[e])
        if idx.size:
            mins.append(z[e, idx[0]:].min())
    mins = np.array(mins)
    res["top1000_min_height_above_0.250_after_first_above_mm"] = dict(
        n=int(len(mins)), min=float(mins.min() * 1000), p1=float(np.percentile(mins, 1) * 1000),
        median=float(np.median(mins) * 1000), n_below_0=int((mins <= 0).sum()))
    # Episodes in the top 1000 that end with ball below 0.25 (would imply a crossing if they were above before)
    res["top1000_final_below_plane"] = int((z[top, -1] <= 0).sum())
    res["top1000_steps_at_10_median"] = float(np.median((R[top] == 10).sum(1)))
    # Maximum per-step downward speed of the ball anywhere in the archive near the rim height
    dz = np.diff(ball[:, :, 2], axis=1)
    near = (np.abs(z[:, :-1]) < 0.05)
    res["max_downward_step_near_rim_mm"] = float(-dz[near].min() * 1000)
    # Compare with traces/sac.csv
    sac = list(csv.DictReader(open(ROOT / "traces/sac.csv")))
    ret = np.array([float(r["return"]) for r in sac])
    res["sac_csv_returns_match"] = bool(np.allclose(ret, total, rtol=0, atol=1e-6))
    nearest = np.array([float(r["nearest_down_xy_m"]) for r in sac])
    res["sac_csv_top1000_finite_nearest"] = int(np.isfinite(nearest[top]).sum())
    # Selection effect: how do crossing episodes rank by return?
    any_down = ((z[:, :-1] > 0) & (z[:, 1:] <= 0)).any(1)
    ranks = np.empty(E, int)
    ranks[order] = np.arange(E)[::-1]  # 0 = best
    res["best_rank_of_any_crossing_episode"] = int(ranks[any_down].min())
    res["crossing_episode_return_max"] = float(total[any_down].max())
    near80 = []
    for e in np.flatnonzero(any_down):
        idx = np.flatnonzero((z[e, :-1] > 0) & (z[e, 1:] <= 0))
        f = z[e, idx] / (z[e, idx] - z[e, idx + 1])
        xy = ball[e, idx, :2] + f[:, None] * (ball[e, idx + 1, :2] - ball[e, idx, :2]) - g[e, 0, :2]
        near80.append((e, np.linalg.norm(xy, axis=1).min()))
    hoop = [(e, r) for e, r in near80 if r <= 0.08]
    res["crossings_within_80mm"] = len(hoop)
    res["best_rank_crossing_within_80mm"] = int(min(ranks[e] for e, _ in hoop)) if hoop else None
    res["return_of_best_crossing_within_80mm"] = float(max(total[e] for e, _ in hoop)) if hoop else None
    OUT.mkdir(exist_ok=True)
    (OUT / "traces_check.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
