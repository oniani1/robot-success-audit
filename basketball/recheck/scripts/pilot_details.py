"""Claim 2 details: recompute the basketball-check README table from my stock pilot replays."""
import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "out"
CACHE = OUT / "cache"


def main():
    L = {(r["source"], int(r["seed"]), int(r["task"])): r for r in csv.DictReader(open(OUT / "labels_pilot.csv"))}
    res = {}
    for mode in ("script", "retreat", "release", "center"):
        tens = full = 0
        longest = []
        first_heights, first_offsets, first_full = [], [], 0
        cross_steps, cross_rewards, cross_flags, down_r = [], [], [], []
        for seed in (42, 2026):
            D = dict(np.load(CACHE / f"pilot-{mode}-0-{seed}.npz"))
            for i in range(50):
                rew, succ = D["rew"][i][1:], D["succ"][i][1:]
                held = D["tforce"][i].min(1) > 0
                ten = rew == 10
                f = ten & held[:-1].reshape(-1, 5).all(1) & held[5::5]
                tens += int(ten.sum())
                full += int(f.sum())
                edges = np.flatnonzero(np.diff(np.r_[False, f, False]))
                longest.append(int(max(edges[1::2] - edges[::2], default=0)))
                hoop = np.r_[D["start"][i][36:38], 0.249]
                if succ.any():
                    fs = int(succ.argmax()) + 1
                    p = D["obs"][i][fs] - hoop
                    first_heights.append(p[2] * 1000)
                    first_offsets.append(np.hypot(*p[:2]) * 1000)
                    first_full += int(f[fs - 1])
                lab = L[(mode, seed, i)]
                if lab["basket"] == "1":
                    cs = int(lab["cross_tick"]) // 5 + 1
                    cross_steps.append(cs - int(lab["first"]))
                    cross_rewards.append(float(D["rew"][i][cs]))
                    cross_flags.append(int(D["succ"][i][cs]))
                z = D["ticks"][i][:, 2] - 0.249
                for c in np.flatnonzero((z[:-1] > 0) & (z[1:] <= 0)):
                    fr = z[c] / (z[c] - z[c + 1])
                    xy = D["ticks"][i][c, :2] + fr * (D["ticks"][i][c + 1, :2] - D["ticks"][i][c, :2]) - hoop[:2]
                    down_r.append(np.hypot(*xy) * 1000)
        res[mode] = dict(reward10_steps=tens, fully_held_10s=full, median_longest_full_run=float(np.median(longest)),
                         first_full=first_full,
                         first_height_mm=[min(first_heights), max(first_heights)],
                         first_offset_mm=[min(first_offsets), max(first_offsets)],
                         downward_crossings=len(down_r),
                         downward_crossing_radius_mm=[min(down_r), max(down_r)] if down_r else None,
                         cross_minus_first=[min(cross_steps), max(cross_steps)] if cross_steps else None,
                         cross_reward=[min(cross_rewards), max(cross_rewards)] if cross_rewards else None,
                         cross_success=sum(cross_flags) if cross_flags else None)
    (OUT / "pilot_details.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
