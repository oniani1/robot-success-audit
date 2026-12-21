"""Claim 6: training vs test layouts, reset(seed=...) semantics, distinctness of the 100 test layouts."""
import json
import pickle
from pathlib import Path

import metaworld
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "out"
NAME = "basketball-v3"


def rand_vecs(seed):
    bench = metaworld.MT1(NAME, seed=seed)
    return bench, np.array([pickle.loads(t.data)["rand_vec"] for t in bench.train_tasks])


def main():
    res = {}
    vecs = {}
    benches = {}
    for seed in (42, 9017, 9018, 2026):
        benches[seed], vecs[seed] = rand_vecs(seed)
    # Determinism: building MT1 twice gives the same tasks
    res["mt1_deterministic"] = bool(np.array_equal(rand_vecs(9017)[1], vecs[9017]))
    # rand_vec layout: [ball x, y, z, basket x, y, z]
    for s, v in vecs.items():
        res[f"seed{s}_ranges"] = dict(ball_x=[v[:, 0].min(), v[:, 0].max()], ball_y=[v[:, 1].min(), v[:, 1].max()],
                                      basket_x=[v[:, 3].min(), v[:, 3].max()], basket_y=[v[:, 4].min(), v[:, 4].max()])
    train = vecs[42][:, [0, 1, 3, 4]]
    test = np.vstack([vecs[9017], vecs[9018]])[:, [0, 1, 3, 4]]
    res["test_unique_4d"] = int(len(np.unique(test, axis=0)))
    res["test_unique_ball_xy"] = int(len(np.unique(test[:, :2], axis=0)))
    res["test_unique_hoop_xy"] = int(len(np.unique(test[:, 2:], axis=0)))
    dtt = np.linalg.norm(test[:, None] - test[None], axis=2) + np.eye(100) * 9
    res["min_pairwise_test_distance_mm"] = float(dtt.min() * 1000)
    d = np.linalg.norm(test[:, None] - train[None], axis=2)
    res["exact_train_test_overlap"] = int((d == 0).sum())
    nearest = d.min(1) * 1000
    res["nearest_train_distance_mm_min_median_max"] = [float(nearest.min()), float(np.median(nearest)), float(nearest.max())]
    db = np.linalg.norm(test[:, None, :2] - train[None, :, :2], axis=2).min(1) * 1000
    dh = np.linalg.norm(test[:, None, 2:] - train[None, :, 2:], axis=2).min(1) * 1000
    res["nearest_train_ball_only_mm_min_median"] = [float(db.min()), float(np.median(db))]
    res["nearest_train_hoop_only_mm_min_median"] = [float(dh.min()), float(np.median(dh))]
    # Same-distribution null: nearest neighbour distance from a fresh uniform sample to 50 training points
    rng = np.random.default_rng(0)
    lo = np.array([-0.1, 0.6, -0.1, 0.85])
    hi = np.array([0.1, 0.7, 0.1, 0.9])
    fresh = rng.uniform(lo, hi, size=(100000, 4))
    nn = np.min(np.linalg.norm(fresh[:, None] - train[None], axis=2), axis=1) * 1000
    res["uniform_null_nearest_mm_median_p1"] = [float(np.median(nn)), float(np.percentile(nn, 1))]
    # 9017 vs 9018 overlap
    res["seed9017_vs_9018_min_distance_mm"] = float(
        np.linalg.norm(vecs[9017][:, None, [0, 1, 3, 4]] - vecs[9018][None, :, [0, 1, 3, 4]], axis=2).min() * 1000)

    # reset(seed=...) semantics: same task, different seeds -> identical observation; also full rollout determinism
    bench = benches[9017]
    env = bench.train_classes[NAME]()
    env.set_task(bench.train_tasks[3])
    o1, _ = env.reset(seed=1)
    o2, _ = env.reset(seed=99999)
    o3, _ = env.reset()
    res["reset_seed_ignored"] = bool(np.array_equal(o1, o2) and np.array_equal(o1, o3))
    # Does the layout follow the task's rand_vec?
    v = vecs[9017][3]
    res["reset_matches_rand_vec"] = dict(ball_xy=bool(np.allclose(o1[4:6], v[:2])),
                                         hoop_xy=bool(np.allclose(o1[36:38], v[3:5] + [0, -0.083])))
    # Initial observations across the 100 test layouts
    starts = []
    for s in (9017, 9018):
        b = benches[s]
        e = b.train_classes[NAME]()
        for i, t in enumerate(b.train_tasks):
            e.set_task(t)
            o, _ = e.reset(seed=s + i)
            starts.append(o.copy())
        e.close()
    starts = np.array(starts)
    res["start_obs_unique"] = int(len(np.unique(starts, axis=0)))
    res["start_ball_xy_hoop_xy_unique"] = int(len(np.unique(starts[:, [4, 5, 36, 37]], axis=0)))
    # Compare with the authors' evaluation table
    import csv
    ev = [r for r in csv.DictReader(open(ROOT / "learning/evaluation.csv")) if r["source"] == "script" and r["fit"] == "0"]
    tab = np.array([[float(r[k]) for k in ("ball_x", "ball_y", "goal_x", "goal_y")] for r in ev])
    res["evaluation_csv_layouts_match"] = bool(np.array_equal(tab, starts[:, [4, 5, 36, 37]]))
    # Training demos start states vs seed 42
    with np.load(ROOT / "learning/script-data.npz") as f:
        x0 = f["x"][:, 0]
    res["demo_layouts_are_seed42"] = bool(np.allclose(x0[:, [4, 5]], vecs[42][:, :2]) and
                                          np.allclose(x0[:, [36, 37]], vecs[42][:, [3, 4]] + [0, -0.083]))
    OUT.mkdir(exist_ok=True)
    (OUT / "layouts.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
