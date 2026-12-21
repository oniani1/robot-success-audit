"""Regenerate the two v3 demonstration sets (MT1 seed 42) and compare them with the shipped arrays."""
import json
from pathlib import Path

import metaworld
import numpy as np
from metaworld.policies import ENV_POLICY_MAP

from sim import NAME, OUT, ROOT, scripted_action


def demo(mode):
    bench = metaworld.MT1(NAME, seed=42)
    env = bench.train_classes[NAME]()
    xs, us, hits = [], [], []
    for i, task in enumerate(bench.train_tasks):
        env.set_task(task)
        o, _ = env.reset(seed=42 + i)
        pol = ENV_POLICY_MAP[NAME]()
        first = 0
        for t in range(1, 501):
            a = np.clip(scripted_action(pol, o, mode, t - first if first else 0), -1, 1)
            xs.append(o.copy())
            us.append(a)
            o, _, _, _, info = env.step(a)
            if not first and info["success"]:
                first = t
        hits.append(first)
    env.close()
    return np.array(xs).reshape(50, 500, 39), np.array(us).reshape(50, 500, 4), np.array(hits)


if __name__ == "__main__":
    res = {}
    for mode in ("script", "center"):
        x, u, hits = demo(mode)
        with np.load(ROOT / f"learning/{mode}-data.npz") as f:
            res[mode] = dict(x_identical=bool(np.array_equal(x, f["x"])), a_identical=bool(np.array_equal(u, f["a"])),
                             x_maxdiff=float(np.abs(x - f["x"]).max()), a_maxdiff=float(np.abs(u - f["a"]).max()),
                             first_success=[int(hits.min()), float(np.median(hits)), int(hits.max()), int(hits.sum())])
    (OUT / "demos_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
