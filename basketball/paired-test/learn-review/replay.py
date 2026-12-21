"""Raw MT1 replay. No study code or simulation hooks."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
import numpy as np
import metaworld
import mujoco as mj

NAME = "basketball-v3"
ROOT = Path("../learning")
CACHE = Path("cache")
KEYS = list(product(("script", "center", "minari"), range(5), (9017, 9018)))


def weights(label, fit):
    with np.load(ROOT / f"{label}-{fit}.npz") as f:
        arrays = [f[f"arr_{i}"] for i in range(6)]
    assert all(x.dtype == np.float32 and np.isfinite(x).all() for x in arrays)
    assert [x.shape for x in arrays] == [(128,9),(128,),(128,128),(128,),(4,128),(4,)]
    return arrays


def predict(net, o, t):
    a, b, c, d, e, f = net
    x = np.empty(9, np.float32)
    x[:3] = 10 * (o[:3] - o[4:7])
    x[3:6] = 5 * (o[4:7] - o[36:])
    x[6:] = o[3], 5 * o[2], t * 0.01
    h = np.maximum(np.dot(a, x) + b, 0)
    h = np.maximum(np.dot(c, h) + d, 0)
    return np.clip(np.dot(e, h) + f, -1, 1)


def run(key):
    label, fit, seed = key
    net = weights(label, fit)
    bench = metaworld.MT1(NAME, seed=seed)
    env = bench.train_classes[NAME]()
    m, data = env.model, env.data
    ball, left, right = [m.geom(s).id for s in ("objGeom","leftpad_geom","rightpad_geom")]
    rim = set(np.flatnonzero((m.geom_bodyid == m.body("hooplink").id) &
                             (m.geom_type == mj.mjtGeom.mjGEOM_CAPSULE)))
    assert len(rim) == 8 and m.geom_size[ball,0] == .03
    assert env.frame_skip == 5 and m.opt.timestep == .0025 and env.reward_function_version == "v2"
    assert len(bench.train_tasks) == 50
    force = np.empty(6)
    traces = np.zeros((50,501,10))
    starts = []
    for i, task in enumerate(bench.train_tasks):
        env.set_task(task)
        o, _ = env.reset(seed=seed+i)
        starts.append(o.copy())
        assert np.array_equal(o[-3:], data.body("hooplink").xpos) and o[-1] == .25
        out = traces[i]
        out[0,:3] = o[4:7]
        for t in range(500):
            u = predict(net, o, t)
            assert env.action_space.contains(u)
            o, r, term, trunc, info = env.step(u)
            assert not term and trunc == (t == 499) and not env._did_see_sim_exception
            row = out[t+1]
            row[:3] = o[4:7]
            row[3:7] = r, info["success"], u[3], o[3]
            for j, contact in enumerate(data.contact):
                g, k = contact.geom1, contact.geom2
                if ball != g and ball != k:
                    continue
                other = g + k - ball
                row[9] = max(row[9], 1 if other in rim else 2)
                if other in (left, right) and contact.efc_address >= 0:
                    mj.mj_contactForce(m, data, j, force)
                    row[7 if other == left else 8] += force[0]
        assert np.array_equal(o[-3:], starts[-1][-3:])
    env.close()
    np.savez(CACHE / f"{label}-{fit}-{seed}.npz", starts=starts, traces=traces)
    print(*key, int(traces[:,:,4].any(axis=1).sum()), flush=True)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run, KEYS))
