"""Claim 5b: does the authors' instrumentation (per-substep mj_step + sampling + mj_rnePostConstraint)
change the dynamics relative to stock env.step()?

Runs fits 0 and 3, script and center, seed 9017, all 50 layouts, with the authors' instrument()
(an unmodified copy of basketball-check/audit.py) and compares qpos, ball observations and rewards
at every control step, bit for bit, against my stock replays in out/cache. Also runs the authors'
passage() on their own instrumented ticks and on my shadow-reconstructed ticks.
"""
import os

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_k] = "1"
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import metaworld
import numpy as np

import authors_audit
from sim import CACHE, NAME, OUT, ROOT, load_net, make_learned


def job(key):
    src, fit, seed = key
    stock = dict(np.load(CACHE / f"clock-{src}-{fit}-{seed}.npz"))
    bench = metaworld.MT1(NAME, seed=seed)
    env = bench.train_classes[NAME]()
    act = make_learned(load_net(ROOT / "learning", src, fit))
    res = dict(qpos_mismatch=0, obs_mismatch=0, reward_mismatch=0, tick_pos_mismatch=0, labels_mismatch=0)
    for i, task in enumerate(bench.train_tasks):
        env.set_task(task)
        o, _ = env.reset(seed=seed + i)
        rim = env.data.body("hooplink").xpos.copy()
        ticks = []
        log = authors_audit.instrument(env, ticks)
        q, ob, rw, fl = [env.data.qpos.copy()], [o[4:7].copy()], [0.0], []
        for t in range(500):
            o, r, *_ , info = env.step(act(o, t))
            q.append(env.data.qpos.copy())
            ob.append(o[4:7].copy())
            rw.append(r)
            fl.append(bool(info["success"]))
        log()
        del env._step_mujoco_simulation
        data = np.array(ticks)
        res["qpos_mismatch"] += int(not np.array_equal(np.array(q), stock["qpos"][i]))
        res["obs_mismatch"] += int(not np.array_equal(np.array(ob), stock["obs"][i]))
        res["reward_mismatch"] += int(not np.array_equal(np.array(rw)[1:], stock["rew"][i][1:]))
        res["tick_pos_mismatch"] += int(not np.array_equal(data[:, :3], stock["ticks"][i]))
        rel = data[:, :3] - rim + [0., 0., .001]
        theirs = authors_audit.passage(rel, data, list(np.array(rw)[1:]), fl)
        # authors' passage() on my reconstructed ticks, with my contact flags mapped to their columns
        mine = np.zeros_like(data)
        mine[:, :3] = stock["ticks"][i]
        tf = stock["tflag"][i]
        mine[:, 5] = tf > 0
        mine[:, 6] = (tf & 0xFE) > 0
        mine[:, 7] = stock["tdepth"][i]
        relm = mine[:, :3] - rim + [0., 0., .001]
        other = authors_audit.passage(relm, mine, list(np.array(rw)[1:]), fl)
        res["labels_mismatch"] += int((theirs["through"], theirs["clean"]) != (other["through"], other["clean"]))
    env.close()
    print(key, res, flush=True)
    return key, res


if __name__ == "__main__":
    keys = [(s, f, 9017) for s in ("script", "center") for f in (0, 3)]
    with ProcessPoolExecutor(4) as pool:
        out = dict((str(k), v) for k, v in pool.map(job, keys))
    (OUT / "instrument_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
