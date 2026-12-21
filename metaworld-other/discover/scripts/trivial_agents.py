"""Trivial-agent baselines on all 50 Meta-World v3 tasks x 100 MT1 layouts.

Layouts: metaworld.MT1(task, seed=s).train_tasks for s in (7, 8) -> 100 layouts per task.
Policies (500 steps, no early termination):
  zero    a = (0, 0, 0, 0)
  close   a = (0, 0, 0, +1)   gripper only, hand never commanded to move
  open    a = (0, 0, 0, -1)   gripper only
  random  a ~ U[-1, 1]^4 (seeded per task/layout)
Per episode we record success at reset (predicate evaluated on the reset state),
at step 1, any-step, final-step, first success step, return, and whether the
goal in the observation equals the scored target (_target_pos).

Usage: python trivial_agents.py OUT.csv [n_workers]
"""
import csv
import sys
import zlib
from multiprocessing import Pool

import numpy as np

SEEDS = (7, 8)
import os
POLICIES = tuple(os.environ.get("TA_POLICIES", "zero,close,open,random").split(","))
H = 500
HSTATIC = int(os.environ.get("TA_HSTATIC", "500"))  # horizon for the static-hand policies


def run_task(task):
    import metaworld  # noqa: E402  (import inside worker)
    rows = []
    layouts = []
    for s in SEEDS:
        mt = metaworld.MT1(task, seed=s)
        layouts += [(s, i, t) for i, t in enumerate(mt.train_tasks)]
        cls = mt.train_classes[task]
    env = cls()
    for (s, i, t) in layouts:
        for pol in POLICIES:
            env.set_task(t)
            obs, _ = env.reset()
            tgt = np.array(env._target_pos, dtype=float).copy()
            goal_obs0 = obs[-3:].copy()
            r0, info0 = env.evaluate_state(obs, np.zeros(4, dtype=np.float32))
            rng = np.random.default_rng(zlib.crc32(f"{task}|{s}|{i}".encode()))
            hz = H if pol == "random" else HSTATIC
            succ = np.zeros(hz, dtype=bool)
            rew = np.zeros(hz)
            goal_obs1 = None
            for k in range(hz):
                if pol == "zero":
                    a = np.zeros(4, dtype=np.float32)
                elif pol == "close":
                    a = np.array([0, 0, 0, 1], dtype=np.float32)
                elif pol == "open":
                    a = np.array([0, 0, 0, -1], dtype=np.float32)
                else:
                    a = rng.uniform(-1, 1, 4).astype(np.float32)
                obs, r, term, trunc, info = env.step(a)
                if k == 0:
                    goal_obs1 = obs[-3:].copy()
                succ[k] = bool(info["success"])
                rew[k] = float(r)
            first = int(np.argmax(succ)) + 1 if succ.any() else -1
            rows.append(dict(
                task=task, seed=s, idx=i, policy=pol, horizon=hz,
                succ_reset=int(bool(info0["success"])), rew_reset=float(r0),
                succ_step1=int(succ[0]), succ_any=int(succ.any()), succ_final=int(succ[-1]),
                first_success=first, n_success_steps=int(succ.sum()),
                ret=float(rew.sum()), max_rew=float(rew.max()),
                tgt_x=tgt[0], tgt_y=tgt[1], tgt_z=tgt[2],
                goalobs0_err=float(np.abs(goal_obs0 - tgt).max()),
                goalobs1_err=float(np.abs(goal_obs1 - tgt).max()),
                g1x=goal_obs1[0], g1y=goal_obs1[1], g1z=goal_obs1[2],
            ))
    env.close()
    return rows


def main():
    out = sys.argv[1]
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    import metaworld
    tasks = sorted(metaworld.MT1.ENV_NAMES)
    if len(sys.argv) > 3:
        tasks = sys.argv[3].split(",")
    with open(out, "w", newline="") as f:
        w = None
        with Pool(nw) as p:
            for rows in p.imap_unordered(run_task, tasks):
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                w.writerows(rows)
                f.flush()
                print(rows[0]["task"], "done", flush=True)


if __name__ == "__main__":
    main()
