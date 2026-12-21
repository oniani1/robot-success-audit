"""Roll out a released robomimic model-zoo BC-RNN checkpoint in the pinned
robosuite 1.4.1 env for the full horizon, without terminate_on_success, and
log the checker and the physical state at every step.

Checkpoints contain only OrderedDict/FloatStorage/_rebuild_tensor_v2 pickle
globals, so they are loaded with torch.load(weights_only=True).

Usage: python -B policy_rollouts.py <task> <ckpt.pth> <n_episodes> [horizon] [seed0]
Writes results/policy_<task>_episodes.csv and results/policy_<task>_steps.npz
"""
import csv
import os
import sys
import time

import numpy as np
import torch

import robomimic.utils.file_utils as FileUtils
import robomimic.utils.env_utils as EnvUtils

from common import OUT_ROOT, Probe, dataset_path

HORIZON = {"lift": 400, "can": 400, "square": 400, "transport": 700, "tool_hang": 700}
MAIN = {"lift": "cube", "can": "can", "square": "nut", "tool_hang": "tool", "transport": "payload"}


def main(task, ckpt_path, n_eps, horizon=None, seed0=0):
    horizon = horizon or HORIZON[task]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    # v0.1 checkpoints predate config keys that robomimic 0.3.0 reads (e.g. algo.transformer):
    # start from the 0.3.0 defaults and overlay the checkpoint's own values.
    from robomimic.config import config_factory
    import json
    old_cfg = json.loads(ckpt["config"])
    cfg = config_factory(ckpt["algo_name"])
    with cfg.values_unlocked():
        cfg.update(old_cfg)
    ckpt["config"] = cfg.dump()
    policy, _ = FileUtils.policy_from_checkpoint(ckpt_dict=ckpt, device=torch.device("cpu"), verbose=False)
    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path(task))
    env = EnvUtils.create_env_from_metadata(env_meta=env_meta, render=False, render_offscreen=False,
                                            use_image_obs=False)
    raw = env.env
    rows = []
    steps = {k: [] for k in ["ep", "t", "succ", "robot_touch", "pads_touch", "obj_z", "obj_speed", "grip_open",
                             "eef_dist"]}
    t0 = time.time()
    for ep in range(n_eps):
        np.random.seed(seed0 + ep)
        torch.manual_seed(seed0 + ep)
        obs = env.reset()
        policy.start_episode()
        p = Probe(env, task)
        allrobot = set().union(*p.robot_geoms)
        allpads = set().union(*p.pad_geoms)
        og = p.obj_geoms[MAIN[task]]
        succ = np.zeros(horizon, bool)
        touch = np.zeros(horizon, bool)
        pads = np.zeros(horizon, bool)
        z = np.zeros(horizon)
        spd = np.zeros(horizon)
        grip = np.zeros(horizon)
        dist = np.zeros(horizon)
        for t in range(horizon):
            act = policy(ob=obs)
            obs, r, done, info = env.step(act)
            succ[t] = bool(raw._check_success())
            pairs = [tuple(x) for x in p.contacts()]
            touch[t] = p.touching(pairs, allrobot, og)
            pads[t] = p.touching(pairs, allpads, og)
            pos = p.obj_pos(MAIN[task])
            z[t] = pos[2]
            spd[t] = p.obj_speed(MAIN[task])
            arm = 1 if task == "transport" else 0
            grip[t] = p.gripper_open(arm)
            dist[t] = float(np.linalg.norm(p.eef(arm) - pos))
        idx = np.flatnonzero(succ)
        k = int(idx[0]) if len(idx) else -1
        lost = bool(k >= 0 and (~succ[k:]).any())
        regained_end = bool(succ[-1])
        rows.append(dict(
            ep=ep, seed=seed0 + ep, any_succ=int(k >= 0), final_succ=int(succ[-1]), first_succ_step=k,
            n_succ_steps=int(succ.sum()), lost_after_first=int(lost),
            segments=int(np.sum(np.diff(succ.astype(int)) == 1) + (1 if succ[0] else 0)),
            robot_touch_at_k=int(touch[k]) if k >= 0 else -1, pads_touch_at_k=int(pads[k]) if k >= 0 else -1,
            obj_speed_at_k=round(float(spd[k]), 4) if k >= 0 else np.nan,
            eef_dist_at_k=round(float(dist[k]), 4) if k >= 0 else np.nan,
            robot_touch_end=int(touch[-1]), pads_touch_end=int(pads[-1]),
            steps_succ_after_k=int(succ[k:].sum()) if k >= 0 else 0,
            steps_after_k=int(horizon - k) if k >= 0 else 0,
        ))
        for name, arr in [("succ", succ), ("robot_touch", touch), ("pads_touch", pads), ("obj_z", z),
                          ("obj_speed", spd), ("grip_open", grip), ("eef_dist", dist)]:
            steps[name].append(arr)
        steps["ep"].append(np.full(horizon, ep))
        steps["t"].append(np.arange(horizon))
        print(task, ep, rows[-1]["any_succ"], rows[-1]["final_succ"], rows[-1]["lost_after_first"],
              f"{time.time() - t0:.0f}s", flush=True)
    os.makedirs(OUT_ROOT, exist_ok=True)
    with open(os.path.join(OUT_ROOT, f"policy_{task}_episodes.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(os.path.join(OUT_ROOT, f"policy_{task}_steps.npz"),
                        **{k: np.concatenate(v) for k, v in steps.items()})


if __name__ == "__main__":
    task, ckpt_path, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    horizon = int(sys.argv[4]) if len(sys.argv) > 4 else None
    seed0 = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    main(task, ckpt_path, n, horizon, seed0)
