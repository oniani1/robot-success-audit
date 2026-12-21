"""Scan every PH demonstration state with the pinned robosuite 1.4.1 checker.

For each task writes results/<task>_states.npz (per-state arrays) and
results/<task>_demos.csv (one row per demo). Saved state t is the state
*before* action t, so the success the live env would report after action t
corresponds to saved state t+1; this matches robomimic's r(s') labels.

Usage: python -B scan_demos.py <task> [<task> ...]
"""
import csv
import os
import sys
import time

import h5py
import numpy as np

from common import OUT_ROOT, Probe, dataset_path, demo_keys, make_env, reset_to


def decompose(p):
    raw = p.raw
    task = p.task
    out = {}
    if task == "can":
        i = [o.name for o in raw.objects].index("Can")
        pos = p.obj_pos("can")
        out["in_region"] = not raw.not_in_bin(pos, i)
        out["eef_dist"] = float(np.linalg.norm(p.eef() - pos))
    elif task == "square":
        pos = p.obj_pos("nut")
        out["in_region"] = bool(raw.on_peg(pos, 0))
        out["eef_dist"] = float(np.linalg.norm(p.eef() - pos))
    elif task == "tool_hang":
        out["in_region"] = bool(raw._check_frame_assembled())
        out["eef_dist"] = float(np.linalg.norm(p.eef() - p.obj_pos("tool")))
    elif task == "transport":
        out["in_region"] = bool(raw.transport.payload_in_target_bin)
        out["trash_ok"] = bool(raw.transport.trash_in_trash_bin)
        out["eef_dist"] = float(np.linalg.norm(p.eef(1) - p.obj_pos("payload")))
    elif task == "lift":
        out["in_region"] = True
        out["eef_dist"] = float(np.linalg.norm(p.eef() - p.obj_pos("cube")))
    return out


def main_obj(task):
    return {"lift": "cube", "can": "can", "square": "nut", "tool_hang": "tool", "transport": "payload"}[task]


def scan(task):
    env, meta = make_env(task)
    f = h5py.File(dataset_path(task), "r")
    keys = demo_keys(f)
    obj = main_obj(task)
    per_state = {k: [] for k in ["demo", "t", "succ", "robot_touch", "pads_touch", "any_robot_touch_trash",
                                 "obj_z", "obj_speed", "grip_open", "eef_dist", "in_region", "trash_ok",
                                 "label_reward"]}
    rows = []
    t0 = time.time()
    for di, dk in enumerate(keys):
        g = f["data"][dk]
        states = g["states"][()]
        rewards = g["rewards"][()]
        dones = g["dones"][()]
        model = g.attrs["model_file"]
        if reset_to(env, states[0], model) or di == 0:
            p = Probe(env, task)
        T = len(states)
        succ = np.zeros(T, bool)
        touch = np.zeros(T, bool)
        pads = np.zeros(T, bool)
        touch_trash = np.zeros(T, bool)
        z = np.zeros(T)
        spd = np.zeros(T)
        grip = np.zeros(T)
        dist = np.zeros(T)
        region = np.zeros(T, bool)
        trash_ok = np.zeros(T, bool)
        for t in range(T):
            reset_to(env, states[t])
            succ[t] = bool(p.raw._check_success())
            pairs = [tuple(x) for x in p.contacts()]
            og = p.obj_geoms[obj]
            all_robot = set().union(*p.robot_geoms)
            all_pads = set().union(*p.pad_geoms)
            touch[t] = p.touching(pairs, all_robot, og)
            pads[t] = p.touching(pairs, all_pads, og)
            if task == "transport":
                touch_trash[t] = p.touching(pairs, all_robot, p.obj_geoms["trash"])
            z[t] = p.obj_pos(obj)[2]
            spd[t] = p.obj_speed(obj)
            grip[t] = p.gripper_open(1 if task == "transport" else 0)
            dec = decompose(p)
            dist[t] = dec["eef_dist"]
            region[t] = dec["in_region"]
            trash_ok[t] = dec.get("trash_ok", False)
        # labels: rewards[t] is r(s_{t+1}); compare with recomputed flags for t < T-1
        lab = rewards > 0.5
        agree = int(np.sum(lab[:-1] == succ[1:]))
        idx = np.flatnonzero(succ)
        k = int(idx[0]) if len(idx) else -1
        rises = int(np.sum(np.diff(succ.astype(int)) == 1) + (1 if succ[0] else 0))
        lost_after_first = bool(k >= 0 and (~succ[k:]).any())
        trailing = 0
        for v in succ[::-1]:
            if not v:
                break
            trailing += 1
        # release: last index of robot-object contact; contact at k?
        touch_idx = np.flatnonzero(touch)
        last_touch = int(touch_idx[-1]) if len(touch_idx) else -1
        no_touch_after_k = np.flatnonzero(~touch[k:]) if k >= 0 else []
        first_free = int(k + no_touch_after_k[0]) if len(no_touch_after_k) else -1
        rows.append(dict(
            demo=dk, T=T, first_succ_state=k, n_succ_states=int(succ.sum()), succ_segments=rises,
            lost_after_first=int(lost_after_first), final_succ=int(succ[-1]), trailing_succ=trailing,
            label_last_reward=float(rewards[-1]), label_n_reward=int(lab.sum()), label_agree=agree, label_cmp=T - 1,
            label_n_done=int(dones.sum()),
            robot_touch_at_k=int(touch[k]) if k >= 0 else -1, pads_touch_at_k=int(pads[k]) if k >= 0 else -1,
            grip_open_at_k=float(grip[k]) if k >= 0 else np.nan, obj_speed_at_k=float(spd[k]) if k >= 0 else np.nan,
            obj_z_at_k=float(z[k]) if k >= 0 else np.nan, obj_z_final=float(z[-1]),
            eef_dist_at_k=float(dist[k]) if k >= 0 else np.nan,
            first_free_after_k=first_free, last_touch=last_touch,
            steps_k_to_free=(first_free - k) if (k >= 0 and first_free >= 0) else -1,
            trash_touch_at_k=int(touch_trash[k]) if (task == "transport" and k >= 0) else -1,
        ))
        for name, arr in [("succ", succ), ("robot_touch", touch), ("pads_touch", pads),
                          ("any_robot_touch_trash", touch_trash), ("obj_z", z), ("obj_speed", spd),
                          ("grip_open", grip), ("eef_dist", dist), ("in_region", region), ("trash_ok", trash_ok)]:
            per_state[name].append(arr)
        per_state["label_reward"].append(np.concatenate([[np.nan], rewards[:-1]]))
        per_state["demo"].append(np.full(T, int(dk.split("_")[1])))
        per_state["t"].append(np.arange(T))
        if di % 25 == 0:
            print(task, di, dk, f"{time.time() - t0:.0f}s", flush=True)
    os.makedirs(OUT_ROOT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT_ROOT, f"{task}_states.npz"),
                        **{k: np.concatenate(v) for k, v in per_state.items()})
    with open(os.path.join(OUT_ROOT, f"{task}_demos.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(task, "done", len(rows), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    for task in sys.argv[1:]:
        scan(task)
