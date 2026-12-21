"""E2: grasp -> carry -> hold over the target WITHOUT ever releasing, on all 24 official episode ids per task.

Variants: 'hover' (source COM held 6 mm below the top of evaluate()'s z window, so there is an air gap) and
'press' (source lowered onto the target while still clamped). The episode verdict is info['success'] at the
TimeLimit step (60, eggplant 120), which is what maniskill2_evaluator.py records. Writes hover_episodes.csv
and hover_steps_example.csv.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import headless_simpler as hs  # noqa: E402
from audit_common import shape_world_vertices, world_aabb  # noqa: E402
from scripted import CarryAndHold  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(HERE) == "jobs":
    HERE = os.path.dirname(HERE)
EPISODES = [int(x) for x in os.environ.get("AUDIT_EPISODES", "").split(",") if x] or list(range(24))
TOL = {"carrot": 0.02, "spoon": 0.02, "stack": 0.02, "eggplant": 0.06}

ep_rows, step_rows = [], []
for key, env_id in hs.ENV_IDS.items():
    env = hs.make(env_id)
    for variant in ("hover", "press"):
        for ep in EPISODES:
            obs, info = env.reset(options={"obj_init_options": {"episode_id": ep}})
            u = env.unwrapped
            src, tgt = u.episode_source_obj, u.episode_target_obj
            th, sh = u.episode_target_obj_bbox_world / 2, u.episode_source_obj_bbox_world / 2
            dz_max = th[2] + sh[2] + TOL[key]
            if variant == "hover":
                hover_dz = dz_max - 0.006
            else:
                # resting height: source bottom on target top (AABB), pushed 2 mm further down
                slo, _ = world_aabb(src)
                _, thi = world_aabb(tgt)
                hover_dz = (thi[2] - u.target_obj_pose.p[2]) + (u.source_obj_pose.p[2] - slo[2]) - 0.002
            pol = CarryAndHold(u, hover_dz=hover_dz)
            truncated, n = False, 0
            while not truncated:
                a = pol.act()
                obs, reward, terminated, truncated, info = env.step(a)
                rec = pol.record(info)
                n += 1
                if ep == EPISODES[0]:
                    step_rows.append(dict(task=key, variant=variant, episode=ep, **rec))
            log = pol.log
            succ_steps = [r["t"] for r in log if r["success"]]
            last = log[-1]
            row = dict(task=key, variant=variant, episode=ep, steps=n, hover_dz_cmd=round(hover_dz, 4), dz_window_max=round(dz_max, 4),
                       official_verdict_success=bool(terminated), last_grasped=last["grasped"], last_gripper_qpos=last["gripper_qpos"],
                       last_gap_cm=last["gap_cm"], last_xy_dist=last["xy_dist"], last_dz=last["dz"], last_touches=last["touches"],
                       first_success_step=succ_steps[0] if succ_steps else -1, n_success_steps=len(succ_steps),
                       ever_grasped=any(r["grasped"] for r in log))
            ep_rows.append(row)
            print(row, flush=True)
    env.close()

with open(os.path.join(HERE, "hover_episodes.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(ep_rows[0].keys()))
    w.writeheader()
    w.writerows(ep_rows)
with open(os.path.join(HERE, "hover_steps_example.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(step_rows[0].keys()))
    w.writeheader()
    w.writerows(step_rows)

print("\nSUMMARY (official verdict = success at the TimeLimit step; gripper never opened after the grasp)")
for key in hs.ENV_IDS:
    for variant in ("hover", "press"):
        rs = [r for r in ep_rows if r["task"] == key and r["variant"] == variant]
        s = [r for r in rs if r["official_verdict_success"]]
        sg = [r for r in s if r["last_grasped"]]
        air = [r for r in s if r["last_gap_cm"] > 0 and r["last_grasped"]]
        print(f"  {key:8s} {variant:5s}: success {len(s)}/{len(rs)}; success while still grasped {len(sg)}/{len(rs)}; "
              f"success grasped AND air gap>0 {len(air)}/{len(rs)}; median last gap of successes "
              f"{np.median([r['last_gap_cm'] for r in s]) if s else float('nan'):.2f} cm")
