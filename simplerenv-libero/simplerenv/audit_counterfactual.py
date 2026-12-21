"""E6: why the never-release states pass. At the final step of 'hover' and 'press' carrot/stack episodes (contact
clause ON), recompute the contact clause (a) as shipped (robot links + target ignored), (b) with robot links NOT
ignored, and (c) the ManiSkill3 port's clause (pairwise source-target contact force > 0.05 N,
haosulab/ManiSkill bridge_dataset_eval/base_env.py). Also checks the gripper state. Writes counterfactual.csv."""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import headless_simpler as hs  # noqa: E402
from audit_common import world_aabb  # noqa: E402
from scripted import CarryAndHold  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(HERE) == "jobs":
    HERE = os.path.dirname(HERE)


def clause(u, ignore_robot):
    src, tgt = u.episode_source_obj, u.episode_target_obj
    robot = {l.name for l in u.agent.robot.get_links()}
    ignore = {tgt.name} | (robot if ignore_robot else set())
    for c in u._scene.get_contacts():
        names = (c.actor0.name, c.actor1.name)
        if src.name not in names:
            continue
        other = names[1] if names[0] == src.name else names[0]
        imp = np.linalg.norm(np.sum([p.impulse for p in c.points], axis=0)) if len(c.points) else 0.0
        if other not in ignore and imp > 1e-6:
            return False
    return True


def pair_force(u, dt):
    src, tgt = u.episode_source_obj, u.episode_target_obj
    tot = np.zeros(3)
    for c in u._scene.get_contacts():
        names = {c.actor0.name, c.actor1.name}
        if names == {src.name, tgt.name}:
            tot += np.sum([p.impulse for p in c.points], axis=0) if len(c.points) else 0.0
    return float(np.linalg.norm(tot) / dt)


rows = []
for key in ("carrot", "stack"):
    env = hs.make(hs.ENV_IDS[key])
    for variant in ("hover", "press"):
        for ep in (0, 1, 2, 3):
            env.reset(options={"obj_init_options": {"episode_id": ep}})
            u = env.unwrapped
            th, sh = u.episode_target_obj_bbox_world / 2, u.episode_source_obj_bbox_world / 2
            if variant == "hover":
                dz = th[2] + sh[2] + 0.02 - 0.006
            else:
                slo, _ = world_aabb(u.episode_source_obj)
                _, thi = world_aabb(u.episode_target_obj)
                dz = (thi[2] - u.target_obj_pose.p[2]) + (u.source_obj_pose.p[2] - slo[2]) - 0.002
            pol = CarryAndHold(u, hover_dz=dz)
            truncated = False
            while not truncated:
                _, _, terminated, truncated, info = env.step(pol.act())
            dt = 1.0 / u._sim_freq
            row = dict(task=key, variant=variant, episode=ep, official_success=bool(terminated),
                       grasped=bool(info["is_src_obj_grasped"]),
                       gripper_cmd_closed=True, finger_qpos=round(float(u.agent.robot.get_qpos()[-1]), 4),
                       clause_as_shipped=clause(u, True), clause_robot_links_not_ignored=clause(u, False),
                       ms3_style_pair_force_N=round(pair_force(u, dt), 3))
            row["ms3_clause_pass"] = row["ms3_style_pair_force_N"] > 0.05
            rows.append(row)
            print(row, flush=True)
    env.close()
with open(os.path.join(HERE, "counterfactual.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
