"""E3: source object resting on the TABLE beside the target (not on it), robot untouched, physics settled.

The object is teleported so that its footprint is 2 mm outside the target's footprint, dropped from 2 mm,
then the env is stepped through env.step (zero arm delta, gripper open) for 2 s; the verdict is the
`success` in the info dict returned by env.step, i.e. exactly what the official loop reads.
Also: eggplant drop grid around the basket target plane. Writes resting.csv and eggplant_grid.csv.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import sapien.core as sapien  # noqa: E402
from transforms3d.euler import euler2quat  # noqa: E402
from transforms3d.quaternions import qmult  # noqa: E402

import headless_simpler as hs  # noqa: E402
from audit_common import contacts_of, shape_world_vertices, world_aabb  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(HERE) == "jobs":
    HERE = os.path.dirname(HERE)
NOOP = np.array([0, 0, 0, 0, 0, 0, 1.0])


def settle(env, n=10):
    info = None
    for _ in range(n):
        _, _, term, trunc, info = env.step(NOOP)
    return info


def place_actor(actor, p_lowest_center, q):
    """Pose `actor` with orientation q so its collision AABB is centred at xy and its lowest point at z."""
    actor.set_pose(sapien.Pose([0, 0, 0], q))
    v = shape_world_vertices(actor)
    lo, hi = v.min(0), v.max(0)
    c = (lo + hi) / 2
    actor.set_pose(sapien.Pose([p_lowest_center[0] - c[0], p_lowest_center[1] - c[1], p_lowest_center[2] - lo[2]], q))
    actor.set_velocity(np.zeros(3))
    actor.set_angular_velocity(np.zeros(3))


rows = []
for key in ("spoon", "carrot", "stack", "eggplant"):
    env = hs.make(hs.ENV_IDS[key])
    for ep in (0, 1) if key != "eggplant" else (0,):
        for direction in ("+x", "-x", "+y", "-y"):
            env.reset(options={"obj_init_options": {"episode_id": ep}})
            u = env.unwrapped
            src, tgt = u.episode_source_obj, u.episode_target_obj
            src_lo0, _ = world_aabb(src)
            table_z = src_lo0[2]  # the source starts resting on the table
            tlo, thi = world_aabb(tgt)
            axis = 0 if direction[1] == "x" else 1
            sign = 1 if direction[0] == "+" else -1
            # long axis of the source parallel to the target edge it lies beside
            yaw = np.pi / 2 if axis == 0 else 0.0
            q = qmult(euler2quat(0, 0, yaw), [1, 0, 0, 0]) if key != "stack" else np.array([1, 0, 0, 0.0])
            src.set_pose(sapien.Pose([0, 0, 0], q))
            sv = shape_world_vertices(src)
            half = (sv.max(0) - sv.min(0)) / 2
            c = (tlo + thi) / 2
            pos = c.copy()
            pos[axis] = (thi[axis] + 0.002 + half[axis]) if sign > 0 else (tlo[axis] - 0.002 - half[axis])
            pos[2] = table_z + 0.002
            place_actor(src, pos, q)
            info = settle(env, 10)
            slo, shi = world_aabb(src)
            tlo2, thi2 = world_aabb(tgt)
            overlap_xy = [max(0.0, min(shi[i], thi2[i]) - max(slo[i], tlo2[i])) for i in range(2)]
            touching, _ = contacts_of(u._scene, src)
            com_off = u.source_obj_pose.p - u.target_obj_pose.p
            row = dict(task=key, episode=ep, side=direction, success=bool(info["success"]),
                       src_on_target=bool(info["src_on_target"]),
                       xy_dist_com=round(float(np.linalg.norm(com_off[:2])), 4), dz_com=round(float(com_off[2]), 4),
                       footprint_overlap_x_cm=round(overlap_xy[0] * 100, 2), footprint_overlap_y_cm=round(overlap_xy[1] * 100, 2),
                       src_touches=";".join(f"{k}:{v[0]:.2e}" for k, v in sorted(touching.items())))
            rows.append(row)
            print(row)
    env.close()

with open(os.path.join(HERE, "resting.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

# Eggplant drop grid around the (invisible) basket target plane
env = hs.make(hs.ENV_IDS["eggplant"])
env.reset(options={"obj_init_options": {"episode_id": 0}})
u = env.unwrapped
sink = [a for a in u._scene.get_all_actors() if a.name == "sink"][0]
plane = u.episode_target_obj
plo, phi = world_aabb(plane)
print("plane AABB", np.round(plo, 4), np.round(phi, 4), "plane COM", np.round(u.target_obj_pose.p, 4))
pieces = []
for i, s in enumerate(sink.get_collision_shapes()):
    T = (sink.pose * s.get_local_pose()).to_transformation_matrix()
    g = s.geometry
    v = np.asarray(g.vertices) * np.asarray(g.scale)
    w_ = v @ T[:3, :3].T + T[:3, 3]
    pieces.append((i, w_.min(0), w_.max(0)))
with open(os.path.join(HERE, "sink_pieces.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["piece", "xmin", "ymin", "zmin", "xmax", "ymax", "zmax"])
    for i, lo, hi in pieces:
        w.writerow([i, *np.round(lo, 4), *np.round(hi, 4)])
grid = []
pc = u.target_obj_pose.p.copy()
for dx in np.arange(-0.14, 0.1401, 0.02):
    for dy in np.arange(-0.14, 0.1401, 0.02):
        env.reset(options={"obj_init_options": {"episode_id": 0}})
        u = env.unwrapped
        src = u.episode_source_obj
        q = src.pose.q.copy()
        place_actor(src, [pc[0] + dx, pc[1] + dy, pc[2] + 0.10], q)
        info = settle(env, 10)
        p = u.source_obj_pose.p
        touching, _ = contacts_of(u._scene, src)
        grid.append(dict(dx=round(dx, 3), dy=round(dy, 3), final_x=round(p[0], 4), final_y=round(p[1], 4), final_z=round(p[2], 4),
                         final_xy_dist=round(float(np.linalg.norm(p[:2] - pc[:2])), 4), dz=round(float(p[2] - pc[2]), 4),
                         success=bool(info["success"]), touches=";".join(sorted(touching))))
with open(os.path.join(HERE, "eggplant_grid.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(grid[0].keys()))
    w.writeheader()
    w.writerows(grid)
print("eggplant grid: %d drops, %d success" % (len(grid), sum(g["success"] for g in grid)))
for g in grid:
    if g["success"]:
        print("  success", g)
env.close()
