"""E5: carrot carried to a spot BESIDE the plate (footprints disjoint, ~4 mm apart), held 3 mm above the table,
never released, on all 24 official episodes. The contact clause (success_require_src_completely_on_target=True,
the default for this task) ignores robot links, and the xy test is a circle of radius |half-diagonal of the
plate bbox| + 3 mm = 8.08 cm around the plate COM, while the plate radius is 5.5 cm. Writes beside_held.csv.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from transforms3d.quaternions import quat2mat  # noqa: E402

import headless_simpler as hs  # noqa: E402
from audit_common import shape_world_vertices, world_aabb  # noqa: E402
from scripted import CarryAndHold  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(HERE) == "jobs":
    HERE = os.path.dirname(HERE)
EPISODES = [int(x) for x in os.environ.get("AUDIT_EPISODES", "").split(",") if x] or list(range(24))

rows = []
env = hs.make(hs.ENV_IDS["carrot"])
for ep in EPISODES:
    env.reset(options={"obj_init_options": {"episode_id": ep}})
    u = env.unwrapped
    src, tgt = u.episode_source_obj, u.episode_target_obj
    slo, shi = world_aabb(src)
    table_z = slo[2]
    tcom, scom = u.target_obj_pose.p.copy(), u.source_obj_pose.p.copy()
    tv = shape_world_vertices(tgt)
    plate_r = np.max(np.linalg.norm(tv[:, :2] - tcom[:2], axis=1))
    # offset perpendicular to the carrot's long axis, on the side the carrot starts from
    y_axis = quat2mat(src.pose.q)[:2, 1]
    y_axis /= np.linalg.norm(y_axis)
    if np.dot(scom[:2] - tcom[:2], y_axis) < 0:
        y_axis = -y_axis
    r = 0.075
    hover_dz = (table_z + 0.003 + (scom[2] - slo[2])) - tcom[2]
    pol = CarryAndHold(u, hover_dz=hover_dz, final_xy_offset=r * y_axis)
    truncated = False
    while not truncated:
        a = pol.act()
        _, _, terminated, truncated, info = env.step(a)
        pol.record(info)
    last = pol.log[-1]
    sv = shape_world_vertices(src)
    # smallest xy distance from any carrot vertex to the plate COM vs plate radius -> footprint gap
    min_r = np.min(np.linalg.norm(sv[:, :2] - u.target_obj_pose.p[:2], axis=1))
    lo_now, _ = world_aabb(src)
    row = dict(episode=ep, official_verdict_success=bool(terminated), grasped=last["grasped"],
               com_xy_dist=last["xy_dist"], dz=last["dz"], plate_radius=round(float(plate_r), 4),
               carrot_nearest_point_to_plate_center=round(float(min_r), 4),
               footprint_gap_cm=round(float(min_r - plate_r) * 100, 2),
               carrot_bottom_above_table_cm=round(float(lo_now[2] - table_z) * 100, 2), touches=last["touches"])
    rows.append(row)
    print(row, flush=True)
env.close()
with open(os.path.join(HERE, "beside_held.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
ok = [r for r in rows if r["official_verdict_success"] and r["footprint_gap_cm"] > 0]
print(f"\nSUMMARY carrot held beside plate (footprints disjoint): official success {sum(r['official_verdict_success'] for r in rows)}/{len(rows)}; "
      f"success with carrot entirely outside the plate footprint {len(ok)}/{len(rows)}")
