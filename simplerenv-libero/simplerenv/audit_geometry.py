"""E1: acceptance region of the geometric part of PutOnInSceneEnv.evaluate() (xy circle + z window).

Teleports the source object around the target (no physics step) and calls the env's own evaluate().
For carrot/stack the contact clause is switched off here (success_require_src_completely_on_target=False)
so that only the geometric clause is mapped; spoon/eggplant run with their shipped settings (no contact
clause at all). Contact behaviour is tested with physics in audit_resting.py and audit_hover.py.
Writes geometry.csv.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import sapien.core as sapien  # noqa: E402

import headless_simpler as hs  # noqa: E402
from audit_common import world_aabb  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(HERE) == "jobs":
    HERE = os.path.dirname(HERE)
OUT = os.path.join(HERE, "geometry.csv")
rows = []
for key, env_id in hs.ENV_IDS.items():
    env = hs.make(env_id)
    env.reset(options={"obj_init_options": {"episode_id": 0}})
    u = env.unwrapped
    src, tgt = u.episode_source_obj, u.episode_target_obj
    kw = {"success_require_src_completely_on_target": False} if key in ("carrot", "stack") else {}
    tgt_com = u.target_obj_pose.p.copy()
    lo, hi = world_aabb(tgt)
    half_phys = (hi - lo) / 2
    tgt_center = (hi + lo) / 2
    src_lo, src_hi = world_aabb(src)
    src_com = u.source_obj_pose.p.copy()
    src_below_com = src_com[2] - src_lo[2]  # COM height above the object's lowest point
    tgt_half_bbox = u.episode_target_obj_bbox_world / 2
    src_half_bbox = u.episode_source_obj_bbox_world / 2
    r_thresh = np.linalg.norm(tgt_half_bbox[:2]) + 0.003
    tv = __import__("audit_common").shape_world_vertices(tgt)
    r_phys = np.max(np.linalg.norm(tv[:, :2] - tgt_com[:2], axis=1))
    print(f"== {key}: target physical AABB half-extents {np.round(half_phys, 4)} (center-COM xy offset "
          f"{np.round(tgt_center[:2] - tgt_com[:2], 4)}), top z - COM z = {hi[2] - tgt_com[2]:.4f}, "
          f"max xy distance of any target vertex from target COM = {r_phys:.4f}")
    print(f"   evaluate() uses tgt half bbox {np.round(tgt_half_bbox, 4)} -> xy radius {r_thresh:.4f}; "
          f"src half bbox {np.round(src_half_bbox, 4)}")
    q0 = src.pose.q.copy()
    com_local = src.cmass_local_pose.p

    def place_com(p):
        # set actor pose so that its COM lands at p (keep orientation)
        R = sapien.Pose(q=q0).to_transformation_matrix()[:3, :3]
        src.set_pose(sapien.Pose(p - R @ com_local, q0))

    def accepted(p):
        place_com(p)
        return bool(u.evaluate(**kw)["src_on_target"])

    # z window at the target COM xy
    dzs = np.round(np.arange(-0.01, 0.12, 0.0005), 4)
    acc_dz = [dz for dz in dzs if accepted(tgt_com + np.array([0, 0, dz]))]
    dz_min, dz_max = (min(acc_dz), max(acc_dz)) if acc_dz else (np.nan, np.nan)
    # physical clearance between the source's lowest point and the target's highest point at dz_max
    gap_at_dz_max = (tgt_com[2] + dz_max - src_below_com) - hi[2]
    print(f"   z window for COM offset: ({dz_min:.4f} .. {dz_max:.4f}] -> at dz_max the source bottom is "
          f"{gap_at_dz_max * 100:.1f} cm above the target's top (AABB)")
    # xy reach along several directions at a mid-window height
    dz_mid = 0.5 * (dz_min + dz_max)
    for deg in (0, 45, 90, 180, 270):
        d = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0])
        rs = np.arange(0, 0.15, 0.0005)
        acc_r = [r for r in rs if accepted(tgt_com + d * r + np.array([0, 0, dz_mid]))]
        r_max = max(acc_r) if acc_r else np.nan
        # distance from target COM to the target's physical AABB boundary along d
        t_edge = min([(half_phys[i] + (tgt_center[i] - tgt_com[i]) * np.sign(d[i])) / abs(d[i])
                      for i in range(2) if abs(d[i]) > 1e-9])
        beyond = r_max - t_edge
        print(f"   dir {deg:3d} deg: accepted COM radius {r_max:.4f} m; target edge at {t_edge:.4f} m "
              f"-> COM may lie {beyond * 100:.1f} cm OUTSIDE the target footprint")
        rows.append(dict(task=key, env_id=env_id, dir_deg=deg, r_accept_max=round(r_max, 4),
                         target_edge_dist=round(t_edge, 4), com_beyond_edge_cm=round(beyond * 100, 2),
                         dz_min=dz_min, dz_max=dz_max, hover_gap_at_dz_max_cm=round(gap_at_dz_max * 100, 2),
                         r_thresh_formula=round(r_thresh, 4)))
    env.close()

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("wrote", OUT)
