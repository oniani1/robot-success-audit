"""Claim 1: compiled geometry of ball, rim and success zone in metaworld 3.1.2 basketball-v3.

Read-only. Builds the env, inspects the compiled MuJoCo model, and probes the installed
compute_reward with synthetic observations.
"""
import itertools
import json
import sys
from pathlib import Path

import metaworld
import mujoco as mj
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "out"
NAME = "basketball-v3"


def capsule_segments(m, d, ids):
    centers = d.geom_xpos[ids].copy()
    axes = d.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2].copy()
    half = m.geom_size[ids, 1].copy()
    return centers, axes, half


def point_segment_distance(p, c, a, h):
    """Distance from points p (N,3) to segments c +/- h*a (K,3)."""
    disp = p[:, None, :] - c[None]
    t = np.clip((disp * a[None]).sum(-1), -h[None], h[None])
    return np.linalg.norm(disp - t[..., None] * a[None], axis=-1)


def main():
    bench = metaworld.MT1(NAME, seed=9017)
    env = bench.train_classes[NAME]()
    report = {}
    for i in (0, 12, 49):
        env.set_task(bench.train_tasks[i])
        obs, _ = env.reset(seed=123456)
        m, d = env.model, env.data
        hoop = d.body("hooplink").xpos.copy()
        report[f"task{i}"] = dict(
            hooplink=hoop.tolist(), site_goal_xpos=d.site("goal").xpos.tolist(),
            site_goal_local_pos=m.site("goal").pos.tolist(), target_pos=np.asarray(env._target_pos).tolist(),
            obs_goal=obs[-3:].tolist(), ball=obs[4:7].tolist(), basket_goal_body=m.body("basket_goal").pos.tolist())
        # step once and check again that the target does not drift
        o2, r, *_ = env.step(np.zeros(4))
        report[f"task{i}"]["obs_goal_after_step"] = o2[-3:].tolist()
        report[f"task{i}"]["target_after_step"] = np.asarray(env._target_pos).tolist()
        report[f"task{i}"]["site_goal_local_pos_after_step"] = m.site("goal").pos.tolist()

    m, d = env.model, env.data
    ball = m.geom("objGeom").id
    report["ball_geom_type"] = int(m.geom_type[ball])
    report["ball_radius_m"] = float(m.geom_size[ball, 0])
    report["ball_mass"] = float(m.body_mass[m.geom_bodyid[ball]])
    hoop_body = m.body("hooplink").id
    hoop_geoms = np.flatnonzero(m.geom_bodyid == hoop_body)
    caps = hoop_geoms[m.geom_type[hoop_geoms] == mj.mjtGeom.mjGEOM_CAPSULE]
    boxes = hoop_geoms[m.geom_type[hoop_geoms] == mj.mjtGeom.mjGEOM_BOX]
    report["n_capsules"] = int(len(caps))
    report["capsule_radius"] = m.geom_size[caps, 0].tolist()
    report["capsule_halflength"] = m.geom_size[caps, 1].tolist()
    report["capsule_contype_conaffinity"] = [(int(m.geom_contype[c]), int(m.geom_conaffinity[c])) for c in caps]
    report["ball_contype_conaffinity"] = (int(m.geom_contype[ball]), int(m.geom_conaffinity[ball]))
    report["hoop_box_geoms"] = [dict(pos=(d.geom_xpos[b] - d.body("hooplink").xpos).tolist(),
                                     size=m.geom_size[b].tolist()) for b in boxes]
    hoop = d.body("hooplink").xpos.copy()
    c, a, h = capsule_segments(m, d, caps)
    rel = c - hoop
    report["capsule_center_rel_hooplink_mm"] = (rel * 1000).round(4).tolist()
    report["capsule_axis"] = a.round(6).tolist()
    # Endpoints of capsule axes
    ends = np.concatenate([c + h[:, None] * a, c - h[:, None] * a]) - hoop
    report["capsule_axis_endpoint_radius_mm_min_max"] = [float(np.linalg.norm(ends[:, :2], axis=1).min() * 1000),
                                                         float(np.linalg.norm(ends[:, :2], axis=1).max() * 1000)]
    report["capsule_axis_z_rel_hooplink_mm_min_max"] = [float(ends[:, 2].min() * 1000), float(ends[:, 2].max() * 1000)]

    # Inner opening: for a ball centre in the capsule midplane at radial offset r in direction phi,
    # what is the clearance from the ball surface to the nearest capsule surface?
    zplane = hoop[2] - 0.001
    phis = np.linspace(0, 2 * np.pi, 3601)
    worst_clear_at_axis = None
    rows = []
    for r_mm in (0, 2, 4, 6, 10, 20, 34):
        pts = np.stack([hoop[0] + r_mm / 1000 * np.cos(phis), hoop[1] + r_mm / 1000 * np.sin(phis),
                        np.full_like(phis, zplane)], 1)
        dist = point_segment_distance(pts, c, a, h).min(1)
        clear = dist - 0.01 - report["ball_radius_m"]
        rows.append((r_mm, float(clear.min() * 1000), float(clear.max() * 1000)))
    report["midplane_clearance_by_offset_mm(min,max over direction)"] = rows
    # largest radial offset with nonnegative clearance in the worst direction
    lo, hi = 0.0, 0.02
    for _ in range(60):
        mid = (lo + hi) / 2
        pts = np.stack([hoop[0] + mid * np.cos(phis), hoop[1] + mid * np.sin(phis), np.full_like(phis, zplane)], 1)
        if (point_segment_distance(pts, c, a, h).min(1) - 0.04).min() >= 0:
            lo = mid
        else:
            hi = mid
    report["max_offset_with_zero_overlap_any_direction_mm"] = lo * 1000
    # Vertical: on axis, height above midplane at which the ball first touches a capsule
    zs = np.linspace(0, 0.06, 60001)
    pts = np.stack([np.full_like(zs, hoop[0]), np.full_like(zs, hoop[1]), zplane + zs], 1)
    dist = point_segment_distance(pts, c, a, h).min(1) - 0.04
    report["on_axis_min_clearance_mm"] = float(dist.min() * 1000)
    # off-axis: any centre with |z - plane| > 41 mm cannot touch a capsule (vertical separation)
    report["capsule_vertical_extent_plus_radii_mm"] = float((np.abs(ends[:, 2] + 0.001).max() + 0.04) * 1000)

    # Success predicate as implemented: probe compute_reward with synthetic observations.
    env.set_task(bench.train_tasks[0])
    obs, _ = env.reset()
    hoop = env.data.body("hooplink").xpos.copy()
    rng = np.random.default_rng(0)
    mism = 0
    n = 0
    lowest_success_z = np.inf
    for _ in range(20000):
        p = hoop + [0, 0, 0.05] + rng.uniform([-0.1, -0.1, -0.06], [0.1, 0.1, 0.06])
        o = obs.copy()
        o[4:7] = p
        r, info = env.evaluate_state(o, np.zeros(4))
        dist = np.sqrt((p[0] - hoop[0]) ** 2 + (p[1] - hoop[1]) ** 2 + 4 * (p[2] - 0.3) ** 2)
        pred = dist <= 0.08
        n += 1
        if bool(info["success"]) != pred or ((r == 10) != (dist < 0.08)):
            mism += 1
        if info["success"]:
            lowest_success_z = min(lowest_success_z, p[2])
    report["predicate_probe_n"] = n
    report["predicate_probe_mismatches"] = mism
    report["lowest_success_z_in_probe_m"] = float(lowest_success_z)
    # Exact boundary on axis
    for z in (0.2599, 0.26, 0.2601, 0.3399, 0.34, 0.3401):
        o = obs.copy()
        o[4:7] = [hoop[0], hoop[1], z]
        r, info = env.evaluate_state(o, np.zeros(4))
        report[f"on_axis_z={z}"] = dict(success=float(info["success"]), reward=float(r))
    # Min success distance at the capsule midplane (249 mm) on axis
    report["scaled_distance_at_midplane_on_axis_m"] = float(2 * (0.3 - 0.249))
    report["scaled_distance_at_hooplink_plane_on_axis_m"] = float(2 * (0.3 - 0.25))
    # Ball bottom and rim top when centre is at 260 mm on axis
    report["ball_bottom_when_centre_at_260_mm"] = 260 - 30
    report["rim_capsule_top_mm"] = 249 + 10
    OUT.mkdir(exist_ok=True)
    (OUT / "geometry.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
