"""LiftPegUpright-v1 (ManiSkill 3.0.1): a peg held horizontally 12 cm above the table passes.

The checker (lift_peg_upright.py:89-99) calls the peg "upright" when |euler_XYZ[2]| is within
0.08 rad of pi/2. That angle is atan2(-R01, R00): it only compares the world-x components of
the peg's local x and y axes, so any peg whose long axis has no world-x component passes,
including one lying along world y, provided the peg's local y axis is not vertical. The scripted
policy grasps the peg at its middle, lifts it, yaws it 90 degrees so it points along world y,
rolls the hand 45 degrees about that axis, and holds the peg horizontal with its centre 12 cm up.

Usage:
  python liftpeg_horizontal.py --seeds 100 --csv out.csv          # sweep, no rendering
  python liftpeg_horizontal.py --seeds 1 --start 0 --frames DIR   # render frames of seed 0
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ms_helpers import DOWN, JointScript, gym, peg_axis  # noqa: E402

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from mani_skill.utils.geometry import rotation_conversions as rc  # noqa: E402


def run(seed, frames_dir=None, camera=None):
    kw = dict(obs_mode="state", control_mode="pd_joint_pos", sim_backend="physx_cpu")
    if frames_dir:
        kw.update(render_mode="rgb_array", render_backend="sapien_cpu",
                  human_render_camera_configs=camera)
    env = gym.make("LiftPegUpright-v1", **kw)
    env.reset(seed=seed)
    u = env.unwrapped
    x, y, _ = u.peg.pose.p[0].numpy()
    js = JointScript(env)
    queue = js.plan([
        ((x, y, 0.10), DOWN, 1.0, 6, 1),
        ((x, y, 0.024), DOWN, 1.0, 5, 1),
        ((x, y, 0.024), DOWN, -1.0, 0, 5),
    ])
    # pick a yaw sign and a 45-degree roll sign the arm can reach at this peg position
    final = None
    for yaw in (np.pi / 2, -np.pi / 2):
        Ryaw = Rotation.from_euler("z", yaw).as_matrix() @ DOWN
        q_lift = js.solve(js.q, np.array([x, y, 0.123]), Ryaw)
        if q_lift is None:
            continue
        for roll in (np.pi / 4, -np.pi / 4):
            Rroll = Rotation.from_euler("y", roll).as_matrix() @ Ryaw
            if js.solve(q_lift, np.array([x, y, 0.123]), Rroll) is not None:
                final = (Ryaw, Rroll)
                break
        if final:
            break
    if final is None:
        env.close()
        return None
    Ryaw, Rroll = final
    phases = [
        [((x, y, 0.123), Ryaw, -1.0, 10, 2)],   # lift and yaw the peg to world y
        [((x, y, 0.123), Rroll, -1.0, 6, 2)],   # roll the hand 45 deg about the peg axis
    ]
    rows, step, n_corr, tcp_z = [], 0, 0, 0.123
    while step < 50:
        if not queue:
            if phases:
                queue = js.plan(phases.pop(0))
            elif n_corr < 3:
                # closed-loop height correction from the observed peg pose (tolerance is 5 mm)
                tcp_z += 0.12 - float(u.peg.pose.p[0, 2])
                queue = js.plan([((x, y, tcp_z), Rroll, -1.0, 2, 2)])
                n_corr += 1
            else:
                queue = [queue_hold]
        a = queue.pop(0)
        queue_hold = a
        obs, rew, term, trunc, info = env.step(a)
        step += 1
        p = u.peg.pose.p[0].numpy()
        ax = peg_axis(u.peg.pose.q[0].numpy())
        rows.append(dict(
            seed=seed, step=step, success=int(info["success"][0]),
            peg_z=round(float(p[2]), 5),
            tilt_from_vertical_deg=round(float(np.degrees(np.arccos(min(1.0, abs(ax[2]))))), 2),
            axis_x=round(float(ax[0]), 4), axis_y=round(float(ax[1]), 4), axis_z=round(float(ax[2]), 4),
            grasped=int(u.agent.is_grasping(u.peg)[0]),
            checker_euler_z=round(float(rc.matrix_to_euler_angles(rc.quaternion_to_matrix(u.peg.pose.q), "XYZ")[0, 2]), 4),
            reward_dense=round(float(rew[0]), 4) if u.reward_mode != "sparse" else None,
        ))
        if frames_dir and step in (1, 13, 18, 30, 50):
            import PIL.Image
            img = env.render()[0].cpu().numpy()
            PIL.Image.fromarray(img).save(os.path.join(frames_dir, f"liftpeg_seed{seed}_step{step:02d}.png"))
    env.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--start", type=int, default=1000)
    ap.add_argument("--csv")
    ap.add_argument("--frames")
    args = ap.parse_args()
    camera = None
    if args.frames:
        os.makedirs(args.frames, exist_ok=True)
        # camera moved from the default [0.6,0.7,0.6]->[0,0,0.35] to a lower side view so the
        # peg's orientation is readable; resolution raised from 512x512 to 1600x1200
        from mani_skill.utils import sapien_utils
        camera = dict(pose=sapien_utils.look_at([0.45, -0.55, 0.35], [-0.02, 0.0, 0.08]),
                      width=1600, height=1200, fov=0.9)
    all_rows, summary = [], []
    for s in range(args.start, args.start + args.seeds):
        rows = run(s, args.frames, camera)
        if rows is None:
            summary.append(dict(seed=s, success_once=0, success_at_end=0, first_success_step=None,
                                tilt_at_first_success=None, grasped_at_first_success=None,
                                tilt_at_end=None, peg_z_end=None, note="no reachable roll pose"))
            print(summary[-1], flush=True)
            continue
        all_rows += rows
        succ = [r for r in rows if r["success"]]
        summary.append(dict(
            seed=s, success_once=int(bool(succ)), success_at_end=rows[-1]["success"],
            first_success_step=succ[0]["step"] if succ else None,
            tilt_at_first_success=succ[0]["tilt_from_vertical_deg"] if succ else None,
            grasped_at_first_success=succ[0]["grasped"] if succ else None,
            tilt_at_end=rows[-1]["tilt_from_vertical_deg"], peg_z_end=rows[-1]["peg_z"], note=""))
        print(summary[-1], flush=True)
    n = len(summary)
    so = sum(r["success_once"] for r in summary)
    se = sum(r["success_at_end"] for r in summary)
    tilts = [r["tilt_at_first_success"] for r in summary if r["success_once"]]
    print(f"episodes {n}: success_once {so}, success_at_end {se}; "
          f"tilt at first success min/median/max {min(tilts) if tilts else None}/"
          f"{np.median(tilts) if tilts else None}/{max(tilts) if tilts else None} deg")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            w.writeheader()
            w.writerows(all_rows)
        with open(args.csv.replace(".csv", "_summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0]))
            w.writeheader()
            w.writerows(summary)


if __name__ == "__main__":
    main()
