"""StackPyramid-v1 (ManiSkill 3.0.1): which settled cube arrangements does the checker accept?

Each arrangement is written into the scene with set_pose at reset (robot parked at its rest pose,
away from the cubes); physics then runs 40 control steps with "hold still" joint targets so the
cubes settle under gravity, and `success` is read from env.step's info like any evaluation would.

Task text (stack_pyramid.py:25-36): "pick up a red cube [A], place it next to the green cube [B], and
stack the blue cube [C] on top of the red and green cube ... the blue cube is on top of both the red
and green cube (to within half of the cube size)".

Usage: python -I stackpyramid_configs.py --seeds 50 --csv out.csv [--frames DIR]
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ms_helpers import gym  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from mani_skill.utils.structs import Pose  # noqa: E402

H = 0.02  # cube half size
# offsets of (A, B, C) centres relative to an anchor point on the table, in metres
CONFIGS = {
    "true_pyramid (C bridges A and B)": [(0, -0.021, H), (0, 0.021, H), (0, 0.0, 3 * H)],
    "C on A only, B beside A (4.5 cm)": [(0, 0.0, H), (0, 0.045, H), (0, 0.0, 3 * H)],
    "C on B only, A beside B (4.5 cm)": [(0, 0.045, H), (0, 0.0, H), (0, 0.0, 3 * H)],
    "tower B-A-C (A on B, C on A)": [(0, 0, 3 * H), (0, 0, H), (0, 0, 5 * H)],
    "tower A-B-C (B on A, C on B)": [(0, 0, H), (0, 0, 3 * H), (0, 0, 5 * H)],
    "tower A-C-B (C sandwiched)": [(0, 0, H), (0, 0, 5 * H), (0, 0, 3 * H)],
    "control: all three apart on table": [(0, -0.06, H), (0, 0.06, H), (0.08, 0, H)],
    "control: C on A, B 8 cm away": [(0, 0.0, H), (0, 0.08, H), (0, 0.0, 3 * H)],
}


def run(env, seed, offsets, frames_path=None):
    env.reset(seed=seed)
    u = env.unwrapped
    anchor = np.array([0.02, 0.0, 0.0])
    for cube, off in zip((u.cubeA, u.cubeB, u.cubeC), offsets):
        p = torch.tensor(anchor + np.array(off), dtype=torch.float32)[None]
        cube.set_pose(Pose.create_from_pq(p=p, q=torch.tensor([[1.0, 0, 0, 0]])))
        cube.set_linear_velocity(torch.zeros(1, 3))
        cube.set_angular_velocity(torch.zeros(1, 3))
    hold = torch.zeros(1, env.action_space.shape[-1])
    hold[0, -1] = 1.0  # keep the gripper open
    for _ in range(40):
        _, _, _, _, info = env.step(hold)
    pos = {n: c.pose.p[0].numpy() for n, c in (("A", u.cubeA), ("B", u.cubeB), ("C", u.cubeC))}
    if frames_path:
        import PIL.Image
        PIL.Image.fromarray(env.render()[0].cpu().numpy()).save(frames_path)
    return dict(
        success=int(info["success"][0]),
        C_minus_A_xy_cm=round(100 * float(np.linalg.norm(pos["C"][:2] - pos["A"][:2])), 2),
        C_minus_B_xy_cm=round(100 * float(np.linalg.norm(pos["C"][:2] - pos["B"][:2])), 2),
        A_minus_B_xy_cm=round(100 * float(np.linalg.norm(pos["A"][:2] - pos["B"][:2])), 2),
        z_A=round(float(pos["A"][2]), 4), z_B=round(float(pos["B"][2]), 4), z_C=round(float(pos["C"][2]), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--csv")
    ap.add_argument("--frames")
    args = ap.parse_args()
    kw = dict(obs_mode="state", control_mode="pd_joint_delta_pos", sim_backend="physx_cpu")
    if args.frames:
        os.makedirs(args.frames, exist_ok=True)
        from mani_skill.utils import sapien_utils
        # default human camera is [0.6,0.7,0.6]->[0,0,0.35] at 512x512; this one is a closer
        # oblique view of the cubes at 1600x1200
        kw.update(render_mode="rgb_array", render_backend="sapien_cpu",
                  human_render_camera_configs=dict(
                      pose=sapien_utils.look_at([0.32, -0.22, 0.22], [0.02, 0.0, 0.04]),
                      width=1600, height=1200, fov=0.7))
    env = gym.make("StackPyramid-v1", **kw)
    rows = []
    for name, offs in CONFIGS.items():
        for seed in range(args.seeds):
            fp = None
            if args.frames and seed == 0:
                fp = os.path.join(args.frames, "stackpyramid_" + name.split(" (")[0].split(":")[0]
                                  .replace(" ", "_").replace(",", "") + ".png")
            r = run(env, seed, offs, fp)
            rows.append(dict(config=name, seed=seed, **r))
        ok = [r for r in rows if r["config"] == name]
        print(f"{name:40s} success {sum(r['success'] for r in ok)}/{len(ok)}  "
              f"median C-A {np.median([r['C_minus_A_xy_cm'] for r in ok]):.2f} cm, "
              f"C-B {np.median([r['C_minus_B_xy_cm'] for r in ok]):.2f} cm, "
              f"zC {np.median([r['z_C'] for r in ok]):.3f}", flush=True)
    env.close()
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
