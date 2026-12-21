"""Figure for the LiftPegUpright finding: the published PPO policy at its first success (peg upright)
next to the scripted grasp-lift-yaw-roll policy at step 50 (peg horizontal, still in the gripper).
Both frames carry success=True from the unmodified checker.

Camera: both panels use the same added side camera (eye [0.6, y+0.02, 0.17] looking at
[-0.05, y, 0.09], fov 0.75, 1600x1200) instead of ManiSkill's default 512x512 human camera.
SAPIEN allows one render device per process, so each panel is rendered in its own process.
Usage: python -I figure_liftpeg.py PPO_CKPT OUT_DIR
"""
import csv
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import liftpeg_horizontal as lh  # noqa: E402
from ms_helpers import gym, peg_axis  # noqa: E402
from run_published_ppo import Agent  # noqa: E402

import numpy as np  # noqa: E402
import PIL.Image  # noqa: E402
import PIL.ImageDraw  # noqa: E402
import PIL.ImageFont  # noqa: E402
import torch  # noqa: E402
from mani_skill.utils import sapien_utils  # noqa: E402


def camera(y):
    return dict(pose=sapien_utils.look_at([0.6, y + 0.02, 0.17], [-0.05, y, 0.09]),
                width=1600, height=1200, fov=0.75)


def ppo_frame(ckpt, seed):
    env = gym.make("LiftPegUpright-v1", obs_mode="state", control_mode="pd_joint_delta_pos",
                   sim_backend="physx_cpu", render_mode="rgb_array", render_backend="sapien_cpu",
                   human_render_camera_configs=camera(0.0))
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    agent = Agent(sd["actor_mean.0.weight"].shape[1], sd["actor_mean.6.weight"].shape[0])
    agent.load_state_dict(sd)
    rows, img = [], None
    for t in range(1, 51):
        with torch.no_grad():
            obs, _, _, _, info = env.step(agent.actor_mean(obs.float()))
        ax = peg_axis(u.peg.pose.q[0].numpy())
        tilt = float(np.degrees(np.arccos(min(1.0, abs(ax[2])))))
        rows.append(dict(policy="published_ppo_pd_joint_delta_pos", seed=seed, step=t,
                         success=int(info["success"][0]), peg_z=float(u.peg.pose.p[0, 2]), tilt_deg=tilt))
        if img is None and info["success"][0]:
            img, at = env.render()[0].cpu().numpy(), rows[-1]
    env.close()
    return img, at, rows


def scripted_frame(seed):
    env0 = gym.make("LiftPegUpright-v1", obs_mode="state", sim_backend="physx_cpu", render_backend="none")
    env0.reset(seed=seed)
    y = float(env0.unwrapped.peg.pose.p[0, 1])
    env0.close()
    out = "_tmp_frames"
    os.makedirs(out, exist_ok=True)
    rows = lh.run(seed, out, camera(y))
    img = np.array(PIL.Image.open(os.path.join(out, f"liftpeg_seed{seed}_step50.png")))
    for f in os.listdir(out):
        os.remove(os.path.join(out, f))
    os.rmdir(out)
    return img, rows[-1], rows


def caption(img, lines):
    im = PIL.Image.fromarray(img)
    d = PIL.ImageDraw.Draw(im)
    try:
        font = PIL.ImageFont.truetype("arial.ttf", 44)
    except OSError:
        font = PIL.ImageFont.load_default()
    d.rectangle([0, 0, im.width, 64 * len(lines) + 20], fill=(255, 255, 255))
    for i, line in enumerate(lines):
        d.text((24, 14 + 64 * i), line, fill=(0, 0, 0), font=font)
    return im


def main():
    ckpt, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    if len(sys.argv) > 3:  # child process: render one panel and stash it
        part = sys.argv[3]
        img, at, rows = ppo_frame(ckpt, seed=1001) if part == "ppo" else scripted_frame(seed=1000)
        np.save(os.path.join(out_dir, f"_{part}.npy"), img)
        with open(os.path.join(out_dir, f"_{part}.json"), "w") as f:
            json.dump(dict(at=at, rows=rows), f)
        return
    for part in ("ppo", "scripted"):
        subprocess.run([sys.executable, "-I", os.path.abspath(__file__), ckpt, out_dir, part], check=True)
    a = np.load(os.path.join(out_dir, "_ppo.npy"))
    b = np.load(os.path.join(out_dir, "_scripted.npy"))
    pa = json.load(open(os.path.join(out_dir, "_ppo.json")))
    pb = json.load(open(os.path.join(out_dir, "_scripted.json")))
    at_a, rows_a, at_b, rows_b = pa["at"], pa["rows"], pb["at"], pb["rows"]
    for part in ("ppo", "scripted"):
        os.remove(os.path.join(out_dir, f"_{part}.npy"))
        os.remove(os.path.join(out_dir, f"_{part}.json"))
    A = caption(a, [f"Published ManiSkill PPO checkpoint, step {at_a['step']}",
                    f"checker: success = True | peg tilt {at_a['tilt_deg']:.1f} deg from vertical"])
    B = caption(b, ["Scripted grasp-lift-yaw-roll policy, step 50",
                    f"checker: success = True | peg tilt {at_b['tilt_from_vertical_deg']:.1f} deg, "
                    f"centre {100 * at_b['peg_z']:.1f} cm up, grasped"])
    W = PIL.Image.new("RGB", (A.width + B.width + 20, A.height), (255, 255, 255))
    W.paste(A, (0, 0))
    W.paste(B, (A.width + 20, 0))
    W.save(os.path.join(out_dir, "liftpeg_upright_vs_horizontal.png"))
    with open(os.path.join(out_dir, "liftpeg_upright_vs_horizontal.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "seed", "step", "success", "peg_z", "tilt_deg"])
        w.writeheader()
        w.writerows(rows_a)
        for r in rows_b:
            w.writerow(dict(policy="scripted_grasp_lift_yaw_roll", seed=r["seed"], step=r["step"],
                            success=r["success"], peg_z=r["peg_z"], tilt_deg=r["tilt_from_vertical_deg"]))
    print("saved", W.size)


if __name__ == "__main__":
    main()
