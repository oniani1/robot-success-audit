"""Figure for the RollBall finding: one episode of the published PPO checkpoint (the policy that
generated the official RL demos). Three frames: first success (ball inside the goal disk),
a few steps later (ball past the disk, success=False), final step 80 (ball on the floor),
plus a per-step plot of ball distance to the goal centre with the success steps marked.

Camera: added view eye [1.25, -0.25, 0.75] looking at [-0.1, -0.85, -0.1], fov 1.0, 1600x1200
(default human camera is [-0.6, 1.3, 0.8] -> [0, 0.13, 0], 512x512, behind the robot).
Usage: python -I figure_rollball.py PPO_CKPT OUT_DIR [seed]
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ms_helpers import gym  # noqa: E402
from run_published_ppo import Agent  # noqa: E402

import numpy as np  # noqa: E402
import PIL.Image  # noqa: E402
import PIL.ImageDraw  # noqa: E402
import PIL.ImageFont  # noqa: E402
import torch  # noqa: E402
from mani_skill.utils import sapien_utils  # noqa: E402


def main():
    ckpt, out_dir = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    os.makedirs(out_dir, exist_ok=True)
    cam = dict(pose=sapien_utils.look_at([1.25, -0.25, 0.75], [-0.1, -0.85, -0.1]),
               width=1600, height=1200, fov=1.0)
    env = gym.make("RollBall-v1", obs_mode="state", control_mode="pd_joint_delta_pos",
                   sim_backend="physx_cpu", render_mode="rgb_array", render_backend="sapien_cpu",
                   human_render_camera_configs=cam)
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    agent = Agent(sd["actor_mean.0.weight"].shape[1], sd["actor_mean.6.weight"].shape[0])
    agent.load_state_dict(sd)
    rows, frames, first = [], {}, None
    for t in range(1, 81):
        with torch.no_grad():
            obs, _, _, _, info = env.step(agent.actor_mean(obs.float()))
        b, g = u.ball.pose.p[0].numpy(), u.goal_region.pose.p[0].numpy()
        s = int(info["success"][0])
        rows.append(dict(seed=seed, step=t, success=s, ball_x=float(b[0]), ball_y=float(b[1]),
                         ball_z=float(b[2]), dist_to_goal_xy=float(np.linalg.norm(b[:2] - g[:2])),
                         ball_speed_xy=float(np.linalg.norm(u.ball.linear_velocity[0, :2].numpy()))))
        if s and first is None:
            first = t
        if t == first or (first and t == first + 6) or t == 80:
            frames[t] = env.render()[0].cpu().numpy()
    env.close()
    with open(os.path.join(out_dir, "rollball_ppo_episode.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    try:
        font = PIL.ImageFont.truetype("arial.ttf", 46)
    except OSError:
        font = PIL.ImageFont.load_default()
    panels = []
    for t in sorted(frames):
        r = rows[t - 1]
        im = PIL.Image.fromarray(frames[t])
        d = PIL.ImageDraw.Draw(im)
        d.rectangle([0, 0, im.width, 140], fill=(255, 255, 255))
        d.text((24, 14), f"step {t}: checker success = {bool(r['success'])}", fill=(0, 0, 0), font=font)
        d.text((24, 76), f"ball {100 * r['dist_to_goal_xy']:.0f} cm from goal centre, "
                         f"{r['ball_speed_xy']:.2f} m/s, z = {r['ball_z']:+.2f} m", fill=(0, 0, 0), font=font)
        panels.append(im.resize((1200, 900)))
    W = PIL.Image.new("RGB", (1200 * len(panels) + 20 * (len(panels) - 1), 900), (255, 255, 255))
    for i, p in enumerate(panels):
        W.paste(p, (i * 1220, 0))
    W.save(os.path.join(out_dir, "rollball_pass_through.png"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = [r["step"] for r in rows]
    fig, ax = plt.subplots(figsize=(12, 4.5), dpi=120)
    ax.plot(steps, [r["dist_to_goal_xy"] for r in rows], color="#1f4e79", lw=2, label="ball-to-goal distance (xy)")
    ax.axhline(0.1, color="#888888", ls="--", lw=1, label="goal radius 0.10 m")
    for r in rows:
        if r["success"]:
            ax.axvspan(r["step"] - 0.5, r["step"] + 0.5, color="#f4b183", alpha=0.6, lw=0)
    ax.set_xlabel("control step (20 Hz)")
    ax.set_ylabel("distance (m)")
    ax.set_title(f"RollBall-v1, published PPO checkpoint, seed {seed}: success steps shaded; "
                 f"success_once=1, success_at_end={rows[-1]['success']}")
    ax.legend(loc="upper right", frameon=False)
    ax.set_xlim(0, 81)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "rollball_distance_plot.png"))
    print("first success", first, "frames", sorted(frames))


if __name__ == "__main__":
    main()
