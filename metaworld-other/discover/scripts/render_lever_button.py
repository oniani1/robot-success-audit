"""Render MuJoCo frames + joint traces for the lever-pull and button-press findings.

Outputs (in FIG_DIR):
  lever_frame{0..3}.png 4 raw frames: reset (q=0), declared stop (q=+1.57, posed), expert at first
                        success, expert at step 500. Fixed free camera, scene lighting unchanged.
  lever_trace.csv/.png  q(t), success flag, reward for the same episode
  button_frame{0..2}.png 3 raw frames: button posed exactly at its stop (q=-0.06), expert at first
                        success, expert at step 500.
  button_trace.csv
Usage: python render_lever_button.py FIG_DIR
"""
import csv
import sys
from pathlib import Path

import json

import mujoco
import numpy as np
from PIL import Image

W, H = 1200, 900


def make_env(task, seed=7, idx=0):
    import metaworld
    mt = metaworld.MT1(task, seed=seed)
    env = mt.train_classes[task]()
    env.set_task(mt.train_tasks[idx])
    env.model.vis.global_.offwidth = W
    env.model.vis.global_.offheight = H
    return env


def cam(lookat, distance, azimuth, elevation):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance = distance
    c.azimuth = azimuth
    c.elevation = elevation
    return c


def snap(renderer, env, camera):
    renderer.update_scene(env.data, camera=camera)
    return renderer.render().copy()


def lever(fig_dir):
    from metaworld.policies import ENV_POLICY_MAP
    env = make_env("lever-pull-v3")
    m, d = env.model, env.data
    adr = int(m.joint("LeverAxis").qposadr[0])
    obs, _ = env.reset()
    base = np.array(m.body("lever").pos)
    axle = base + np.array([0.12, 0.0, 0.25])
    camera = cam(axle + np.array([0.0, -0.02, -0.02]), 1.05, 180.0, -12.0)  # looking along +x at the lever's rotation plane
    r = mujoco.Renderer(m, H, W)
    frames, labels = [], []
    frames.append(snap(r, env, camera))
    labels.append(f"reset: q = {d.qpos[adr]:+.2f} rad")
    # posed frame at the declared upper stop (kinematic only, restored afterwards)
    qsave, vsave = d.qpos.copy(), d.qvel.copy()
    d.qpos[adr] = m.jnt_range[m.joint("LeverAxis").id][1]
    mujoco.mj_forward(m, d)
    frames.append(snap(r, env, camera))
    labels.append(f"posed at declared stop: q = +1.57 rad (success = 0)")
    d.qpos[:], d.qvel[:] = qsave, vsave
    mujoco.mj_forward(m, d)
    pol = ENV_POLICY_MAP["lever-pull-v3"]()
    rows, first = [], None
    for k in range(500):
        obs, rew, term, trunc, info = env.step(pol.get_action(obs))
        q = float(d.qpos[adr])
        rows.append(dict(step=k + 1, q_rad=q, q_deg=np.degrees(q), success=int(info["success"]), reward=float(rew)))
        if info["success"] and first is None:
            first = k + 1
            frames.append(snap(r, env, camera))
            labels.append(f"expert, first success (step {first}): q = {q:+.2f} rad")
    frames.append(snap(r, env, camera))
    labels.append(f"expert, step 500: q = {rows[-1]['q_rad']:+.2f} rad, success = {rows[-1]['success']}")
    r.close()
    with open(fig_dir / "lever_trace.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for n, (im, lab) in enumerate(zip(frames, labels)):
        Image.fromarray(im).save(fig_dir / f"lever_frame{n}.png")
    (fig_dir / "lever_frames.json").write_text(json.dumps(labels, indent=1))
    env.close()
    return first, rows[-1]


def button(fig_dir):
    from metaworld.policies import ENV_POLICY_MAP
    env = make_env("button-press-v3")
    m, d = env.model, env.data
    jid = m.joint("btnbox_joint").id
    adr = int(m.jnt_qposadr[jid])
    obs, _ = env.reset()
    box = np.array(m.body("box").pos)
    camera = cam(box + np.array([0.0, -0.13, 0.0]), 0.42, 0.0, -8.0)  # side view along -x, button axis horizontal in image
    r = mujoco.Renderer(m, H, W)
    frames, labels = [], []
    qsave, vsave = d.qpos.copy(), d.qvel.copy()
    mocap_save = d.mocap_pos.copy()
    d.qpos[adr] = m.jnt_range[jid][0]
    mujoco.mj_forward(m, d)
    o = env._get_obs()
    _, info = env.evaluate_state(o, np.zeros(4, dtype=np.float32))
    frames.append(snap(r, env, camera))
    labels.append(f"posed at its stop q = -0.060 m: obj_to_target = {info['obj_to_target']*1000:.1f} mm (needs <= 20), success = {int(info['success'])}")
    d.qpos[:], d.qvel[:] = qsave, vsave
    d.mocap_pos[:] = mocap_save
    mujoco.mj_forward(m, d)
    pol = ENV_POLICY_MAP["button-press-v3"]()
    rows, first = [], None
    for k in range(500):
        obs, rew, term, trunc, info = env.step(pol.get_action(obs))
        q = float(d.qpos[adr])
        rows.append(dict(step=k + 1, q_m=q, beyond_stop_mm=max(0.0, (m.jnt_range[jid][0] - q) * 1000),
                         obj_to_target_mm=float(info["obj_to_target"]) * 1000, success=int(info["success"]), reward=float(rew)))
        if info["success"] and first is None:
            first = k + 1
            frames.append(snap(r, env, camera))
            labels.append(f"expert, first success (step {first}): q = {q:+.3f} m ({(m.jnt_range[jid][0]-q)*1000:.1f} mm past stop)")
    frames.append(snap(r, env, camera))
    labels.append(f"expert, step 500: q = {rows[-1]['q_m']:+.3f} m ({rows[-1]['beyond_stop_mm']:.1f} mm past stop)")
    r.close()
    with open(fig_dir / "button_trace.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for n, (im, lab) in enumerate(zip(frames, labels)):
        Image.fromarray(im).save(fig_dir / f"button_frame{n}.png")
    (fig_dir / "button_frames.json").write_text(json.dumps(labels, indent=1))
    env.close()
    return first, rows[-1]


if __name__ == "__main__":
    fd = Path(sys.argv[1])
    fd.mkdir(parents=True, exist_ok=True)
    print("lever", lever(fd))
    print("button", button(fd))
