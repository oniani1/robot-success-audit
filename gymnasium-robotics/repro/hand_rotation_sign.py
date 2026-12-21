"""Shadow Hand Manipulate: how often the rotation check rejects the goal orientation itself.

Part A (sampling, no policy): for every registered Block/Egg/Pen variant, reset N seeds and ask
the env's own `_is_success` two questions:
  1. exact_goal_ok: is an object placed exactly at the goal pose (same position, same quaternion)
     credited?
  2. short_path_ok: is the object credited after the shortest rotation from its reset orientation
     to the goal orientation? A continuous rotation moves the free-joint quaternion continuously,
     so the shortest rotation ends at sign(<q0, q_goal>) * q_goal.
Part B (MuJoCo physics): one BlockRotateZ seed and one Pen seed are driven to the goal orientation
with mj_step and then scored through env.step(); frames are rendered for the report.

Usage: python hand_rotation_sign.py [N_SEEDS] [OUT_DIR]
"""
import csv
import os
import sys

import gymnasium as gym
import mujoco
import numpy as np

import gymnasium_robotics

gym.register_envs(gymnasium_robotics)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT, exist_ok=True)

ENV_IDS = [
    "HandManipulateBlockRotateZ-v1",
    "HandManipulateBlockRotateParallel-v1",
    "HandManipulateBlockRotateXYZ-v1",
    "HandManipulateBlock-v1",
    "HandManipulateEggRotate-v1",
    "HandManipulateEgg-v1",
    "HandManipulatePenRotate-v1",
    "HandManipulatePen-v1",
    "HandManipulatePenRotate_BooleanTouchSensors-v1",
]


def quat_angle(qa, qb):
    """True angle between two orientations, independent of quaternion sign."""
    return 2 * np.arccos(np.clip(abs(float(np.dot(qa, qb))), -1.0, 1.0))


def part_a():
    rows = []
    summary = []
    for env_id in ENV_IDS:
        env = gym.make(env_id)
        u = env.unwrapped
        n_exact_fail = n_short_fail = n_neg = 0
        for s in range(N):
            obs, _ = env.reset(seed=s)
            goal = obs["desired_goal"].copy()
            q0 = obs["achieved_goal"][3:].copy()
            qg = goal[3:].copy()
            dot = float(np.dot(q0, qg))
            exact = goal.copy()
            exact_ok = float(u._is_success(exact.copy(), goal.copy()))
            short = goal.copy()
            short[3:] = np.sign(dot) * qg if dot != 0 else qg
            short_ok = float(u._is_success(short.copy(), goal.copy()))
            _, drot_short = u._goal_distance(short.copy(), goal.copy())
            n_exact_fail += exact_ok == 0.0
            n_short_fail += short_ok == 0.0
            n_neg += dot < 0
            rows.append(
                dict(
                    env_id=env_id,
                    seed=s,
                    dot_q0_qgoal=round(dot, 6),
                    shortest_rotation_rad=round(quat_angle(q0, qg), 4),
                    exact_goal_credited=int(exact_ok),
                    shortest_path_credited=int(short_ok),
                    env_d_rot_at_shortest_endpoint=round(float(drot_short), 4),
                )
            )
        env.close()
        summary.append(
            dict(
                env_id=env_id,
                n=N,
                exact_goal_rejected=int(n_exact_fail),
                exact_goal_rejected_pct=round(100.0 * n_exact_fail / N, 2),
                shortest_rotation_rejected=int(n_short_fail),
                shortest_rotation_rejected_pct=round(100.0 * n_short_fail / N, 2),
                dot_negative=int(n_neg),
            )
        )
        print(summary[-1], flush=True)
    with open(os.path.join(OUT, "hand_rotation_sign_per_seed.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "hand_rotation_sign_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)


def freeze_object_physics(u):
    """Gravity, object collisions and object joint damping off, so mj_step only integrates the
    commanded spin. The joint damping (0.01) against the block's tiny inertia would otherwise
    remove ~40% of the commanded angular velocity per 2 ms step."""
    u.model.opt.gravity[:] = 0.0
    gid = u._model_names.geom_name2id["object"]
    u.model.geom_contype[gid] = 0
    u.model.geom_conaffinity[gid] = 0
    jid = u._model_names.joint_name2id["object:joint"]
    dof = u.model.jnt_dofadr[jid]
    u.model.dof_damping[dof : dof + 6] = 0.0


def spin_object(u, axis_world, angle, steps=600):
    """Rotate the object about a world axis through its centre by `angle`, integrated by mj_step."""
    jid = u._model_names.joint_name2id["object:joint"]
    dof = u.model.jnt_dofadr[jid]
    qadr = u.model.jnt_qposadr[jid]
    omega = angle / (steps * u.model.opt.timestep)
    for _ in range(steps):
        # free-joint angular velocity is expressed in the body frame
        R = u.data.xmat[u._model_names.body_name2id["object"]].reshape(3, 3)
        u.data.qvel[dof : dof + 3] = 0.0
        u.data.qvel[dof + 3 : dof + 6] = R.T @ (omega * np.asarray(axis_world, float))
        mujoco.mj_step(u.model, u.data)
    u.data.qvel[dof : dof + 6] = 0.0
    mujoco.mj_forward(u.model, u.data)
    return u.data.qpos[qadr + 3 : qadr + 7].copy()


def mat_from_quat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def rot_err_deg(qa, qb):
    Ra, Rb = mat_from_quat(qa), mat_from_quat(qb)
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def part_b():
    from PIL import Image

    lines = []
    # ---- Block, RotateZ: shortest rotation vs. the long way round
    env_id = "HandManipulateBlockRotateZ-v1"
    for s in range(200):
        env = gym.make(env_id, render_mode="rgb_array", width=1280, height=960)
        obs, _ = env.reset(seed=s)
        q0, qg = obs["achieved_goal"][3:], obs["desired_goal"][3:]
        if np.dot(q0, qg) < 0:
            break
        env.close()
    u = env.unwrapped
    # world-frame relative rotation q_rel with q_goal = q_rel * q0, taken the short way (w >= 0)
    q_rel = np.zeros(4)
    q0_conj = np.array([q0[0], -q0[1], -q0[2], -q0[3]])
    mujoco.mju_mulQuat(q_rel, np.asarray(qg, float), q0_conj)
    if q_rel[0] < 0:
        q_rel = -q_rel
    short = 2 * np.arccos(np.clip(q_rel[0], -1, 1))
    axis = q_rel[1:] / np.linalg.norm(q_rel[1:])
    long_ = short - 2 * np.pi
    state = (u.data.qpos.copy(), u.data.qvel.copy(), u.data.time)
    lines.append(
        f"{env_id} seed={s}: reset quat {np.round(q0, 4)}, goal quat {np.round(qg, 4)}, "
        f"shortest rotation {np.degrees(short):.1f} deg about world axis {np.round(axis, 3)}"
    )
    for label, ang in (("shortest", short), ("long_way", long_)):
        u.data.qpos[:], u.data.qvel[:], u.data.time = state[0], state[1], state[2]
        mujoco.mj_forward(u.model, u.data)
        freeze_object_physics(u)
        q_end = spin_object(u, axis, ang)
        obs, rew, term, trunc, info = env.step(np.zeros(20))
        err = rot_err_deg(obs["achieved_goal"][3:], obs["desired_goal"][3:])
        lines.append(
            f"  {label:9s}: rotated {np.degrees(ang):7.1f} deg -> quat {np.round(obs['achieved_goal'][3:], 4)}, "
            f"goal quat {np.round(obs['desired_goal'][3:], 4)}, true orientation error {err:.3f} deg, "
            f"info['is_success']={info['is_success']}, sparse reward={rew}"
        )
        img = env.render()
        Image.fromarray(img).save(os.path.join(OUT, f"_frame_block_{label}.png"))
    env.close()

    # ---- Pen (position + rotation goal): put the pen exactly on its goal pose
    env_id = "HandManipulatePen-v1"
    picked = {}
    for s in range(400):
        env = gym.make(env_id)
        obs, _ = env.reset(seed=s)
        g = obs["desired_goal"].copy()
        ok = float(env.unwrapped._is_success(g.copy(), g.copy()))
        env.close()
        key = "credited" if ok else "rejected"
        if key not in picked:
            picked[key] = s
        if len(picked) == 2:
            break
    for key, s in picked.items():
        env = gym.make(env_id, render_mode="rgb_array", width=1280, height=960)
        obs, _ = env.reset(seed=s)
        u = env.unwrapped
        g = obs["desired_goal"].copy()
        freeze_object_physics(u)
        jid = u._model_names.joint_name2id["object:joint"]
        qadr = u.model.jnt_qposadr[jid]
        dof = u.model.jnt_dofadr[jid]
        u.data.qpos[qadr : qadr + 7] = g
        u.data.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(u.model, u.data)
        obs, rew, term, trunc, info = env.step(np.zeros(20))
        pos_err = np.linalg.norm(obs["achieved_goal"][:3] - g[:3])
        err = rot_err_deg(obs["achieved_goal"][3:], g[3:])
        d_pos, d_rot = u._goal_distance(obs["achieved_goal"].copy(), g.copy())
        lines.append(
            f"{env_id} seed={s} ({key}): pen placed on goal pose; position error {1000 * pos_err:.2f} mm, "
            f"true orientation error {err:.3f} deg, env d_rot={float(d_rot):.3f} rad, "
            f"info['is_success']={info['is_success']}, sparse reward={rew}"
        )
        img = env.render()
        Image.fromarray(img).save(os.path.join(OUT, f"_frame_pen_{key}.png"))
        env.close()
    with open(os.path.join(OUT, "hand_rotation_sign_physics.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    part_a()
    part_b()
