"""Possibility test: full insertion credit while the socket never leaves the table and the left arm never moves.

Follows ACT's own scripted-demo pipeline (scripted_policy.py + record_sim_episodes.py):
1. roll out a mocap (end-effector) trajectory in gym-aloha's InsertionEndEffectorTask scene;
2. take the resulting arm joint positions, with gripper commands substituted, as joint-space actions;
3. replay those actions in the real benchmark env, gym.make('gym_aloha/AlohaInsertion-v0'), reset with the same
   seed (same peg/socket poses), and read its reward.
Only the right arm moves: it picks up the peg as ACT's InsertionPolicy does (same -60 deg pitch, same grasp
height), then slides it into the mouth of the socket lying where it was placed. The left arm keeps its start
pose with the gripper closed.

Usage: python -I scripted_on_table.py OUT_CSV SEED_START SEED_STOP [Z_ALIGN_M]
"""
import collections
import csv
import sys

import gymnasium as gym
import gym_aloha  # noqa: F401
import numpy as np
from dm_control import mujoco as dm_mujoco
from dm_control.rl import control
from gym_aloha.constants import ASSETS_DIR, DT
from gym_aloha.tasks.sim_end_effector import InsertionEndEffectorTask
from gym_aloha.utils import sample_insertion_pose
from gym_aloha.tasks import sim as aloha_sim
from gym_aloha.tasks import sim_end_effector as aloha_ee


def _no_images(self, physics):
    # Images are never read here; skipping the three 640x480 renders per step leaves physics and reward
    # unchanged (rendering does not touch mjData state used by the simulation).
    obs = collections.OrderedDict()
    obs['qpos'] = self.get_qpos(physics)
    obs['qvel'] = self.get_qvel(physics)
    obs['env_state'] = self.get_env_state(physics)
    obs['images'] = {'top': np.zeros((1, 1, 3), np.uint8)}
    return obs


aloha_sim.BimanualViperXTask.get_observation = _no_images
aloha_ee.BimanualViperXEndEffectorTask.get_observation = _no_images

OUT, START, STOP = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
Z_ALIGN = float(sys.argv[4]) if len(sys.argv) > 4 else 0.032   # gripper height that puts the peg axis on the socket axis
T = 400
LEFT_INIT = np.array([-0.31718881, 0.5, 0.29525084, 1, 0, 0, 0])
RIGHT_INIT = np.array([0.31718881, 0.49999888, 0.29525084, 1, 0, 0, 0])
PICK_QUAT_R = np.array([np.cos(np.radians(-30)), 0, np.sin(np.radians(-30)), 0])   # ACT: init * rot_y(-60 deg)


def waypoints(peg, sock):
    sx, sy = sock[0], sock[1]
    return [  # t, xyz, quat, gripper (1 open, 0 closed)
        (0, RIGHT_INIT[:3], RIGHT_INIT[3:], 0),
        (100, peg[:3] + [0, 0, 0.08], PICK_QUAT_R, 1),
        (150, peg[:3] + [0, 0, -0.03], PICK_QUAT_R, 1),          # ACT's grasp height
        (190, peg[:3] + [0, 0, -0.03], PICK_QUAT_R, 0),
        (230, np.array([peg[0], peg[1], Z_ALIGN + 0.03]), PICK_QUAT_R, 0),
        (290, np.array([sx + 0.06 + 0.06 + 0.02, sy, Z_ALIGN]), PICK_QUAT_R, 0),   # peg tip 2 cm outside the mouth
        (360, np.array([sx + 0.04 + 0.06 - 0.005, sy, Z_ALIGN]), PICK_QUAT_R, 0),  # tip 5 mm past the pin face
        (400, np.array([sx + 0.04 + 0.06 - 0.005, sy, Z_ALIGN]), PICK_QUAT_R, 0),
    ]


def interp(wps, t):
    for (t0, x0, q0, g0), (t1, x1, q1, g1) in zip(wps[:-1], wps[1:]):
        if t0 <= t <= t1:
            a = (t - t0) / (t1 - t0)
            return x0 + a * (np.asarray(x1) - x0), q0, g0 + a * (g1 - g0)
    return wps[-1][1], wps[-1][2], wps[-1][3]


def ee_rollout(peg_pose, sock_pose):
    physics = dm_mujoco.Physics.from_xml_path(str(ASSETS_DIR / 'bimanual_viperx_end_effector_insertion.xml'))
    env = control.Environment(physics, InsertionEndEffectorTask(), float('inf'), control_timestep=DT,
                              n_sub_steps=None, flat_observation=False)
    # place the objects through the task's own reset path (physics.reset_context() would also zero the arms)
    aloha_ee.sample_insertion_pose = lambda seed=None: (peg_pose, sock_pose)
    ts = env.reset()
    assert np.allclose(physics.data.qpos[16:30], np.concatenate([peg_pose, sock_pose]))
    wps = waypoints(peg_pose, sock_pose)
    joints = []
    for t in range(T):
        xyz, quat, g = interp(wps, t)
        action = np.concatenate([LEFT_INIT, [0.0], xyz, quat, [g]])
        ts = env.step(action)
        q = ts.observation['qpos'].copy()
        q[6], q[13] = 0.0, g          # ACT replays the commanded (normalized) gripper, not the measured one
        joints.append(q)
    return np.array(joints)


env = gym.make('gym_aloha/AlohaInsertion-v0', obs_type='pixels_agent_pos', render_mode='rgb_array',
               max_episode_steps=T, disable_env_checker=True)
physics = env.unwrapped._env.physics
m, d = physics.model.ptr, physics.data.ptr
names = [physics.model.id2name(i, 'geom') for i in range(m.ngeom)]
PEG, PIN, TABLE = names.index('red_peg'), names.index('pin'), names.index('table')
SOCK = {names.index(f'socket-{k}') for k in range(1, 5)} | {PIN}
LEFT = {i for i, n in enumerate(names) if n and n.startswith('vx300s_left/')}
R2 = names.index('vx300s_right/10_right_gripper_finger')
L1 = names.index('vx300s_left/10_left_gripper_finger')
WALLS = {names.index(f'socket-{k}') for k in range(1, 5)}
RIGHT = {i for i, n in enumerate(names) if n and n.startswith('vx300s_right/')}
FLAGS = ['pin_ordered', 'pin_any', 'peg_wall', 'peg_table', 'socket_table', 'peg_rightarm', 'peg_R2',
         'socket_leftarm', 'socket_L1', 'peg_leftarm', 'socket_rightarm']


def contact_flags():   # identical to eval_insertion.py
    f = np.zeros(len(FLAGS), bool)
    pin_dist = np.nan
    for c in d.contact[:d.ncon]:
        a, b = int(c.geom1), int(c.geom2)
        pair = {a, b}
        if a == PEG and b == PIN:
            f[0] = True
        if pair == {PEG, PIN}:
            f[1] = True
            pin_dist = c.dist if np.isnan(pin_dist) else min(pin_dist, c.dist)
        if PEG in pair and pair & WALLS:
            f[2] = True
        if PEG in pair and TABLE in pair:
            f[3] = True
        if TABLE in pair and pair & SOCK:
            f[4] = True
        if PEG in pair and pair & RIGHT:
            f[5] = True
        if pair == {PEG, R2}:
            f[6] = True
        if pair & SOCK and pair & LEFT:
            f[7] = True
        if pair & WALLS and L1 in pair:
            f[8] = True
        if PEG in pair and pair & LEFT:
            f[9] = True
        if pair & SOCK and pair & RIGHT:
            f[10] = True
    return f, pin_dist


keep = {k: [] for k in ('rewards', 'flags', 'pin_dist', 'qpos', 'actions')}
rows = []
for seed in range(START, STOP):
    peg_pose, sock_pose = sample_insertion_pose(seed)
    actions = ee_rollout(peg_pose, sock_pose)
    env.reset(seed=seed)
    assert np.allclose(d.qpos[16:30], np.concatenate([peg_pose, sock_pose]))
    tr_f, tr_pd, tr_q = np.zeros((T, len(FLAGS)), bool), np.full(T, np.nan), np.zeros((T + 1, m.nq))
    tr_q[0] = d.qpos
    rewards, sock_table_all, left_touch_any, sock_zmax, first4 = [], True, False, 0.0, 0
    for t in range(T):
        _, r, term, trunc, info = env.step(actions[t].astype(np.float32))
        rewards.append(int(r))
        tr_f[t], tr_pd[t] = contact_flags()
        tr_q[t + 1] = d.qpos
        pairs = [{int(c.geom1), int(c.geom2)} for c in d.contact[:d.ncon]]
        sock_on_table = any(TABLE in p and p & SOCK for p in pairs)
        if r == 4 and not first4:
            first4 = t + 1
            at4 = dict(socket_on_table=sock_on_table, socket_z_mm=1000 * d.qpos[25],
                       left_touch=any(p & SOCK and p & LEFT for p in pairs))
        left_touch_any |= any(p & SOCK and p & LEFT for p in pairs)
        if t >= 100:   # objects are dropped from z = 50 mm at reset and settle on the table first
            sock_zmax = max(sock_zmax, d.qpos[25])
    rewards = np.array(rewards)
    for k, v in zip(keep, (rewards.astype(np.int8), tr_f, tr_pd, tr_q, actions.astype(np.float32))):
        keep[k].append(v)
    row = dict(seed=seed, z_align=Z_ALIGN, max_reward=int(rewards.max()), success=int((rewards == 4).any()),
               first4=first4, n4=int((rewards == 4).sum()), final_reward=int(rewards[-1]),
               socket_on_table_at_first4=int(at4['socket_on_table']) if first4 else '',
               left_arm_touched_socket_ever=int(left_touch_any),
               socket_max_z_mm=round(1000 * sock_zmax, 2), socket_start_z_mm=round(1000 * sock_pose[2], 1))
    rows.append(row)
    print(row, flush=True)
np.savez_compressed(OUT.replace('.csv', '.npz'), seeds=np.arange(START, STOP), flag_names=np.array(FLAGS),
                    **{k: np.array(v) for k, v in keep.items()})
with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print('success', sum(r['success'] for r in rows), '/', len(rows),
      '| socket on table at first credit', sum(r['socket_on_table_at_first4'] == 1 for r in rows),
      '| left arm ever touched socket', sum(r['left_arm_touched_socket_ever'] for r in rows))
