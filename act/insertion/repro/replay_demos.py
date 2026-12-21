"""State-based replay of lerobot/aloha_sim_insertion_human demonstrations in gym-aloha AlohaInsertion-v0.

The dataset stores joint states, actions and top-camera video, but not the peg/socket poses. At reset both
objects sit at z = 0.05 m with identity orientation (sample_insertion_pose), so only their (x, y) are unknown.
1. Calibrate: render gym-aloha's own reset frame for CALIB seeds with known poses, take the red-pixel centroid
   right of the image centre (peg) and the blue-pixel centroid left of it (socket), fit a quadratic map
   pixel -> (x, y) per object; report held-out error.
2. Estimate each demo's initial poses from its first video frame (PNG extracted with ffmpeg), same thresholds.
3. Replay the recorded actions open loop for the whole episode and log the same traces as eval_insertion.py.
   Fidelity: per-step difference between the replayed 14-D joint state and the stored observation.state;
   the gripper channels show whether each gripper closed on an object the same way.

Usage: python -I replay_demos.py DATASET_DIR FRAMES_DIR OUT_PREFIX [EPISODES e.g. 0-49]
"""
import collections
import json
import os
import sys

import gymnasium as gym
import gym_aloha  # noqa: F401
import gym_aloha.env
import numpy as np
import pyarrow.parquet as pq
from gym_aloha.utils import sample_insertion_pose
from PIL import Image
from gym_aloha.tasks import sim as aloha_sim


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

DS, FRAMES, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
rng_eps = sys.argv[4] if len(sys.argv) > 4 else '0-49'
EPS = list(range(int(rng_eps.split('-')[0]), int(rng_eps.split('-')[1]) + 1))
CALIB = range(5000, 5120)

env = gym.make('gym_aloha/AlohaInsertion-v0', obs_type='pixels_agent_pos', render_mode='rgb_array',
               max_episode_steps=10_000, disable_env_checker=True)
physics = env.unwrapped._env.physics
m, d = physics.model.ptr, physics.data.ptr
names = [physics.model.id2name(i, 'geom') for i in range(m.ngeom)]
PEG, PIN, TABLE = names.index('red_peg'), names.index('pin'), names.index('table')
WALLS = {names.index(f'socket-{k}') for k in range(1, 5)}
SOCKET = WALLS | {PIN}
R2 = names.index('vx300s_right/10_right_gripper_finger')
L1 = names.index('vx300s_left/10_left_gripper_finger')
LEFT = {i for i, n in enumerate(names) if n and n.startswith('vx300s_left/')}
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
        if TABLE in pair and pair & SOCKET:
            f[4] = True
        if PEG in pair and pair & RIGHT:
            f[5] = True
        if pair == {PEG, R2}:
            f[6] = True
        if pair & SOCKET and pair & LEFT:
            f[7] = True
        if pair & WALLS and L1 in pair:
            f[8] = True
        if PEG in pair and pair & LEFT:
            f[9] = True
        if pair & SOCKET and pair & RIGHT:
            f[10] = True
    return f, pin_dist


def centroids(img):
    img = img.astype(int)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    red = (r > 130) & (g < 90) & (b < 90)
    blue = (b > 130) & (r < 90) & (g < 90)
    cols = np.arange(img.shape[1])[None, :]
    out = []
    for mask, side in ((red, cols > img.shape[1] // 2), (blue, cols < img.shape[1] // 2)):
        mm = mask & side
        v, u = np.nonzero(mm)
        out.append((u.mean(), v.mean(), int(mm.sum())))
    return out


def design(u, v):
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1)


# --- 1. calibration on gym-aloha's own renders -----------------------------------------------------------
cal = []
for s in CALIB:
    env.reset(seed=s)
    peg, sock = sample_insertion_pose(s)
    img = physics.render(height=480, width=640, camera_id='top')
    (pu, pv, pn), (su, sv, sn) = centroids(img)
    cal.append((pu, pv, su, sv, peg[0], peg[1], sock[0], sock[1], pn, sn))
cal = np.array(cal)
fit, tr, te = {}, slice(0, 90), slice(90, None)
calib_err = {}
for obj, (cu, cv, cx, cy) in (('peg', (0, 1, 4, 5)), ('socket', (2, 3, 6, 7))):
    X = design(cal[:, cu], cal[:, cv])
    coef, *_ = np.linalg.lstsq(X[tr], cal[tr][:, [cx, cy]], rcond=None)
    err = np.linalg.norm(X[te] @ coef - cal[te][:, [cx, cy]], axis=1) * 1000
    coef, *_ = np.linalg.lstsq(X, cal[:, [cx, cy]], rcond=None)   # final fit on all
    fit[obj] = coef
    calib_err[obj] = dict(heldout_n=int(len(err)), median_mm=round(float(np.median(err)), 3),
                          max_mm=round(float(err.max()), 3))
print('calibration held-out error', calib_err, flush=True)

# --- 2. dataset ---------------------------------------------------------------------------------------
tab = pq.read_table([os.path.join(DS, 'data', 'chunk-000', f) for f in sorted(os.listdir(os.path.join(DS, 'data', 'chunk-000')))])
ep_idx = tab.column('episode_index').to_numpy()
fr_idx = tab.column('frame_index').to_numpy()
state = np.stack(tab.column('observation.state').to_numpy(zero_copy_only=False))
action = np.stack(tab.column('action').to_numpy(zero_copy_only=False))

keep = {k: [] for k in ('rewards', 'flags', 'pin_dist', 'qpos', 'actions')}
meta = []
for e in EPS:
    sel = np.flatnonzero(ep_idx == e)
    sel = sel[np.argsort(fr_idx[sel])]
    S, A = state[sel], action[sel]
    img = np.array(Image.open(os.path.join(FRAMES, f'ep_{e:03d}.png')).convert('RGB'))
    (pu, pv, pn), (su, sv, sn) = centroids(img)
    pxy = design(np.array([pu]), np.array([pv])) @ fit['peg']
    sxy = design(np.array([su]), np.array([sv])) @ fit['socket']
    peg_pose = np.array([pxy[0, 0], pxy[0, 1], 0.05, 1, 0, 0, 0])
    sock_pose = np.array([sxy[0, 0], sxy[0, 1], 0.05, 1, 0, 0, 0])
    # place the objects through gym-aloha's own reset path (physics.reset_context() would also zero the arms)
    gym_aloha.env.sample_insertion_pose = lambda seed=None: (peg_pose, sock_pose)
    env.reset(seed=0)
    assert np.allclose(d.qpos[16:30], np.concatenate([peg_pose, sock_pose]))
    T = len(A)
    rewards = np.zeros(T, np.int8)
    flags = np.zeros((T, len(FLAGS)), bool)
    pin_dist = np.full(T, np.nan)
    qpos = np.zeros((T + 1, m.nq))
    qpos[0] = d.qpos
    agent = np.zeros((T + 1, 14))
    agent[0] = env.unwrapped._env.task.get_qpos(physics)
    for t in range(T):
        _, r, *_ = env.step(A[t].astype(np.float32))
        rewards[t] = r
        flags[t], pin_dist[t] = contact_flags()
        qpos[t + 1] = d.qpos
        agent[t + 1] = env.unwrapped._env.task.get_qpos(physics)
    # fidelity: replayed joint state vs stored observation.state (state[t] is observed before action[t])
    diff = np.abs(agent[:T] - S)
    grip = diff[:, [6, 13]]
    meta.append(dict(episode=e, frames=int(T), peg_xy_mm=(1000 * pxy[0]).round(1).tolist(),
                     socket_xy_mm=(1000 * sxy[0]).round(1).tolist(), red_px=pn, blue_px=sn,
                     max_reward=int(rewards.max()), success=bool((rewards == 4).any()),
                     first4=int((rewards == 4).argmax() + 1) if (rewards == 4).any() else 0,
                     arm_joint_max_abs_err_rad=round(float(np.delete(diff, [6, 13], 1).max()), 4),
                     arm_joint_median_abs_err_rad=round(float(np.median(np.delete(diff, [6, 13], 1))), 5),
                     gripper_max_abs_err=round(float(grip.max()), 4),
                     gripper_p99_abs_err=round(float(np.percentile(grip, 99)), 4),
                     gripper_steps_err_gt_0p05=int((grip > 0.05).any(1).sum())))
    print(meta[-1], flush=True)
    for k, v in zip(keep, (rewards, flags, pin_dist, qpos, A)):
        keep[k].append(v)

Tmin = min(len(r) for r in keep['rewards'])
assert all(len(r) == Tmin for r in keep['rewards']), 'episodes differ in length'
np.savez_compressed(f'{OUT}.npz', seeds=np.array(EPS), flag_names=np.array(FLAGS),
                    **{k: np.array(v) for k, v in keep.items()})
json.dump(dict(calibration_heldout_error=calib_err, episodes=meta), open(f'{OUT}_replay_meta.json', 'w'), indent=1)
print('replayed successes', sum(x['success'] for x in meta), '/', len(meta))
