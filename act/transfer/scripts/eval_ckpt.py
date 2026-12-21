"""Run a published LeRobot ACT checkpoint in gym-aloha AlohaTransferCube-v0 for the full 400 steps.

Termination at the first reward 4 (gym-aloha's `terminated`) is ignored so we can see what happens after
credit. Observation preprocessing and action selection go through LeRobot's own functions, as in
lerobot/scripts/eval.py rollout(), but without a vector env (gymnasium 0.29 SyncVectorEnv auto-resets a
terminated sub-env, which would end the episode at first success).

Usage: python -I eval_ckpt.py CKPT_DIR OUT_PREFIX SEED_START SEED_STOP [WORKER_TAG]
Writes OUT_PREFIX_<tag>.csv (one row per episode) and OUT_PREFIX_<tag>.npz (per-step traces).
"""
import csv
import sys
import time

import collections
import os

import draccus
import gymnasium as gym
import gym_aloha  # noqa: F401  registers gym_aloha/AlohaTransferCube-v0
import mujoco
from gym_aloha.tasks import sim as aloha_sim
import numpy as np
import torch
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

CKPT, OUT, START, STOP = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
TAG = sys.argv[5] if len(sys.argv) > 5 else f'{START}_{STOP}'
STEPS = 400
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# PreTrainedConfig.from_pretrained re-opens a NamedTemporaryFile, which Windows forbids (PermissionError).
# Parse the same JSON (minus "type") with draccus directly, exactly as LeRobot does after that step.
with draccus.config_type('json'):
    config = draccus.parse(ACTConfig, os.path.join(CKPT, 'config_notype.json'), args=[])
policy = ACTPolicy.from_pretrained(CKPT, config=config, strict=True)


def top_only(self, physics):
    # gym-aloha also renders 'angle' and 'vis' every step and then discards them; skipping those two renders
    # leaves physics and the 'top' image the policy sees unchanged (checked against an unpatched run).
    obs = collections.OrderedDict()
    obs['qpos'] = self.get_qpos(physics)
    obs['qvel'] = self.get_qvel(physics)
    obs['env_state'] = self.get_env_state(physics)
    obs['images'] = {'top': physics.render(height=480, width=640, camera_id='top')}
    return obs


if os.environ.get('AUDIT_TOP_ONLY') == '1':
    aloha_sim.BimanualViperXTask.get_observation = top_only
policy.to('cuda')
policy.eval()

env = gym.make('gym_aloha/AlohaTransferCube-v0', obs_type='pixels_agent_pos', render_mode='rgb_array',
               max_episode_steps=STEPS, disable_env_checker=True)
physics = env.unwrapped._env.physics
m, d = physics.model.ptr, physics.data.ptr
names = [physics.model.id2name(i, 'geom') for i in range(m.ngeom)]
CUBE, TABLE = names.index('red_box'), names.index('table')
L1 = names.index('vx300s_left/10_left_gripper_finger')     # the rewarded finger
L2 = names.index('vx300s_left/10_right_gripper_finger')
R1 = names.index('vx300s_right/10_left_gripper_finger')
R2 = names.index('vx300s_right/10_right_gripper_finger')
LEFT = {i for i, n in enumerate(names) if n and n.startswith('vx300s_left/')}
RIGHT = {i for i, n in enumerate(names) if n and n.startswith('vx300s_right/')}
CUBE_Z = m.jnt_qposadr[m.body_jntadr[m.geom_bodyid[CUBE]]] + 2
scratch = mujoco.MjData(m)
wrench = np.zeros(6)


def cube_partners():
    out = set()
    for c in d.contact[:d.ncon]:
        if c.geom1 == CUBE:
            out.add(int(c.geom2))
        elif c.geom2 == CUBE:
            out.add(int(c.geom1))
    return out


def vertical_support():
    """Upward contact force on the cube from left arm, right arm, table/other, solved at the current state."""
    scratch.qpos[:], scratch.qvel[:], scratch.ctrl[:] = d.qpos, d.qvel, d.ctrl
    scratch.act[:], scratch.qacc_warmstart[:], scratch.time = d.act, d.qacc_warmstart, d.time
    mujoco.mj_forward(m, scratch)
    f = np.zeros(3)
    for i in range(scratch.ncon):
        c = scratch.contact[i]
        if CUBE not in (c.geom1, c.geom2):
            continue
        mujoco.mj_contactForce(m, scratch, i, wrench)
        z = c.frame.reshape(3, 3)[:, 2] @ wrench[:3]   # force on geom2 from geom1, world z
        other, sign = (c.geom2, -1.0) if c.geom1 == CUBE else (c.geom1, 1.0)
        f[0 if other in LEFT else 1 if other in RIGHT else 2] += sign * z
    return f


def run(seed):
    obs, _ = env.reset(seed=seed)
    policy.reset()
    rewards = np.zeros(STEPS, np.int8)
    flags = np.zeros((STEPS, 7), bool)      # L1, L2, any left, R1, R2, any right, table
    xyz = np.zeros((STEPS, 3))
    support = np.full((STEPS, 3), np.nan)
    actions = np.zeros((STEPS, 14), np.float32)
    first_terminated = 0
    for t in range(STEPS):
        batch = {'pixels': {k: v[None] for k, v in obs['pixels'].items()}, 'agent_pos': obs['agent_pos'][None]}
        batch = {k: v.to('cuda') for k, v in preprocess_observation(batch).items()}
        with torch.inference_mode():
            action = policy.select_action(batch).to('cpu').numpy()
        actions[t] = action[0]
        obs, reward, terminated, truncated, info = env.step(action[0])
        if terminated and not first_terminated:
            first_terminated = t + 1
        g = cube_partners()
        rewards[t] = reward
        flags[t] = [L1 in g, L2 in g, bool(g & LEFT), R1 in g, R2 in g, bool(g & RIGHT), TABLE in g]
        xyz[t] = d.qpos[CUBE_Z - 2:CUBE_Z + 1]
        if t >= STEPS - 50 or (rewards[t] == 4 and not (rewards[:t] == 4).any()):
            support[t] = vertical_support()
    assert truncated, 'TimeLimit should truncate at step 400'
    assert not d.warning.number.any()
    return rewards, flags, xyz, support, actions, first_terminated


def main():
    seeds = list(range(START, STOP))
    keep = {k: [] for k in ('rewards', 'flags', 'xyz', 'support', 'actions')}
    with open(f'{OUT}_{TAG}.csv', 'w', newline='') as f:
        w = None
        for seed in seeds:
            t0 = time.time()
            rewards, flags, xyz, support, actions, term = run(seed)
            for k, v in zip(keep, (rewards, flags, xyz, support, actions)):
                keep[k].append(v)
            win = rewards == 4
            row = dict(seed=seed, max_reward=int(rewards.max()), success=int(win.any()),
                       first4=int(win.argmax() + 1) if win.any() else 0, terminated_step=term,
                       n4=int(win.sum()), final_reward=int(rewards[-1]), end_z_m=float(xyz[-1, 2]),
                       end_L1=int(flags[-1, 0]), end_L2=int(flags[-1, 1]), end_left=int(flags[-1, 2]),
                       end_R1=int(flags[-1, 3]), end_R2=int(flags[-1, 4]), end_right=int(flags[-1, 5]),
                       end_table=int(flags[-1, 6]), sum_reward_to_first4=int(rewards[:(win.argmax() + 1) if win.any() else STEPS].sum()),
                       secs=round(time.time() - t0, 2))
            if w is None:
                w = csv.DictWriter(f, row.keys())
                w.writeheader()
            w.writerow(row)
            f.flush()
            print(row, flush=True)
    np.savez_compressed(f'{OUT}_{TAG}.npz', seeds=np.array(seeds), **{k: np.array(v) for k, v in keep.items()})


if __name__ == '__main__':
    main()
