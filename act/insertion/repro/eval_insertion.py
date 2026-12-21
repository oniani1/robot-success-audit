"""Run LeRobot's published ACT insertion checkpoint in gym-aloha AlohaInsertion-v0 for the full episode.

gym-aloha sets terminated=True at the first reward 4 and LeRobot's eval stops there. This script ignores
`terminated` so the steps after first credit are observed. Observation preprocessing and action selection
go through LeRobot's own functions, as in lerobot/scripts/eval.py rollout(), without a vector env
(gymnasium 0.29 SyncVectorEnv auto-resets a terminated sub-env, which would hide everything after credit).

Usage: python -I eval_insertion.py WEIGHTS_DIR CONFIG_NOTYPE_JSON OUT_PREFIX SEED_START SEED_STOP [TAG]
Writes OUT_PREFIX_<tag>.csv (one row per episode) and OUT_PREFIX_<tag>.npz (per-step traces incl. full qpos,
so any frame can be re-rendered exactly).
"""
import collections
import csv
import os
import sys
import time

import draccus
import gymnasium as gym
import gym_aloha  # noqa: F401  registers gym_aloha/AlohaInsertion-v0
import numpy as np
import torch
from gym_aloha.tasks import sim as aloha_sim
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from safetensors.torch import load_file

WEIGHTS, CFG, OUT, START, STOP = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
TAG = sys.argv[6] if len(sys.argv) > 6 else f'{START}_{STOP}'
STEPS = int(os.environ.get('AUDIT_STEPS', '400'))   # LeRobot AlohaEnv.episode_length = 400
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# LeRobot 0.3.3 PreTrainedConfig.from_pretrained re-opens a NamedTemporaryFile, which Windows forbids.
# Parse the same JSON (minus "type") with draccus directly, as LeRobot does after that step.
with draccus.config_type('json'):
    config = draccus.parse(ACTConfig, CFG, args=[])
policy = ACTPolicy.from_pretrained(WEIGHTS, config=config, strict=True)
ref = load_file(os.path.join(WEIGHTS, 'model.safetensors'))
sd = policy.state_dict()
assert set(ref) == set(sd), 'tensor names differ from the checkpoint file'
assert max(float((sd[k].cpu() - ref[k]).abs().max()) for k in ref) == 0.0, 'loaded values differ from file'
del ref


def top_only(self, physics):
    # gym-aloha also renders 'angle' and 'vis' every step and discards them; skipping those renders leaves
    # physics bit-identical and the 'top' image within renderer noise (audit/act-transfer check_top_only.txt).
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

env = gym.make('gym_aloha/AlohaInsertion-v0', obs_type='pixels_agent_pos', render_mode='rgb_array',
               max_episode_steps=STEPS, disable_env_checker=True)
physics = env.unwrapped._env.physics
m, d = physics.model.ptr, physics.data.ptr
names = [physics.model.id2name(i, 'geom') for i in range(m.ngeom)]
PEG, PIN, TABLE = names.index('red_peg'), names.index('pin'), names.index('table')
WALLS = {names.index(f'socket-{k}') for k in range(1, 5)}
SOCKET = WALLS | {PIN}
R2 = names.index('vx300s_right/10_right_gripper_finger')   # finger the reward checks on the peg
L1 = names.index('vx300s_left/10_left_gripper_finger')     # finger the reward checks on the socket
LEFT = {i for i, n in enumerate(names) if n and n.startswith('vx300s_left/')}
RIGHT = {i for i, n in enumerate(names) if n and n.startswith('vx300s_right/')}
FLAGS = ['pin_ordered', 'pin_any', 'peg_wall', 'peg_table', 'socket_table', 'peg_rightarm', 'peg_R2',
         'socket_leftarm', 'socket_L1', 'peg_leftarm', 'socket_rightarm']


def contact_flags():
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


def run(seed):
    obs, _ = env.reset(seed=seed)
    policy.reset()
    rewards = np.zeros(STEPS, np.int8)
    flags = np.zeros((STEPS, len(FLAGS)), bool)
    pin_dist = np.full(STEPS, np.nan)
    qpos = np.zeros((STEPS + 1, m.nq))
    qpos[0] = d.qpos
    actions = np.zeros((STEPS, 14), np.float32)
    first_terminated = 0
    truncated = False
    for t in range(STEPS):
        batch = {'pixels': {k: v[None] for k, v in obs['pixels'].items()}, 'agent_pos': obs['agent_pos'][None]}
        batch = {k: v.to('cuda') for k, v in preprocess_observation(batch).items()}
        with torch.inference_mode():
            action = policy.select_action(batch).to('cpu').numpy()
        actions[t] = action[0]
        obs, reward, terminated, truncated, info = env.step(action[0])
        if terminated and not first_terminated:
            first_terminated = t + 1
        rewards[t] = reward
        flags[t], pin_dist[t] = contact_flags()
        qpos[t + 1] = d.qpos
    assert truncated, f'TimeLimit should truncate at step {STEPS}'
    assert not d.warning.number.any()
    return rewards, flags, pin_dist, qpos, actions, first_terminated


def main():
    seeds = list(range(START, STOP))
    keep = {k: [] for k in ('rewards', 'flags', 'pin_dist', 'qpos', 'actions')}
    with open(f'{OUT}_{TAG}.csv', 'w', newline='') as f:
        w = None
        for seed in seeds:
            t0 = time.time()
            res = run(seed)
            for k, v in zip(keep, res[:5]):
                keep[k].append(v)
            rewards, flags, term = res[0], res[1], res[5]
            win = rewards == 4
            row = dict(seed=seed, max_reward=int(rewards.max()), success=int(win.any()),
                       first4=int(win.argmax() + 1) if win.any() else 0, terminated_step=term,
                       n4=int(win.sum()), final_reward=int(rewards[-1]),
                       pin_any_steps=int(flags[:, 1].sum()),
                       pin_unordered_only=int((flags[:, 1] & ~flags[:, 0]).sum()),
                       end_peg_table=int(flags[-1, 3]), end_socket_table=int(flags[-1, 4]),
                       end_peg_rightarm=int(flags[-1, 5]), end_socket_leftarm=int(flags[-1, 7]),
                       secs=round(time.time() - t0, 2))
            if w is None:
                w = csv.DictWriter(f, row.keys())
                w.writeheader()
            w.writerow(row)
            f.flush()
            print(row, flush=True)
            # checkpoint traces as we go so a crash loses at most one episode
            np.savez_compressed(f'{OUT}_{TAG}.npz', seeds=np.array(seeds[:len(keep['rewards'])]),
                                flag_names=np.array(FLAGS), **{k: np.array(v) for k, v in keep.items()})


if __name__ == '__main__':
    main()
