"""Check that skipping gym-aloha's 'angle'/'vis' renders leaves the 'top' observation and physics bit-identical."""
import collections
import gymnasium as gym
import gym_aloha  # noqa: F401
import numpy as np
from gym_aloha.tasks import sim as aloha_sim

orig = aloha_sim.BimanualViperXTask.get_observation

def top_only(self, physics):
    obs = collections.OrderedDict()
    obs['qpos'] = self.get_qpos(physics); obs['qvel'] = self.get_qvel(physics); obs['env_state'] = self.get_env_state(physics)
    obs['images'] = {'top': physics.render(height=480, width=640, camera_id='top')}
    return obs

def run(patch):
    aloha_sim.BimanualViperXTask.get_observation = top_only if patch else orig
    env = gym.make('gym_aloha/AlohaTransferCube-v0', obs_type='pixels_agent_pos', max_episode_steps=400, disable_env_checker=True)
    obs, _ = env.reset(seed=1001)
    rng = np.random.RandomState(0)
    tops, qpos = [obs['pixels']['top'].copy()], []
    base = obs['agent_pos'].copy()
    for t in range(60):
        a = base + rng.normal(0, 0.05, 14)
        a[[6, 13]] = rng.uniform(0, 1, 2)
        obs, r, *_ = env.step(a.astype(np.float32))
        tops.append(obs['pixels']['top'].copy())
        qpos.append(env.unwrapped._env.physics.data.qpos.copy())
    env.close()
    return np.array(tops), np.array(qpos)

a_img, a_q = run(False)
b_img, b_q = run(True)
d = (a_img.astype(int) - b_img.astype(int))
per = [(i, int((d[i] != 0).any(-1).sum()), int(np.abs(d[i]).max())) for i in range(len(d))]
print("top images identical:", np.array_equal(a_img, b_img), " qpos identical:", np.array_equal(a_q, b_q))
print("frames differing:", sum(p[1] > 0 for p in per), "of", len(per), " max |diff|:", int(np.abs(d).max()), " max pixels differing in a frame:", max(p[1] for p in per))
print("per frame (idx, n_pixels, max):", [p for p in per if p[1]][:12])
c_img, c_q = run(False)
e = (a_img.astype(int) - c_img.astype(int))
print("unpatched run twice -> identical:", np.array_equal(a_img, c_img), " frames differing:", int(sum((e[i] != 0).any() for i in range(len(e)))), " max |diff|:", int(np.abs(e).max()))
d2 = (b_img.astype(int) - run(True)[0].astype(int))
print("patched run twice -> identical:", not d2.any(), " frames differing:", int(sum((d2[i] != 0).any() for i in range(len(d2)))))
