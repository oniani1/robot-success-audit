"""Roll out the released TD-MPC2 mw-basketball checkpoints under TD-MPC2's own Meta-World conventions.

Agent: tdmpc2 commit 58a95e4 (the release the checkpoints shipped with), weights loaded with
weights_only=True. Environment wrapper: tdmpc2/envs/metaworld.py at that commit (reset, then one
discarded zero-action step; action repeat 2; info from the second sub-step; float32 obs), Timeout(100),
TensorWrapper. Episodes run past step 100 only for the no-termination variant; the agent has no clock,
so the first 100 steps of a longer rollout are the standard protocol.

Run with the venv at <data>\\envs\\tdmpc2:  python -I run_tdmpc2.py --ckpt 1 --tag main
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
HERE = Path(__file__).resolve().parent
TDMPC2_SRC = Path(r'<data>\downloads\tdmpc2\release-58a95e4\tdmpc2')
CKPTS = Path(r'<data>\downloads\tdmpc2\ckpt')
RUNS = Path(r'<data>\runs')
sys.path.append(str(HERE))
sys.path.append(str(TDMPC2_SRC))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import v2shim  # noqa: E402
from common import MODEL_SIZE  # noqa: E402
from common.seed import set_seed  # noqa: E402
from tdmpc2 import TDMPC2  # noqa: E402


def make_cfg():
    """common/parser.py parse_cfg() for task=mw-basketball, model_size=5, without hydra."""
    cfg = OmegaConf.load(TDMPC2_SRC / 'config.yaml')
    cfg.task = 'mw-basketball'
    cfg.model_size = 5
    for k, v in MODEL_SIZE[5].items():
        cfg[k] = v
    cfg.bin_size = (cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)
    cfg.multitask = False
    cfg.task_dim = 0
    cfg.tasks = [cfg.task]
    cfg.obs_shape = {'state': [39]}
    cfg.action_dim = 4
    cfg.episode_length = 100
    cfg.seed_steps = 1000
    return cfg


def episode_summary(rec, hoop_xy, horizons):
    succ = np.array(rec['success'], bool)      # per env step, index 0 = discarded zero-action step
    agent = np.array(rec['agent_step'])         # 0 for the zero step, else 1..T
    touch = np.array(rec['touch'], bool)
    obs_ball = np.array(rec['ball_obs'])        # reset obs, then one row per env step
    out = dict(ball_start=obs_ball[0].round(4).tolist(), hoop_xy=np.round(hoop_xy, 4).tolist(),
               sim_warnings=rec['warnings'])
    for h in horizons:
        k = agent <= h
        last_of_agent = np.r_[agent[1:] != agent[:-1], True] & (agent > 0) & k
        s_agent = succ[last_of_agent]           # what TD-MPC2's wrapper reports
        t_agent = agent[last_of_agent]
        first_env = int(np.flatnonzero(succ & k)[0]) if (succ & k).any() else -1
        first_agent = int(t_agent[s_agent][0]) if s_agent.any() else 0
        ticks = np.vstack([obs_ball[:1], np.array(rec['ticks'][:5 * int(k.sum())])])
        env_trace = obs_ball[:int(k.sum()) + 1]
        runs = np.diff(np.flatnonzero(np.diff(np.r_[0, s_agent.astype(int), 0])))[::2]
        p_obs = v2shim.passages(env_trace, hoop_xy)
        p_tick = v2shim.passages(ticks, hoop_xy) if len(ticks) else []
        out[f'h{h}'] = dict(
            final=int(s_agent[-1]), any_agent=int(s_agent.any()), any_env=int((succ & k).any()),
            first_agent=first_agent, zone_agent_steps=int(s_agent.sum()), zone_env_steps=int((succ & k).sum()),
            longest_zone_run=int(runs.max()) if len(runs) else 0,
            grip_first_env=int(touch[first_env]) if first_env >= 0 else -1,
            grip_first_agent=int(touch[np.flatnonzero(last_of_agent)[t_agent == first_agent][0]]) if first_agent else -1,
            grip_in_zone=float(touch[succ & k].mean()) if (succ & k).any() else -1.0,
            passages_obs=len(p_obs), passages_tick=len(p_tick),
            passages_tick_10mm_monotone=len(v2shim.passages(ticks, hoop_xy, 0.010, monotone=True)) if len(ticks) else 0,
            first_passage_agent=int(agent[p_obs[0]['exit'] - 1]) if p_obs else 0,
            down_crossings_any=v2shim.down_crossings(env_trace),
            final_ball=env_trace[-1].round(4).tolist(), final_touch=int(touch[k][-1]),
            min_z_after_first=float(env_trace[first_env:, 2].min()) if first_env >= 0 else -1.0,
            max_grip_open_after_first=float(np.array(rec['grip'])[first_env:int(k.sum())].max()) if first_env >= 0 else -1.0,
            grip_at_first=float(rec['grip'][first_env]) if first_env >= 0 else -1.0,
            total_reward=float(np.sum(np.array(rec['reward'])[1:][agent[1:] <= h])),
        )
    return out


def run(args):
    torch.set_num_threads(1)
    cfg = make_cfg()
    set_seed(args.seed)
    if args.env == 'v2':
        env = v2shim.goal_observable(v2shim.BasketballV2, args.seed, weld=args.weld)
    else:
        env = v2shim.goal_observable(v2shim.BasketballV3, args.seed)
    env.model.cam_pos[2] = [0.75, 0.075, 0.7]
    env._freeze_rand_vec = False
    if 2 * args.steps + 1 >= env.max_path_length:
        env.max_path_length = 10 ** 6
    agent = TDMPC2(cfg)
    state = torch.load(CKPTS / f'mw-basketball-{args.ckpt}.pt', map_location='cpu', weights_only=True)
    agent.load(state)
    eval_mode = args.eval_mode == 'mean'
    out_dir = RUNS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f'tdmpc2-s{args.ckpt}-{args.env}-{args.eval_mode}-seed{args.seed}'
    horizons = sorted({100, args.steps})
    rows, traces = [], {}
    t_start = time.time()
    for ep in range(args.episodes):
        vec = v2shim.draw_rand_vec(env)
        env._last_rand_vec, env._freeze_rand_vec = vec, True
        obs, _ = env.reset()
        env._freeze_rand_vec = False
        hoop_xy = env.data.body('hooplink').xpos[:2].copy()
        rec = dict(success=[], agent_step=[], touch=[], reward=[], grip=[], ball_obs=[obs[4:7].copy()],
                   ticks=None, warnings=0, actions=[], obs=[obs.copy()])

        def log(o, r, info, t, a):
            f = v2shim.pad_forces(env)
            rec['success'].append(bool(info['success']))
            rec['agent_step'].append(t)
            rec['touch'].append(f[0] > 0 and f[1] > 0)
            rec['reward'].append(float(r))
            rec['grip'].append(float(o[3]))
            rec['ball_obs'].append(o[4:7].copy())
            rec['obs'].append(o.copy())
            rec['actions'].append(np.asarray(a, dtype=np.float32))

        o, r, _, _, info = env.step(np.zeros(4))
        log(o, r, info, 0, np.zeros(4))
        obs = obs.astype(np.float32)
        for t in range(1, args.steps + 1):
            a = agent.act(torch.from_numpy(obs), t0=t == 1, eval_mode=eval_mode).numpy()
            for _ in range(2):
                o, r, _, _, info = env.step(a.copy())
                log(o, r, info, t, a)
            obs = o.astype(np.float32)
        rec['ticks'] = list(env.ticks)
        rec['warnings'] = getattr(env, 'sim_warnings', 0)
        assert len(rec['ticks']) == 5 * len(rec['success']), (len(rec['ticks']), len(rec['success']))
        summary = episode_summary(rec, hoop_xy, horizons)
        rows.append(dict(checkpoint=f'mw-basketball-{args.ckpt}', env=args.env, weld=args.weld if args.env == 'v2' else 'metaworld-3.1.2',
                         eval_mode=args.eval_mode, seed=args.seed, episode=ep, steps=args.steps,
                         rand_vec=np.round(vec, 5).tolist(), **summary))
        traces[f'ep{ep}_obs'] = np.array(rec['obs'], np.float32)
        traces[f'ep{ep}_ticks'] = np.array(rec['ticks'], np.float32)
        traces[f'ep{ep}_success'] = np.array(rec['success'], bool)
        traces[f'ep{ep}_touch'] = np.array(rec['touch'], bool)
        traces[f'ep{ep}_actions'] = np.array(rec['actions'], np.float32)
        traces[f'ep{ep}_hoop'] = env.data.body('hooplink').xpos.copy()
        h = summary[f'h{max(horizons)}']
        print(f'{stem} ep{ep} final100={summary["h100"]["final"]} any={h["any_agent"]} pass={h["passages_obs"]}/{h["passages_tick"]} '
              f'zone={h["zone_agent_steps"]} grip1st={h["grip_first_env"]} {time.time() - t_start:.0f}s', flush=True)
    with open(out_dir / f'{stem}.jsonl', 'w') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    np.savez_compressed(out_dir / f'{stem}.npz', **traces)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', type=int, required=True)
    p.add_argument('--env', choices=['v2', 'v3'], default='v2')
    p.add_argument('--weld', choices=list(v2shim.WELDS), default='v3')
    p.add_argument('--eval-mode', choices=['mean', 'sample'], default='mean')
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--tag', required=True)
    run(p.parse_args())
