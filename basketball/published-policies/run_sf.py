"""Roll out the Sample Factory APPO basketball-v2 expert from huggingface.co/qgallouedec/basketball-v2.

Checkpoint: best_000030592_15663104_reward_4542.259.pth (run A of that repo, 500-step episodes, goal visible).
Its environment is qgallouedec/Metaworld@2bf884d, whose basketball-v2 env, base env, MuJoCo env and XML are
identical to Farama 04be337a apart from space dtypes, so v2shim.BasketballV2 applies. Wrapper conventions
follow that fork's metaworld.Basketball: set_task (which resets) with a goal-hidden task, then goal made
visible and reset again; actions clipped to [-1, 1]; TimeLimit 500; no termination.
Policy (Sample Factory 2.0.x, config.json @294a607): obs normaliser clipped to +-5, MLP 39-64-64 tanh,
linear action mean, learned log-std; deterministic = mean, otherwise mean + std * N(0, 1).

python -I run_sf.py --mode det --tag sf
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import v2shim  # noqa: E402
from run_tdmpc2 import RUNS, episode_summary  # noqa: E402

CKPT = Path(r'<data>\downloads\sf\best_000030592_15663104_reward_4542.259.pth')


def load_policy():
    def scalar(*args):
        return np._core.multiarray.scalar(*args)
    # The checkpoint pickles best_performance as a numpy 1.x scalar; allow exactly that name.
    scalar.__module__, scalar.__name__, scalar.__qualname__ = 'numpy.core.multiarray', 'scalar', 'scalar'
    torch.serialization.add_safe_globals([scalar, np.dtype, np.dtypes.Float64DType])
    sd = torch.load(CKPT, map_location='cpu', weights_only=True)['model']
    pre = 'obs_normalizer.running_mean_std.running_mean_std.obs.'
    mu, var = sd[pre + 'running_mean'].float(), sd[pre + 'running_var'].float()
    w = {k: v.float() for k, v in sd.items() if not k.startswith(('obs_normalizer', 'returns_normalizer'))}
    std = w['action_parameterization.learned_stddev'].exp()

    @torch.no_grad()
    def policy(obs, deterministic):
        x = ((torch.from_numpy(obs) - mu) / torch.sqrt(var + 1e-5)).clamp(-5.0, 5.0)
        h = torch.tanh(x @ w['encoder.encoders.obs.mlp_head.0.weight'].T + w['encoder.encoders.obs.mlp_head.0.bias'])
        h = torch.tanh(h @ w['encoder.encoders.obs.mlp_head.2.weight'].T + w['encoder.encoders.obs.mlp_head.2.bias'])
        mean = h @ w['action_parameterization.distribution_linear.weight'].T + w['action_parameterization.distribution_linear.bias']
        return (mean if deterministic else mean + std * torch.randn(4)).numpy()
    return policy


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    policy = load_policy()
    env = v2shim.BasketballV2()
    env._set_task_called = True
    env.max_path_length = 500
    vecs = [v2shim.draw_rand_vec(env) for _ in range(args.episodes)]
    rows, traces = [], {}
    stem = f'sf-basketball-v2-runA-{args.mode}-seed{args.seed}'
    out_dir = RUNS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for ep, vec in enumerate(vecs):
        env._last_rand_vec, env._freeze_rand_vec = vec, True
        env._partially_observable = True
        env.reset()
        env._partially_observable = False
        obs, _ = env.reset()
        hoop = env.data.body('hooplink').xpos.copy()
        rec = dict(success=[], agent_step=[], touch=[], reward=[], grip=[], ball_obs=[obs[4:7].copy()],
                   obs=[obs.copy()], actions=[])
        obs = obs.astype(np.float32)
        for t in range(1, args.steps + 1):
            a = np.clip(policy(obs, args.mode == 'det'), -1.0, 1.0)
            o, r, _, _, info = env.step(a)
            f = v2shim.pad_forces(env)
            rec['success'].append(bool(info['success']))
            rec['agent_step'].append(t)
            rec['touch'].append(f[0] > 0 and f[1] > 0)
            rec['reward'].append(float(r))
            rec['grip'].append(float(o[3]))
            rec['ball_obs'].append(o[4:7].copy())
            rec['obs'].append(o.copy())
            rec['actions'].append(a.astype(np.float32))
            obs = o.astype(np.float32)
        rec['ticks'] = list(env.ticks)
        rec['warnings'] = env.sim_warnings
        s = episode_summary(rec, hoop[:2], sorted({100, args.steps}))
        rows.append(dict(checkpoint='qgallouedec/basketball-v2 runA best_000030592', env='v2', weld='v3',
                         eval_mode=args.mode, seed=args.seed, episode=ep, steps=args.steps,
                         rand_vec=np.round(vec, 5).tolist(), **s))
        traces[f'ep{ep}_obs'] = np.array(rec['obs'], np.float32)
        traces[f'ep{ep}_ticks'] = np.array(rec['ticks'], np.float32)
        traces[f'ep{ep}_success'] = np.array(rec['success'], bool)
        traces[f'ep{ep}_touch'] = np.array(rec['touch'], bool)
        traces[f'ep{ep}_actions'] = np.array(rec['actions'], np.float32)
        traces[f'ep{ep}_hoop'] = hoop
        h = s[f'h{args.steps}']
        print(f'{stem} ep{ep} final={h["final"]} any={h["any_agent"]} first={h["first_agent"]} zone={h["zone_agent_steps"]} '
              f'pass={h["passages_obs"]}/{h["passages_tick"]} grip1st={h["grip_first_env"]} ret={h["total_reward"]:.0f} {time.time() - t0:.0f}s', flush=True)
    with open(out_dir / f'{stem}.jsonl', 'w') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    np.savez_compressed(out_dir / f'{stem}.npz', **traces)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['det', 'sample'], default='det')
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--tag', default='sf')
    main(p.parse_args())
