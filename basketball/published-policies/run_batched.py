"""Same protocol as run_tdmpc2.py, with N environments stepped in lockstep and planned in one batch.

Each environment instance plays `rounds` episodes in sequence, so from the second round on the stale
frame-stack at reset comes from the previous episode, as in TD-MPC2's evaluate.py. Layouts are drawn
up front from numpy's global stream seeded with --seed, one v2 reset draw per episode.

python -I run_batched.py --ckpt 1 2 3 --n-envs 50 --rounds 2 --steps 250 --tag main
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

import batched_plan  # noqa: E402
import v2shim  # noqa: E402
from run_tdmpc2 import CKPTS, RUNS, TDMPC2, episode_summary, make_cfg, set_seed  # noqa: E402


class Episode:
    def __init__(self, env, vec):
        env._last_rand_vec, env._freeze_rand_vec = vec, True
        obs, _ = env.reset()
        env._freeze_rand_vec = False
        self.env, self.vec = env, vec
        self.hoop = env.data.body('hooplink').xpos.copy()
        self.rec = dict(success=[], agent_step=[], touch=[], reward=[], grip=[], ball_obs=[obs[4:7].copy()],
                        obs=[obs.copy()], actions=[])
        self.obs = obs.astype(np.float32)
        self.step(np.zeros(4), 0)

    def step(self, a, t):
        o, r, _, _, info = self.env.step(a.copy())
        f = v2shim.pad_forces(self.env)
        rec = self.rec
        rec['success'].append(bool(info['success']))
        rec['agent_step'].append(t)
        rec['touch'].append(f[0] > 0 and f[1] > 0)
        rec['reward'].append(float(r))
        rec['grip'].append(float(o[3]))
        rec['ball_obs'].append(o[4:7].copy())
        rec['obs'].append(o.copy())
        rec['actions'].append(np.asarray(a, dtype=np.float32))
        return o

    def agent_step(self, a, t):
        for _ in range(2):
            o = self.step(a, t)
        self.obs = o.astype(np.float32)

    def finish(self, horizons):
        self.rec['ticks'] = list(self.env.ticks)
        self.rec['warnings'] = getattr(self.env, 'sim_warnings', 0)
        assert len(self.rec['ticks']) == 5 * len(self.rec['success'])
        return episode_summary(self.rec, self.hoop[:2], horizons)


def main(args):
    for ckpt in args.ckpt:
        run_one(args, ckpt)


def run_one(args, ckpt):
    torch.set_num_threads(1)
    cfg = make_cfg()
    set_seed(args.seed)
    if args.env == 'v2':
        envs = [v2shim.goal_observable(v2shim.BasketballV2, args.seed, weld=args.weld) for _ in range(args.n_envs)]
    else:
        envs = [v2shim.goal_observable(v2shim.BasketballV3, args.seed) for _ in range(args.n_envs)]
    for env in envs:
        env.model.cam_pos[2] = [0.75, 0.075, 0.7]
        env._freeze_rand_vec = False
        if 2 * args.steps + 1 >= env.max_path_length:
            env.max_path_length = 10 ** 6
    vecs = [v2shim.draw_rand_vec(envs[0]) for _ in range(args.n_envs * args.rounds)]
    agent = TDMPC2(cfg)
    agent.load(torch.load(CKPTS / f'mw-basketball-{ckpt}.pt', map_location='cpu', weights_only=True))
    eval_mode = args.eval_mode == 'mean'
    horizons = sorted({100, args.steps})
    out_dir = RUNS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    weld = args.weld if args.env == 'v2' else 'metaworld-3.1.2'
    stem = f'tdmpc2-s{ckpt}-{args.env}-{weld}-{args.eval_mode}-seed{args.seed}'
    rows, traces = [], {}
    t_start = time.time()
    for r in range(args.rounds):
        eps = [Episode(env, vecs[r * args.n_envs + n]) for n, env in enumerate(envs)]
        prev = None
        for t in range(1, args.steps + 1):
            obs = torch.from_numpy(np.stack([e.obs for e in eps]))
            acts, prev = batched_plan.act(agent, obs, t == 1, eval_mode, prev)
            for e, a in zip(eps, acts.numpy()):
                e.agent_step(a, t)
            if t % 50 == 0:
                print(f'{stem} round {r} step {t} {time.time() - t_start:.0f}s', flush=True)
        for n, e in enumerate(eps):
            k = r * args.n_envs + n
            s = e.finish(horizons)
            rows.append(dict(checkpoint=f'mw-basketball-{ckpt}', env=args.env, weld=weld, eval_mode=args.eval_mode,
                             seed=args.seed, episode=k, round=r, steps=args.steps,
                             rand_vec=np.round(e.vec, 5).tolist(), **s))
            traces[f'ep{k}_obs'] = np.array(e.rec['obs'], np.float32)
            traces[f'ep{k}_ticks'] = np.array(e.rec['ticks'], np.float32)
            traces[f'ep{k}_success'] = np.array(e.rec['success'], bool)
            traces[f'ep{k}_touch'] = np.array(e.rec['touch'], bool)
            traces[f'ep{k}_actions'] = np.array(e.rec['actions'], np.float32)
            traces[f'ep{k}_hoop'] = e.hoop
        h = [row[f'h{max(horizons)}'] for row in rows]
        print(f'{stem} round {r}: final100 {sum(row["h100"]["final"] for row in rows)} any {sum(x["any_agent"] for x in h)} '
              f'passages {sum(x["passages_obs"] for x in h)} of {len(rows)}', flush=True)
    with open(out_dir / f'{stem}.jsonl', 'w') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    np.savez_compressed(out_dir / f'{stem}.npz', **traces)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', type=int, nargs='+', required=True)
    p.add_argument('--env', choices=['v2', 'v3'], default='v2')
    p.add_argument('--weld', choices=list(v2shim.WELDS), default='v3')
    p.add_argument('--eval-mode', choices=['mean', 'sample'], default='mean')
    p.add_argument('--n-envs', type=int, default=50)
    p.add_argument('--rounds', type=int, default=1)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--tag', required=True)
    main(p.parse_args())
