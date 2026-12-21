"""Render one episode of a released TD-MPC2 mw-basketball checkpoint, unmodified, under TD-MPC2's conventions.

Reuses the audit's runner setup (audit/published-policies/run_tdmpc2.py): v2 scene shim on MuJoCo 3.3, reset,
one discarded zero-action step, action repeat 2, deterministic (mean) actions. Stock scene materials and lights;
only the free camera is placed by hand. Writes PNG frames (one per env step) plus a CSV of what the scorer saw.

Run with <data>\\envs\\tdmpc2\\Scripts\\python.exe -I render_tdmpc2.py --ckpt 1 --episode 0
"""
import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[1] / 'audit' / 'published-policies'
sys.path.append(str(AUDIT))
import run_tdmpc2 as R  # noqa: E402  (adds the TD-MPC2 source to sys.path)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402


def main(args):
    torch.set_num_threads(1)
    cfg = R.make_cfg()
    R.set_seed(args.seed)
    env = R.v2shim.goal_observable(R.v2shim.BasketballV2, args.seed, weld='v3')
    env.model.cam_pos[2] = [0.75, 0.075, 0.7]
    env._freeze_rand_vec = False
    env.max_path_length = 10 ** 6
    agent = R.TDMPC2(cfg)
    agent.load(torch.load(R.CKPTS / f'mw-basketball-{args.ckpt}.pt', map_location='cpu', weights_only=True))

    for _ in range(args.episode + 1):  # advance the layout stream exactly as run_tdmpc2 does
        vec = R.v2shim.draw_rand_vec(env)
    env._last_rand_vec, env._freeze_rand_vec = vec, True
    obs, _ = env.reset()
    env._freeze_rand_vec = False
    hoop = env.data.body('hooplink').xpos.copy()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Offscreen buffer size is a rendering setting only; physics is untouched.
    env.model.vis.global_.offwidth = max(args.width, env.model.vis.global_.offwidth)
    env.model.vis.global_.offheight = max(args.height, env.model.vis.global_.offheight)
    renderer = mujoco.Renderer(env.model, height=args.height, width=args.width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(env.model, cam)
    cam.lookat[:] = hoop + np.array([0.0, -0.02, 0.06])
    cam.distance, cam.azimuth, cam.elevation = args.distance, args.azimuth, args.elevation
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0  # hide debug site markers (goal/hand sites); geometry and materials unchanged

    rows = []
    ball_body = env.model.body('bsktball').id

    keep = set(args.keep) if args.keep else None

    def snap(step, agent_step, reward, success, grip):
        if keep is None or step in keep:
            renderer.update_scene(env.data, cam, scene_option=opt)
            Image.fromarray(renderer.render()).save(out / f'{step:04d}.png')
        ball = env.data.xpos[ball_body]
        rows.append(dict(env_step=step, agent_step=agent_step, reward=round(float(reward), 4), success=int(success),
                         both_pads=int(grip), ball_x=round(float(ball[0]), 5), ball_y=round(float(ball[1]), 5),
                         ball_z=round(float(ball[2]), 5)))

    snap(0, 0, 0.0, False, False)
    o, r, _, _, info = env.step(np.zeros(4))
    f = R.v2shim.pad_forces(env)
    snap(1, 0, r, info['success'], f[0] > 0 and f[1] > 0)
    obs = o.astype(np.float32)
    step = 1
    for t in range(1, args.decisions + 1):
        a = agent.act(torch.from_numpy(obs), t0=t == 1, eval_mode=True).numpy()
        for _ in range(2):
            o, r, _, _, info = env.step(a.copy())
            step += 1
            f = R.v2shim.pad_forces(env)
            snap(step, t, r, info['success'], f[0] > 0 and f[1] > 0)
        obs = o.astype(np.float32)
    with open(out / 'trace.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = np.array([r_['success'] for r_ in rows])
    print('hoop', hoop.round(4), 'first success env step', int(np.argmax(s)) if s.any() else None,
          'success steps', int(s.sum()), 'of', len(s), 'final success', int(s[-1]),
          'min ball z after first success', min(r_['ball_z'] for r_ in rows[int(np.argmax(s)):]) if s.any() else None)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', type=int, default=1)
    p.add_argument('--episode', type=int, default=0)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--decisions', type=int, default=250)
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--distance', type=float, default=0.62)
    p.add_argument('--azimuth', type=float, default=135.0)
    p.add_argument('--elevation', type=float, default=-12.0)
    p.add_argument('--keep', type=int, nargs='*', help='save only these env-step frames')
    p.add_argument('--out', default=str(Path(r'<data>\render\tdmpc2')))
    main(p.parse_args())
