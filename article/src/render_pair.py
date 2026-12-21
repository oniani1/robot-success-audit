"""Render the opening pair (fit 0, MT1 seed 9017, layout 12) for both learned controllers, stock stepping and materials.

A = network trained on the built-in expert's demonstrations (learning/script-0.npz).
B = network trained on our edited demonstrations (learning/center-0.npz).
One PNG per env step per controller, plus a CSV of reward, success flag and ball height. Run with the project venv:
    .venv/Scripts/python.exe -B x-article-v2/src/render_pair.py
"""
import csv
import sys
from pathlib import Path

import metaworld
import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'learning'))
from model import load_policy  # noqa: E402

OUT = Path('<data>/render/pair')
NAME, SEED, LAYOUT, FIT = 'basketball-v3', 9017, 12, 0


def run(label):
    act = load_policy(label, FIT)
    bench = metaworld.MT1(NAME, seed=SEED)
    env = bench.train_classes[NAME]()
    env.set_task(bench.train_tasks[LAYOUT])
    obs, _ = env.reset(seed=SEED + LAYOUT)
    hoop = env.data.body('hooplink').xpos.copy()
    env.model.vis.global_.offwidth = max(960, env.model.vis.global_.offwidth)
    env.model.vis.global_.offheight = max(1080, env.model.vis.global_.offheight)
    renderer = mujoco.Renderer(env.model, height=1080, width=960)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(env.model, cam)
    cam.lookat[:] = hoop + np.array([0.0, -0.03, 0.02])
    cam.distance, cam.azimuth, cam.elevation = 0.62, 135.0, -10.0
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    out = OUT / label
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    def snap(step, reward, success):
        renderer.update_scene(env.data, cam, scene_option=opt)
        Image.fromarray(renderer.render()).save(out / f'{step:04d}.png')
        rows.append(dict(step=step, reward=round(float(reward), 4), success=int(success),
                         ball_z_mm=round(1000 * float(env.data.body('bsktball').xpos[2]), 2)))

    snap(0, 0.0, False)
    for t in range(500):
        obs, r, _, _, info = env.step(act(obs, t))
        snap(t + 1, r, info['success'])
    env.close()
    with (out / 'trace.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = [r['success'] for r in rows]
    print(label, 'first success', s.index(1) if 1 in s else None, 'return', round(sum(r['reward'] for r in rows), 2))


if __name__ == '__main__':
    for label in ('script', 'center'):
        run(label)
