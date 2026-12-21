"""Overhead render of Meta-World plate-slide-side-v3 with every scored target drawn in as a visual-only marker.

The scene is layout 0 of MT1 seed 9017; the cabinet and plate are identical in all 50 layouts (see data/plate_targets.csv).
Markers are added to the render scene only (mjv_initGeom), never to the physics model. Run with the project venv:
    .venv/Scripts/python.exe -B x-article-v2/src/render_plate.py
"""
import csv
from pathlib import Path

import metaworld
import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'x-article-v2' / 'src' / 'renders'


def main():
    targets = [r for r in csv.DictReader((ROOT / 'x-article-v2' / 'data' / 'plate_targets.csv').open())
               if r['task'] == 'plate-slide-side-v3']
    bench = metaworld.MT1('plate-slide-side-v3', seed=9017)
    env = bench.train_classes['plate-slide-side-v3']()
    env.set_task(bench.train_tasks[0])
    env.reset()
    for _ in range(45):  # move the hand up and to the right, out of the shot (unscored, illustration only)
        env.step(np.array([1.0, -0.5, 1.0, -1.0]))
    env.model.vis.global_.offwidth = max(1600, env.model.vis.global_.offwidth)
    env.model.vis.global_.offheight = max(1200, env.model.vis.global_.offheight)
    renderer = mujoco.Renderer(env.model, height=1200, width=1600)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(env.model, cam)
    cab = env.data.body('puck_goal').xpos.copy()
    cam.lookat[:] = np.array([-0.16, 0.60, 0.0])
    cam.distance, cam.azimuth, cam.elevation = 0.58, 90.0, -88.0
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    renderer.update_scene(env.data, cam, scene_option=opt)
    scene = renderer.scene
    eye = np.array(scene.camera[0].pos, dtype=float)
    lift = 0.32  # above the cabinet roof, so markers are not hidden by it
    for r in targets:
        if scene.ngeom >= scene.maxgeom:
            break
        table = np.array([float(r['target_x_mm']) / 1000, float(r['target_y_mm']) / 1000, 0.0])
        # Slide the marker along the camera ray through the table-level target: same pixel, no parallax.
        t = (lift - eye[2]) / (table[2] - eye[2])
        pos = eye + t * (table - eye)
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.0065 * t, 0.001, 0]),
                            pos, np.eye(3).flatten(), np.array([0.07, 0.30, 0.65, 0.95], dtype=np.float32))
        scene.ngeom += 1
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(renderer.render()).save(OUT / 'plate-side-targets.png')
    env.close()
    print('cabinet', cab.round(4), 'targets', len(targets))


if __name__ == '__main__':
    main()
