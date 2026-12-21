"""Render evidence frames (real MuJoCo renders, agentview or a fixed free camera).

usage: figures.py OUTDIR which   (which = spatial_overlap | book | fixture)
"""
import os
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_shim as L  # noqa: E402
from render_util import render  # noqa: E402

outdir, which = sys.argv[1], sys.argv[2]
W, H = 1600, 1200


def label(img, text):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("arial.ttf", 40)
    except OSError:
        font = ImageFont.load_default()
    dr.rectangle([0, 0, W, 64], fill=(0, 0, 0))
    dr.text((16, 10), text, fill=(255, 255, 255), font=font)
    return np.asarray(im)


def side_by_side(imgs, path):
    Image.fromarray(np.concatenate(imgs, axis=1)).save(path)
    print("wrote", path, np.concatenate(imgs, axis=1).shape)


def env_for(suite, idx):
    t = L.suite_tasks(suite)[idx]
    env = L.ControlEnv(bddl_file_name=t["bddl"], has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    return t, env, env.env, L.load_init_states(t["init"])


if which == "spatial_overlap":
    t, env, E, inits = env_for("libero_spatial", 8)
    init, seed = 33, 100000 * 0 + 1000 * 8 + 33
    np.random.seed(seed)
    env.reset()
    env.set_init_state(inits[init])
    bowl = E.sim.data.body_xpos[E.obj_body_id["akita_black_bowl_1"]].copy()
    cam = dict(lookat=bowl + np.array([0.0, 0.0, -0.03]), distance=0.75, azimuth=180.0, elevation=-55.0)
    a = label(render(E, width=W, height=H, cam_override=cam), f"LIBERO-Spatial task 8, init {init}: stored state (t=0)")
    p0 = bowl.copy()
    for k in range(10):
        env.step(L.DUMMY_OPENVLA)
    p1 = E.sim.data.body_xpos[E.obj_body_id["akita_black_bowl_1"]].copy()
    b = label(render(E, width=W, height=H, cam_override=cam),
              f"after 10 hold-still steps: target bowl moved {1000 * np.linalg.norm((p1 - p0)[:2]):.0f} mm")
    side_by_side([a, b], os.path.join(outdir, "fig1_spatial8_init33_bowl_plate_overlap.png"))
    env.close()

elif which == "book":
    t, env, E, inits = env_for("libero_10", 5)
    init, seed = 28, 100000 * 3 + 1000 * 5 + 28
    np.random.seed(seed)
    env.reset()
    env.set_init_state(inits[init])
    frames = []
    for k in range(1, 13):
        env.step(L.DUMMY_OPENVLA)
        if k in (10, 11, 12):
            bk = E.sim.data.body_xpos[E.obj_body_id["black_book_1"]]
            frames.append(label(render(E, "agentview", W, H),
                                f"MuJoCo {mujoco.__version__} step {k}: book at ({bk[0]:.2f}, {bk[1]:.2f}, {bk[2]:.2f}) m"))
    side_by_side(frames, os.path.join(outdir, f"fig2_libero10_task5_init28_mujoco{mujoco.__version__}.png"))
    env.close()

elif which == "fixture":
    t, env, E, inits = env_for("libero_spatial", 9)
    imgs = []
    for seed in (0, 7):
        np.random.seed(seed)
        env.reset()
        env.set_init_state(inits[0])
        for k in range(10):
            env.step(L.DUMMY_OPENVLA)
        cab = E.sim.data.body_xpos[E.obj_body_id["wooden_cabinet_1"]].copy()
        bowl = E.sim.data.body_xpos[E.obj_body_id["akita_black_bowl_1"]].copy()
        rel = 1000 * (bowl - cab)
        cam = dict(lookat=np.array([0.03, -0.26, 1.05]), distance=0.55, azimuth=180.0, elevation=-89.0)
        imgs.append(label(render(E, width=W, height=H, cam_override=cam),
                          f"same init state 0, reset seed {seed}: bowl-cabinet offset ({rel[0]:.0f}, {rel[1]:.0f}) mm"))
    side_by_side(imgs, os.path.join(outdir, "fig3_spatial9_init0_two_seeds_top_view.png"))
    env.close()
