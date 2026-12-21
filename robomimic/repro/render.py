"""Offscreen MuJoCo renders of robosuite states (plain simulator images)."""
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1600, 1000


class Cam:
    def __init__(self, raw, width=W, height=H):
        m = raw.sim.model._model
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, height)
        self.m = m
        self.d = raw.sim.data._data
        self.r = mujoco.Renderer(m, height, width)

    def shot(self, lookat, distance, azimuth, elevation):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance = distance
        cam.azimuth = azimuth
        cam.elevation = elevation
        self.r.update_scene(self.d, camera=cam)
        return self.r.render().copy()


def label(img, lines, size=30):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("arial.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    y = 14
    for ln in lines:
        box = dr.textbbox((16, y), ln, font=font)
        dr.rectangle([box[0] - 6, box[1] - 4, box[2] + 6, box[3] + 4], fill=(255, 255, 255))
        dr.text((16, y), ln, fill=(0, 0, 0), font=font)
        y = box[3] + 12
    return np.array(im)


def side_by_side(imgs, gap=12):
    h = max(i.shape[0] for i in imgs)
    out = np.full((h, sum(i.shape[1] for i in imgs) + gap * (len(imgs) - 1), 3), 255, np.uint8)
    x = 0
    for i in imgs:
        out[: i.shape[0], x: x + i.shape[1]] = i
        x += i.shape[1] + gap
    return out
