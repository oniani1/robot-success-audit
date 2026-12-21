"""Offscreen rendering of a LIBERO env with mujoco.Renderer at publication size."""
import mujoco
import numpy as np


def render(E, camera="agentview", width=1600, height=1200, cam_override=None):
    m, d = E.sim.model._model, E.sim.data._data
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, height)
    r = mujoco.Renderer(m, height, width)
    if cam_override is not None:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = cam_override["lookat"]
        cam.distance = cam_override["distance"]
        cam.azimuth = cam_override["azimuth"]
        cam.elevation = cam_override["elevation"]
        r.update_scene(d, camera=cam)
    else:
        r.update_scene(d, camera=camera)
    img = r.render().copy()
    if hasattr(r, "close"):  # mujoco 2.3.7's Renderer has no close()
        r.close()
    return img


def save_png(img, path):
    from PIL import Image
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(path)
