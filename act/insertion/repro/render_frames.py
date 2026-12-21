"""Re-render saved rollout states and compose key-moment panels (PNG, 1600 px wide).

The saved qpos of every control step is written back into gym-aloha's insertion model and rendered, so each
panel shows the exact simulated state. Close-up panels use a free camera in front of the socket with two
display-only edits, stated on the figure: socket walls drawn 22% opaque and the pin drawn yellow (it is red,
like the peg, in the benchmark). Contact points are drawn as small markers. Top-camera panels are unedited.

Usage: python -I render_frames.py SUMMARY_JSON OUT_PNG LABEL:SEED[:STEP,STEP,...] ... -- file1.npz file2.npz ...
Default steps: first credit, first credit + 25 (0.5 s), last step.
"""
import json
import os
import sys

import mujoco
import numpy as np
from gym_aloha.constants import ASSETS_DIR
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from insertion_geometry import geometry  # noqa: E402

SUMMARY, OUT = sys.argv[1], sys.argv[2]
sep = sys.argv.index('--')
requests, files = sys.argv[3:sep], sys.argv[sep + 1:]
W, H = 800, 600
FONT = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 24)
SMALL = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 19)

eps = {e['seed']: e for e in json.load(open(SUMMARY))['episodes']}
parts = [np.load(f) for f in files]
Q = {int(s): p['qpos'][i] for p in parts for i, s in enumerate(p['seeds'])}
Rw = {int(s): p['rewards'][i] for p in parts for i, s in enumerate(p['seeds'])}
FL = {int(s): p['flags'][i] for p in parts for i, s in enumerate(p['seeds'])}
names = [str(x) for x in parts[0]['flag_names']]

model = mujoco.MjModel.from_xml_path(str(ASSETS_DIR / 'bimanual_viperx_insertion.xml'))
model.vis.global_.offwidth, model.vis.global_.offheight = 1600, 1200
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, H, W)
gid = {model.geom(i).name: i for i in range(model.ngeom)}
plain_rgba = model.geom_rgba.copy()
xray_rgba = model.geom_rgba.copy()
for k in range(1, 5):
    xray_rgba[gid[f'socket-{k}'], 3] = 0.22
xray_rgba[gid['pin']] = [1.0, 0.85, 0.0, 1.0]
opt = mujoco.MjvOption()
opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
model.vis.scale.contactwidth, model.vis.scale.contactheight = 0.006, 0.002


def depth_mm(q):
    return geometry(q[None])[0][0] * 1000


def render(q, closeup):
    data.qpos[:] = q
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    if closeup:
        model.geom_rgba[:] = xray_rgba
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = 0.5 * (q[23:26] + q[16:19])        # between socket and peg centres
        cam.distance, cam.azimuth, cam.elevation = 0.36, 90.0, -35.0
        renderer.update_scene(data, camera=cam, scene_option=opt)
    else:
        model.geom_rgba[:] = plain_rgba
        renderer.update_scene(data, camera='top')
    img = renderer.render().copy()
    model.geom_rgba[:] = plain_rgba
    return Image.fromarray(img)


def caption(img, lines, small=None):
    dr = ImageDraw.Draw(img)
    y = 8
    for ln in lines:
        dr.rectangle([6, y - 2, 12 + dr.textlength(ln, font=FONT), y + 28], fill=(255, 255, 255))
        dr.text((10, y), ln, fill=(0, 0, 0), font=FONT)
        y += 32
    if small:
        dr.rectangle([6, H - 30, 12 + dr.textlength(small, font=SMALL), H - 4], fill=(255, 255, 255))
        dr.text((10, H - 28), small, fill=(60, 60, 60), font=SMALL)
    return img


rows = []
for req in requests:
    label, seed, *rest = req.split(':')
    seed = int(seed)
    e = eps[seed]
    t1 = e['first4_step']
    steps = [int(s) for s in rest[0].split(',')] if rest else [t1, min(t1 + 25, len(Rw[seed])), len(Rw[seed])]
    panels = []
    for j, st in enumerate(steps):
        q = Q[seed][st]                      # state after control step `st` (qpos[0] = reset state)
        r = int(Rw[seed][st - 1])
        f = FL[seed][st - 1]
        pin = bool(f[names.index('pin_any')])
        dep = depth_mm(q)
        tag = 'first credit' if st == t1 else f'+{(st - t1) * 0.02:.2f} s' if st > t1 else f'{(st - t1) * 0.02:.2f} s'
        img = render(q, closeup=True)
        lines = [f'{label}  seed {seed}', f'step {st} ({tag})  reward {r}',
                 f'deepest peg corner {dep:.1f} mm in (pin face at 20)  pin contact {"yes" if pin else "no"}']
        panels.append(caption(img, lines, 'close-up; socket drawn 22% opaque, pin drawn yellow (display only)'))
    panels.append(caption(render(Q[seed][steps[0]], closeup=False), [f'top camera (the policy input view), step {steps[0]}'],
                          'unedited render of the same state'))
    rows.append(panels)
# each requested episode becomes a 2 x 2 block (1600 x 1200 px); blocks are stacked vertically
sheet = Image.new('RGB', (2 * W, 2 * H * len(rows)), (255, 255, 255))
for i, r in enumerate(rows):
    for j, p in enumerate(r[:4]):
        sheet.paste(p, ((j % 2) * W, (2 * i + j // 2) * H))
sheet.save(OUT)
print('wrote', OUT, sheet.size)
