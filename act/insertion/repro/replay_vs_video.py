"""Does the replayed final state look like the recorded final frame? (top camera, 640 x 480)

For each demo, render the replayed state after step 499 (qpos[499], what observation frame 499 shows) with
gym-aloha's top camera and compare with frame 499 of the dataset video: IoU of the red (peg + visible pin)
and blue (socket) masks, and centroid offsets. A replay whose final peg/socket masks overlap the recording
closely reproduced the demonstration's ending.

Usage: python -I replay_vs_video.py REPLAY_NPZ FRAMES_LAST_DIR DEMOS_SUMMARY_JSON OUT_JSON
"""
import json
import os
import sys

import mujoco
import numpy as np
from gym_aloha.constants import ASSETS_DIR
from PIL import Image

NPZ, FRAMES, SUMMARY, OUT = sys.argv[1:5]
z = np.load(NPZ)
summ = {e['seed']: e for e in json.load(open(SUMMARY))['episodes']}
model = mujoco.MjModel.from_xml_path(str(ASSETS_DIR / 'bimanual_viperx_insertion.xml'))
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, 480, 640)


def masks(img):
    img = img.astype(int)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return (r > 130) & (g < 90) & (b < 90), (b > 130) & (r < 90) & (g < 90)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def cen(m):
    v, u = np.nonzero(m)
    return np.array([u.mean(), v.mean()]) if len(u) else np.array([np.nan, np.nan])


rows = []
for i, e in enumerate(z['seeds'].tolist()):
    data.qpos[:] = z['qpos'][i][499]
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera='top')
    sim = renderer.render()
    rec = np.array(Image.open(os.path.join(FRAMES, f'ep_{e:03d}.png')).convert('RGB'))
    (rs, bs), (rr, br) = masks(sim), masks(rec)
    rows.append(dict(episode=e, replay_success=bool(summ[e]['success_500']), replay_max_reward=summ[e]['max_reward'],
                     red_iou=round(iou(rs, rr), 3), blue_iou=round(iou(bs, br), 3),
                     red_centroid_offset_px=round(float(np.linalg.norm(cen(rs) - cen(rr))), 2),
                     blue_centroid_offset_px=round(float(np.linalg.norm(cen(bs) - cen(br))), 2),
                     red_px_sim=int(rs.sum()), red_px_rec=int(rr.sum())))
    print(rows[-1], flush=True)
ok = [r for r in rows if r['red_iou'] >= 0.7 and r['blue_iou'] >= 0.7]
out = dict(criterion='ending reproduced = red IoU >= 0.7 and blue IoU >= 0.7 at frame 499',
           reproduced=len(ok), reproduced_success=sum(r['replay_success'] for r in ok),
           not_reproduced=len(rows) - len(ok),
           not_reproduced_success=sum(r['replay_success'] for r in rows if r not in ok), episodes=rows)
json.dump(out, open(OUT, 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'episodes'}, indent=1))
