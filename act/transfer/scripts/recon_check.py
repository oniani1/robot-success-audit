"""Compare the study's estimated training starts with the cube visible in the dataset's own first frames.

Inputs (read-only): transfer-study/fit.npz (train: est x, est y, rendered u, rendered v) and
first frames of each episode decoded from lerobot/aloha_sim_transfer_cube_scripted@c5467ba top video.
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image

fit_npz, frames_dir = Path(sys.argv[1]), Path(sys.argv[2])
train = np.load(fit_npz)['train']          # (50, 4): x_m, y_m, u_px, v_px
uv_ds = []
for ep in range(50):
    im = np.asarray(Image.open(frames_dir / f'ep_{ep+1:02d}.png').convert('RGB')).astype(int)
    r, g, b = im.transpose(2, 0, 1)
    v, u = np.where((r > 130) & (g < 90) & (b < 90))
    uv_ds.append([u.mean(), v.mean(), u.size])
uv_ds = np.array(uv_ds)
print('dataset red pixel counts min/median/max', uv_ds[:, 2].min(), np.median(uv_ds[:, 2]), uv_ds[:, 2].max())
duv = uv_ds[:, :2] - train[:, 2:]
print('pixel offset dataset - rendered-at-estimate: mean', duv.mean(0).round(3), 'std', duv.std(0).round(3),
      'max |.|', np.abs(duv).max(0).round(3))
# Affine map from rendered centroid to estimated xy (exact pairs from the study's own renders).
X = np.c_[train[:, 2:], np.ones(50)]
A, res, *_ = np.linalg.lstsq(X, train[:, :2], rcond=None)
pred = X @ A
print('affine uv->xy fit residual on study renders (mm): max', 1000 * np.abs(pred - train[:, :2]).max())
xy_true = np.c_[uv_ds[:, :2], np.ones(50)] @ A
err = 1000 * (train[:, :2] - xy_true)        # estimate minus image-implied true position, mm
dist = np.linalg.norm(err, axis=1)
print('estimated minus image-implied start (mm): mean dx,dy', err.mean(0).round(2), 'sd', err.std(0).round(2))
print('euclidean error mm: min/median/mean/max', dist.min().round(2), np.median(dist).round(2), dist.mean().round(2), dist.max().round(2))
print('mm per px (|dxy/du|, |dxy/dv|)', (1000 * np.abs(A[:2])).round(3).tolist())
np.savetxt(sys.argv[3], np.c_[np.arange(50), train, uv_ds[:, :2], xy_true, err, dist],
           delimiter=',', fmt='%.6f',
           header='episode,est_x_m,est_y_m,render_u_px,render_v_px,dataset_u_px,dataset_v_px,img_x_m,img_y_m,err_x_mm,err_y_mm,err_mm',
           comments='')
