"""Fit native 400 x 14 action chunks from a reset camera frame."""
import hashlib
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys

import mujoco as mj
import numpy as np

cache = Path(r'<project>/aloha/.cache').resolve()
src = cache / 'act-source'
git = ['git', '--no-optional-locks', '-C', str(src)]
assert subprocess.check_output(git+['rev-parse','HEAD'], text=True).strip() == '742c753c0d4a5d87076c8f69e5628c79a8cc5488'
assert not subprocess.check_output(git+['status','--porcelain','--untracked-files=no'])
assert (mj.__version__, version('dm-control'), np.__version__) == ('2.3.7','1.0.14','1.26.4')
sys.path.insert(0, str(src))
code = (src / 'sim_env.py').read_text()
for unused in ['import matplotlib.pyplot as plt', 'import IPython', 'e = IPython.embed']:
    code = code.replace(unused, '')
act = dict(__name__='sim_env')
exec(compile(code, str(src/'sim_env.py'), 'exec'), act)
act['BimanualViperXTask'].get_observation = lambda self, physics: {}
env = act['make_sim_env']('sim_transfer_cube_scripted')
p = env.physics
m, d = p.model.ptr, p.data.ptr
assert p.legacy_step and m.opt.integrator == 0 and m.opt.timestep == .002
assert env.control_timestep() == .02

def reset(xy):
    act['BOX_POSE'][0] = [*xy, .05, 1, 0, 0, 0]
    env.reset()

def rgb():
    return p.render(height=480, width=640, camera_id='top')

def locate(im):
    r, g, b = im.transpose(2,0,1)
    v, u = np.where((r > 130) & (g < 90) & (b < 90))
    assert 150 <= u.size <= 500
    return np.array([u.mean(), v.mean()])

def examples():
    path = cache / 'data.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == 'b9969433a93c67d031b5e224b817a886b84b99220c90d402da14c78510fc6b8b'
    a = np.load(path)['a']
    assert a.shape == (50,400,14)
    f = a.copy()
    f[:,220:,13] = 0
    f[:,:,4] += np.interp(np.arange(400), [180,220,295,320], [0,.14,.14,0])
    f[:,:,[6,13]] = np.clip(f[:,:,[6,13]], .07, .95)
    f[:,240:] = f[:,239:240]
    return np.stack([a,f])

def features(uv):
    x,y = ((uv - [360,280])/40).T
    return np.stack([x**i * y**(k-i) for k in range(4) for i in range(k+1)], axis=-1)

def fit():
    labels = examples()
    fk = mj.MjData(m)
    train = []
    for a in labels[0]:
        fk.qpos[8:14] = a[140,7:13]
        mj.mj_forward(m, fk)
        xy = fk.site('cali_right_site1').xpos[:2]
        reset(xy)
        train.append([*xy, *locate(rgb())])
    train = np.array(train)
    X = features(train[:,2:])
    Y = labels.transpose(1,0,2,3).reshape(50,-1)
    coef, _, rank, _ = np.linalg.lstsq(X, Y, rcond=None)
    assert rank == 10
    np.savez('fit.npz', train=train, coef=coef)
    print('train ranges',train.min(0),train.max(0))
    err = (X@coef-Y)/(1-np.diag(X@np.linalg.pinv(X)))[:,None]
    e = np.abs(err.reshape(labels.shape[1],2,400,14)[:,0,:,7:13])
    print('leave-one-out right arm MAE rad', e.mean(), 'max', e.max())
    print('at pickup', e[:,140,:].mean(0), e[:,140,:].max(0))

if __name__ == '__main__':
    fit()
