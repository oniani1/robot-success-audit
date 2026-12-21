"""Paired held-out trials. Steps are one-based in logs."""
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from fit import m, d, p, env, reset, locate, rgb, features, examples

layouts = np.random.RandomState(18122026).uniform([0,.4,.05],[.2,.6,.05],(160,3))[:,:2]
train, coef = (np.load(r'<project>/transfer-study/fit.npz')[k] for k in ['train','coef'])
demos = examples()
names = [m.geom(i).name for i in range(m.ngeom)]
box = names.index('red_box')
table = names.index('table')
sides = {i:int(n.startswith('vx300s_right/')) for i,n in enumerate(names) if n.startswith(('vx300s_left/','vx300s_right/'))}
fingers = [names.index('vx300s_'+side+'/10_'+jaw+'_gripper_finger') for side in ['left','right'] for jaw in ['left','right']]
weight = -m.body('box').mass[0]*m.opt.gravity[2]
assert abs(weight-.4905)<1e-10 and m.dof_frictionloss[18]==.01

def predict(uv):
    a = (features(uv)@coef).reshape(2,400,14)
    a[:,:,[6,13]] = np.clip(a[:,:,[6,13]],0,1)
    return a

def plans(uv, nn, shift):
    a,f = predict(uv)
    yield 'original_fit', a
    yield 'frozen_fit', f
    yield 'original_copy', demos[0,nn]
    yield 'frozen_copy', demos[1,nn]
    b,c = predict(uv+shift)
    yield 'original_shift', b
    yield 'frozen_shift', c
    release = f.copy()
    release[300:,13] = np.interp(np.arange(300,400),[300,320],[.07,.95])
    yield 'open_donor', release
    pull = f.copy()
    pull[300:,:7] = f[239:139:-1,:7]
    yield 'pull_receiver', pull

def rollout(xy, actions, stock=False, capture=None):
    reset(xy)
    assert np.isfinite(actions).all() and actions.shape==(400,14)
    assert np.all((actions[:,[6,13]]>=0)&(actions[:,[6,13]]<=1))
    scores, contacts, heights = [], [], []
    force = np.zeros((500,3))
    torque = np.empty(6)
    residual = np.zeros(500)
    step = p.step

    def inspect(n):
        assert n==10
        for k in range(10):
            mj.mj_step2(m,d)
            j = (t-351)*10+k
            for idx,c in enumerate(d.contact):
                if c.geom1==box or c.geom2==box:
                    mj.mj_contactForce(m,d,idx,torque)
                    z = c.frame.reshape(3,3)[:,2]@torque[:3]
                    if c.geom1==box:
                        force[j,sides.get(c.geom2,2)] -= z
                    else:
                        force[j,sides.get(c.geom1,2)] += z
            # Besides contacts the free joint has a bounded friction-loss constraint.
            residual[j] = d.qfrc_constraint[18]-force[j].sum()
            mj.mj_step1(m,d)

    lo,hi = m.actuator_ctrlrange.T
    saturated = 0
    for t,action in enumerate(actions,1):
        if t==351 and not stock:
            p.step = inspect
        scores.append(env.step(action).reward)
        saturated += int(((d.ctrl<lo)|(d.ctrl>hi)).any())
        heights.append(d.qpos[18])
        g = {i if j==box else j for i,j in zip(d.contact.geom1,d.contact.geom2) if i==box or j==box}
        contacts.append([*(v in g for v in fingers), any(sides.get(v)==0 for v in g),
                         any(sides.get(v)==1 for v in g),table in g])
        if capture:
            capture(t,scores[-1],contacts[-1],heights[-1])
    p.step = step
    assert not d.warning.number.any() and abs(d.time-8)<1e-9
    assert abs(residual).max()<.0100001
    l1,l2,r1,r2,left,right,surface = np.array(contacts).T
    scores = np.array(scores)
    win = scores==4
    assert np.array_equal(win,l1 & ~surface)
    high = np.array(heights)>.10
    pickup = high & r1 & r2 & ~left & ~surface
    solo = high & l1 & l2 & ~right & ~surface & np.maximum.accumulate(pickup)
    changes = np.diff(np.r_[0,solo,0])
    longest = (np.flatnonzero(changes==-1)-np.flatnonzero(changes==1)).max(initial=0)
    row = dict(peak=scores.max(), final=scores[-1], first4=win.argmax()+1 if win.any() else 0,
               n4=win.sum(), n4_right=(win & right).sum(), n4_released=(win & ~right).sum(),
               n_left_second=l2.sum(), pickup=int(pickup.any()), longest_solo=longest, transfer=int(longest>=25),
               end_l1=int(l1[-1]), end_l2=int(l2[-1]), end_r1=int(r1[-1]), end_r2=int(r2[-1]),
               end_table=int(surface[-1]), z_m=heights[-1], saturations=saturated,
               tail4=win[-50:].sum(), tail_r12=(r1&r2)[-50:].sum(),tail_left=left[-50:].sum())
    if not stock:
        for side,F in zip(['left','right','other'],force.T):
            row.update({side+'_N':F.mean(),side+'_min_N':F.min(),side+'_max_N':F.max()})
        row.update(residual_max_N=abs(residual).max())
    return row

def paired(i):
    xy = layouts[i]
    reset(xy)
    uv = locate(rgb())
    shift = [(3,0),(-3,0),(0,3),(0,-3)][i%4]
    nn = np.linalg.norm(train[:,2:]-uv,axis=1).argmin()
    info = dict(layout=i,x_m=xy[0],y_m=xy[1],u_px=uv[0],v_px=uv[1],nearest=nn,
                min_mm=1000*np.linalg.norm(train[:,:2]-xy,axis=1).min())
    rows = []
    for label,a in plans(uv,nn,shift):
        dx,dy = shift if label.endswith('shift') else (0,0)
        rows.append(dict(case=label,**info,du_px=dx,dv_px=dy,**rollout(xy,a)))
    return rows

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool, open('trials.csv','w',newline='') as out:
        for i,rows in enumerate(pool.map(paired,range(len(layouts)))):
            if i==0:
                writer = csv.DictWriter(out,rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            out.flush()
            if i%20==0:
                print(i,[(r['case'], r['final'],round(r['right_N'],3)) for r in rows],flush=True)
