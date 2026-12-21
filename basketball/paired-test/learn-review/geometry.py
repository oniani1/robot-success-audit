"""Reconstruct the vicinity of each observed descent on separate MuJoCo data."""
from replay import CACHE, KEYS, NAME, ProcessPoolExecutor, metaworld, mj, np, predict, weights
import csv


def inspect_crossing(env, net, o, trace, j):
    m, d = env.model, env.data
    ball = m.geom("objGeom").id
    ids = np.flatnonzero((m.geom_bodyid == m.body("hooplink").id) &
                         (m.geom_type == mj.mjtGeom.mjGEOM_CAPSULE))
    origin = d.geom_xpos[ids].mean(0)
    assert np.allclose(origin, o[-3:] - [0,0,.001], atol=1e-14, rtol=0)
    assert m.opt.integrator == mj.mjtIntegrator.mjINT_EULER
    assert np.all(m.geom_size[ids,0] == .01) and np.all(m.geom_contype[ids] & m.geom_conaffinity[ball])
    axis = d.geom_xmat[ids].reshape(-1,3,3)[:,:,2]
    centers = d.geom_xpos[ids].copy()
    half = m.geom_size[ids,1]
    shadow = mj.MjData(m)
    spec = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(m, spec))
    samples = []
    above = np.flatnonzero(trace[:j+1,2] > .290)
    below = np.flatnonzero(trace[j+1:,2] < .208)
    start = int(above[-1]) if above.size else 0
    stop = min(j + 2 + int(below[0]), 500) if below.size else 500
    for t in range(stop):
        if t >= start:
            mj.mj_getState(m, d, state, spec)
        o, *_ = env.step(predict(net, o, t))
        assert np.array_equal(o[4:7], trace[t+1,:3])
        if t < start:
            continue
        mj.mj_setState(m, shadow, state, spec)
        shadow.ctrl[:] = d.ctrl
        shadow.mocap_pos[:] = d.mocap_pos
        shadow.mocap_quat[:] = d.mocap_quat
        for _ in range(5):
            mj.mj_step(m, shadow)
            # Euler's derived geometry and contacts refer to the tick just integrated.
            others = [c.geom1+c.geom2-ball for c in shadow.contact if ball in (c.geom1,c.geom2)]
            samples.append([*shadow.geom_xpos[ball], bool(others), any(g not in ids for g in others)])
        assert np.array_equal(shadow.qpos, d.qpos) and np.array_equal(shadow.qvel, d.qvel)
    s = np.array(samples)
    assert np.array_equal(s[::5,:3], trace[start:stop,:3])
    p = s[:,:3]
    z = p[:,2] - .249
    i, = np.flatnonzero((z[:-1] > 0) & (z[1:] <= 0))
    assert start + i//5 == j
    hit = p[i] + z[i] / (z[i]-z[i+1]) * (p[i+1]-p[i])
    radius = np.linalg.norm((hit-origin)[:2])
    result = dict(tick=start*5+i+1, radius_mm=radius*1000, through=0, clean=0,
                  free=0, gap_mm='', plane_gap_mm='', peak_mm='')
    if radius >= .034:
        return result
    a = np.flatnonzero(z[:i+1] > .041)[-1]
    b = i+1 + np.flatnonzero(z[i+1:] < -.041)[0]
    displacement = np.vstack((p[a:b+1],hit))[:,None,:] - centers
    along = np.clip((displacement * axis).sum(2), -half, half)
    gap = np.linalg.norm(displacement - along[:,:,None]*axis, axis=2).min(1) - .04
    peak = np.linalg.norm((p[a:b+1]-origin)[:,:2],axis=1).max()
    through = not s[i:b+1,4].any() and (np.diff(z[i:b+1]) < 0).all()
    free = not s[a:b+1,3].any() and (np.diff(z[a:b+1]) < 0).all()
    result.update(through=int(through), clean=int(free and peak < .004), free=int(free),
                  gap_mm=1000*gap[:-1].min(), plane_gap_mm=1000*gap[-1], peak_mm=peak*1000)
    return result


def check(key):
    label, fit, seed = key
    with np.load(CACHE / f"{label}-{fit}-{seed}.npz") as f:
        traces = f["traces"]
    z = traces[:,:,2]
    rows, steps = np.nonzero((z[:,:-1] > .249) & (z[:,1:] <= .249))
    if not len(rows):
        return []
    bench = metaworld.MT1(NAME, seed=seed)
    env = bench.train_classes[NAME]()
    net = weights(label,fit)
    out = []
    for i, j in zip(rows,steps):
        env.set_task(bench.train_tasks[i])
        o, _ = env.reset(seed=seed+int(i))
        out.append(dict(source=label, fit=fit, seed=seed, task=i,
                        **inspect_crossing(env, net, o, traces[i], j)))
    env.close()
    print(key, len(out), flush=True)
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        results = [r for group in pool.map(check, KEYS) for r in group]
    with open("descents.csv","w",newline="") as f:
        writer = csv.DictWriter(f, results[0])
        writer.writeheader()
        writer.writerows(results)

