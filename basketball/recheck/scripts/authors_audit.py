"""Run from basketball-check with the supplied environment."""
import csv
from multiprocessing import Pool
from pathlib import Path

import metaworld
import mujoco as mj
import numpy as np
from metaworld.policies import ENV_POLICY_MAP

NAME = 'basketball-v3'
MODES = ('script', 'retreat', 'release', 'center')


def action(policy, obs, mode, elapsed):
    if not elapsed or mode == 'script':
        return policy.get_action(obs)
    if mode == 'retreat':
        return np.r_[25 * (np.array([0., .55, .38]) - obs[:3]), .6]
    if mode == 'center' and elapsed <= 60:
        return np.r_[12 * (obs[-3:] + [0., 0., .108] - obs[4:7]), .6]
    return np.array([0., 0., 0., -1.])


def instrument(env, samples):
    m, d = env.model, env.data
    ball, left, right = [m.geom(g).id for g in ('objGeom', 'leftpad_geom', 'rightpad_geom')]
    assert m.opt.integrator == mj.mjtIntegrator.mjINT_EULER
    assert m.opt.timestep == .0025 and env.frame_skip == 5
    assert m.geom_size[ball, 0] == .03
    caps = np.flatnonzero((m.geom_bodyid == m.body('hooplink').id) &
                          (m.geom_type == mj.mjtGeom.mjGEOM_CAPSULE))
    assert len(caps) == 8 and np.all(m.geom_size[caps, 0] == .01)
    axes = d.geom_xmat[caps].reshape(-1, 3, 3)[:, :, 2]
    centers = d.geom_xpos[caps] - d.body('hooplink').xpos + [0, 0, .001]
    # Bound the whole finite axis by its projection onto the outward radial direction.
    radii = np.linalg.norm(centers[:, :2], axis=1)
    slope = (axes[:, :2]*centers[:, :2]).sum(axis=1) / radii
    assert np.min(radii - abs(slope)*m.geom_size[caps, 1]) >= .044 - 1e-12
    assert np.max(abs(centers[:, 2]) + abs(axes[:, 2])*m.geom_size[caps, 1]) < .001
    rim_ids = set(caps)
    wrench = np.empty(6)

    def sample():
        L = R = 0.
        rim_contact = other_contact = False
        depth = 0.
        for i, c in enumerate(d.contact):
            if c.geom1 != ball and c.geom2 != ball:
                continue
            other = c.geom1 + c.geom2 - ball
            if other in rim_ids:
                rim_contact = True
                depth = max(depth, -c.dist)
            else:
                other_contact = True
            if other in (left, right) and c.efc_address >= 0:
                mj.mj_contactForce(m, d, i, wrench)
                if other == left:
                    L += wrench[0]
                else:
                    R += wrench[0]
        samples.append((*d.geom_xpos[ball], L, R, rim_contact or other_contact, other_contact, depth))

    def observe(ctrl, n_frames):
        d.ctrl[:] = ctrl
        for _ in range(n_frames):
            # Euler leaves geometry and solved forces at the pre-integration state.
            mj.mj_step(m, d)
            sample()
        mj.mj_rnePostConstraint(m, d)

    env._step_mujoco_simulation = observe
    return sample


def downward(xyz, z):
    for i in np.flatnonzero((xyz[:-1, 2] > z) & (xyz[1:, 2] <= z)):
        a, b = xyz[i:i+2]
        f = (z - a[2]) / (b[2] - a[2])
        yield i, f, a + f * (b - a)


def passage(rel, data, rewards, flags):
    # Relative to the capsule midplane, 1 mm below hooplink.
    z = rel[:, 2]
    result = dict(down=0, nearest_mm=np.inf, through=0, clean=0)
    for i, f, point in downward(rel, 0.):
        radius = np.linalg.norm(point[:2])
        result['down'] += 1
        result['nearest_mm'] = min(result['nearest_mm'], radius * 1000)
        above = np.flatnonzero(z[:i+1] > .041)
        below = np.flatnonzero(z[i+1:] < -.041)
        if not (above.size and below.size and radius < .034):
            continue
        a, b = above[-1], i + 1 + below[0]
        if not (np.all(np.diff(z[i:b+1]) < 0) and not data[i:b+1, 6].any()):
            continue
        peak = np.linalg.norm(rel[a:b+1, :2], axis=1).max()
        clean = peak < .004 and not data[a:b+1, 5].any() and np.all(np.diff(z[a:b+1]) < 0)
        result.update(through=1, clean=int(clean), enter=a, cross=i+f, exit=b,
                      peak_mm=peak*1000, cross_step=i//5+1, cross_reward=rewards[i//5],
                      cross_success=int(flags[i//5]), rim_overlap_mm=1000*max(data[a:b+1, 7]),
                      free_from_cross=int(not data[i:b+1, 5].any()))
    return result


def episode(env, task, seed, idx, mode):
    env.set_task(task)
    obs, _ = env.reset(seed=seed + idx)
    policy = ENV_POLICY_MAP[NAME]()
    rim = env.data.body('hooplink').xpos.copy()
    assert rim[2] == .25 and np.array_equal(rim, obs[-3:])
    samples, states, rewards, flags, touches = [], [obs[4:7]], [], [], []
    sample = instrument(env, samples)
    first = 0
    total = 0.
    for t in range(1, 501):
        act = action(policy, obs, mode, t-first if first else 0)
        obs, r, done, trunc, info = env.step(np.clip(act, -1., 1.))
        assert not done and trunc == (t == 500)
        states.append(obs[4:7])
        rewards.append(r)
        flags.append(bool(info['success']))
        touches.append(bool(env.touching_object(env.model.geom('objGeom').id)))
        total += r
        if not first and flags[-1]:
            first = t
    sample()
    del env._step_mujoco_simulation
    data = np.array(samples)
    assert data.shape == (2501, 8)
    assert np.array_equal(data[::5, :3], states)
    rel = data[:, :3] - rim
    passed = np.array(flags)
    ten = np.array(rewards) == 10
    held = data[:, 3:5].min(axis=1) > 0
    assert np.array_equal(passed, ten)
    assert np.array_equal(held[5::5], touches)
    near = min((np.linalg.norm(pt[:2] - rim[:2]) for _, _, pt in
                downward(np.array(states), rim[2])), default=np.inf)
    pilot = dict(mode=mode, seed=seed, task=idx, steps=t, first=first,
                 first_height=rel[first*5, 2] if first else '',
                 first_xy=np.linalg.norm(rel[first*5, :2]) if first else '',
                 first_held=touches[first-1] if first else '', passes=passed.sum(),
                 held_passes=(passed & touches).sum(), tens=ten.sum(), total=total,
                 crossing=near <= .08, nearest_down_xy=near,
                 final_xy=np.linalg.norm(rel[-1, :2]), final_height=rel[-1, 2],
                 final_held=touches[-1], final_pass=int(flags[-1]))
    rel[:, 2] += .001
    full = ten & held[:-1].reshape(-1, 5).all(axis=1) & held[5::5]
    edges = np.flatnonzero(np.diff(np.r_[False, full, False]))
    longest = max(edges[1::2] - edges[::2], default=0)
    extra = dict(full_tens=full.sum(), longest=longest,
                 first_full=int(full[first-1]) if first else 0,
                 min_ten_mm=min(rel[5::5, 2][ten]*1000, default=''),
                 **passage(rel, data, rewards, flags))
    if seed == 42 and idx == 0:
        with open(mode + '.csv', 'w', newline='') as file:
            out = csv.writer(file)
            out.writerow(['tick','dx_mm','dy_mm','dz_mm','left_N','right_N','contact',
                          'nonrim_contact','rim_overlap_mm','reward','success'])
            for k, row in enumerate(data):
                endpoint = k and k%5 == 0
                out.writerow([k, *np.round(rel[k]*1000, 6), *row[3:5].round(6), int(row[5]),
                              int(row[6]), round(row[7]*1000,6), rewards[k//5-1] if endpoint else '',
                              int(flags[k//5-1]) if endpoint else ''])
    return pilot, extra


def run(pair):
    seed, mode = pair
    bench = metaworld.MT1(NAME, seed=seed)
    env = bench.train_classes[NAME]()
    if mode != 'center':
        with Path(f'../{mode}-{seed}.csv').open() as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == len(bench.train_tasks) == 50
    results = []
    for idx, task in enumerate(bench.train_tasks):
        pilot, extra = episode(env, task, seed, idx, mode)
        if mode != 'center':
            diff = {k:(v, rows[idx][k]) for k,v in pilot.items() if str(v) != rows[idx][k]}
            assert not diff, (seed, mode, idx, diff)
        results.append({**pilot, **extra})
    env.close()
    print(seed, mode, 'done', flush=True)
    return results


if __name__ == '__main__':
    with Pool(8) as pool:
        batches = pool.map(run, [(s,m) for s in (42, 2026) for m in MODES])
    rows = sum(batches, [])
    for mode in MODES:
        group = [r for r in rows if r['mode'] == mode]
        print(mode, {k:sum(int(r[k]) for r in group) for k in
                     ('first_full','final_pass','tens','full_tens','through','clean')},
              'median longest', np.median([r['longest'] for r in group]))
    assert all(not r['through'] for r in rows if r['mode'] in ('script','retreat'))
    assert all(r['clean'] == bool(r['first']) for r in rows if r['mode'] == 'center')
    with open('episodes.csv', 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
