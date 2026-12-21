"""Dump every test layout the breadth study used and check reset semantics.

For each of the 50 MT1 tasks: rebuild MT1 seeds 8711 (recording, index 0), 8701 and 8702
(the 100 test layouts), reset exactly as breadth/collect.py does, and record rand_vec,
hand/object/goal positions, the study's layout fingerprint and a physical-scene
fingerprint that excludes the goal coordinates. Reads the original records read-only.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
import csv, hashlib, json, pickle, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import metaworld as mw

ROOT = Path(__file__).resolve().parents[3]
REC = ROOT / 'breadth' / 'records'
OUT = Path(__file__).resolve().parents[1] / 'out'


def fp(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def physical(e):
    m, d = e.model, e.data
    return fp(np.r_[d.qpos, d.qvel, m.body_pos.ravel(), m.body_quat.ravel(), m.geom_pos.ravel(), m.geom_size.ravel()])


def task_rows(name):
    warnings.simplefilter('ignore')
    with (REC / (name + '.csv')).open() as f:
        rec = list(csv.DictReader(f))
    live = {(int(r['seed']), int(r['index'])): r for r in rec if r['mode'] == 'live'}
    rep = {(int(r['seed']), int(r['index'])): r for r in rec if r['mode'] == 'replay'}
    rows = []
    seed_ignored = None
    for seed in (8711, 8701, 8702):
        bench = mw.MT1(name, seed=seed)
        e = bench.train_classes[name]()
        tasks = bench.train_tasks[:1] if seed == 8711 else bench.train_tasks
        for i, task in enumerate(tasks):
            e.set_task(task)
            obs, _ = e.reset(seed=seed * 100 + i)
            layout = fp(np.r_[obs, e.data.qpos, e.data.qvel])
            phys = physical(e)
            if seed == 8701 and i == 0:
                # Same task, three different reset seeds: does anything change?
                o2, _ = e.reset(seed=1)
                l2 = fp(np.r_[o2, e.data.qpos, e.data.qvel])
                o3, _ = e.reset()
                l3 = fp(np.r_[o3, e.data.qpos, e.data.qvel])
                seed_ignored = int(layout == l2 == l3)
                obs, _ = e.reset(seed=seed * 100 + i)
                assert fp(np.r_[obs, e.data.qpos, e.data.qvel]) == layout
            rv = pickle.loads(task.data)['rand_vec']
            assert np.array_equal(rv, e._last_rand_vec)
            tp = np.asarray(e._target_pos, dtype=float).ravel()
            r = dict(task=name, seed=seed, index=i,
                     rand_vec=json.dumps([float(x) for x in rv]),
                     hand=json.dumps([float(x) for x in obs[0:3]]),
                     obj1=json.dumps([float(x) for x in obs[4:7]]),
                     obj2=json.dumps([float(x) for x in obs[11:14]]),
                     goal_obs=json.dumps([float(x) for x in obs[-3:]]),
                     target_pos=json.dumps([float(x) for x in tp[:3]]),
                     layout=layout, physical=phys)
            if seed == 8711:
                with np.load(REC / (name + '.npz')) as z:
                    r['matches_record'] = int(str(z['source']) == layout)
                r['live_any'] = r['replay_any'] = r['replay_first'] = r['replay_last_hit'] = ''
            else:
                L, R = live[(seed, i)], rep[(seed, i)]
                r['matches_record'] = int(L['layout'] == layout == R['layout'])
                r['live_any'] = int(L['any_hit'])
                r['replay_any'] = int(R['any_hit'])
                r['replay_first'] = int(R['first'])
                r['replay_last_hit'] = int(R['last_hit'])
            rows.append(r)
        e.close()
    for r in rows:
        r['seed_ignored'] = seed_ignored
    return rows


if __name__ == '__main__':
    names = sorted(mw.MT1.ENV_NAMES)
    assert len(names) == 50
    out = []
    with ProcessPoolExecutor(4) as pool:
        for rows in pool.map(task_rows, names):
            out.extend(rows)
            print(rows[0]['task'], 'match', sum(r['matches_record'] for r in rows), '/', len(rows),
                  'seed_ignored', rows[0]['seed_ignored'], flush=True)
    OUT.mkdir(exist_ok=True)
    with (OUT / 'layouts.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
