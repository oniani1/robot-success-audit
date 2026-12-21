"""Evaluate frozen policies without changing reward, horizon or actions based on success."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import csv
import sys
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import metaworld
import numpy as np
from model import DATA, ROOT, SOURCES, load_policy
sys.path.insert(0, str(DATA.parent/'basketball-check'))
from audit import instrument, passage, NAME


def run(key):
    label, fit, seed = key
    act = load_policy(label, fit)
    tasks = metaworld.MT1(NAME, seed=seed)
    env = tasks.train_classes[NAME]()
    results = []
    for i, task in enumerate(tasks.train_tasks):
        env.set_task(task)
        o, _ = env.reset(seed=seed+i)
        rim = env.data.body('hooplink').xpos.copy()
        init = o[4:7].copy()
        ticks = []
        log = instrument(env, ticks)
        flags, rewards = [], []
        for step in range(500):
            a = act(o, step)
            assert env.action_space.contains(a)
            o, r, term, trunc, info = env.step(a)
            assert not term and not env._did_see_sim_exception and trunc == (step == 499)
            rewards.append(float(r))
            flags.append(bool(info['success']))
        log()
        del env._step_mujoco_simulation
        data = np.array(ticks)
        assert data.shape == (2501,8) and np.array_equal(data[-1,:3],o[4:7])
        rel = data[:,:3] - rim + [0.,0.,.001]
        event = passage(rel, data, rewards, flags)
        held = np.all(data[:,3:5]>0,axis=1)
        first = flags.index(True)+1 if any(flags) else 0
        results.append(dict(source=label,fit=fit,seed=seed,task=i,ball_x=init[0],ball_y=init[1],
            goal_x=rim[0],goal_y=rim[1],first=first,success=int(any(flags)),end=int(flags[-1]),
            first_held=int(first>0 and held[5*first]),last_held=int(held[-1]),
            total=sum(rewards),tens=rewards.count(10.),through=event['through'],clean=event['clean'],
            down=event['down'],nearest_mm=event['nearest_mm'],final_z=o[6]))
    env.close()
    print(key,'success / through / clean',*[sum(r[k] for r in results) for k in ('success','through','clean')],flush=True)
    return results


if __name__ == '__main__':
    with ProcessPoolExecutor(6) as pool:
        groups = pool.map(run, product(SOURCES, range(5), (9017,9018)))
        with (ROOT/'evaluation.csv').open('w',newline='') as f:
            for n, group in enumerate(groups):
                if not n:
                    out = csv.DictWriter(f, fieldnames=group[0].keys())
                    out.writeheader()
                out.writerows(group)
                f.flush()
