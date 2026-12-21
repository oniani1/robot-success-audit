"""For articulated tasks: where in the object's joint range does the task's own checker say 'success'?

At each of the 100 test layouts, sweep the object joint over its full range (kinematics only,
mj_forward), rebuild the observation and call the env's own evaluate_state. Reports the
success interval in joint units and whether it contains a joint limit (a mechanical stop).
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
import csv, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import metaworld as mw
import mujoco as mj

OUT = Path(__file__).resolve().parents[1] / 'out'
TASKS = ['door-close-v3', 'drawer-close-v3', 'faucet-open-v3', 'faucet-close-v3', 'button-press-wall-v3',
         'handle-press-v3', 'handle-press-side-v3', 'door-open-v3', 'drawer-open-v3', 'window-close-v3',
         'window-open-v3', 'button-press-v3', 'button-press-topdown-v3', 'button-press-topdown-wall-v3',
         'coffee-button-v3', 'door-unlock-v3', 'door-lock-v3', 'lever-pull-v3', 'handle-pull-v3',
         'handle-pull-side-v3', 'dial-turn-v3']


def object_joint(m):
    for j in range(m.njnt):
        n = m.joint(j).name
        if n.startswith(('right_j', 'r_close', 'l_close')) or m.jnt_type[j] in (0, 1):
            continue
        return j
    raise RuntimeError


def sweep(name):
    warnings.simplefilter('ignore')
    out = []
    for seed in (8701, 8702):
        b = mw.MT1(name, seed=seed)
        e = b.train_classes[name]()
        for i, task in enumerate(b.train_tasks):
            e.set_task(task)
            e.reset()
            m, d = e.model, e.data
            j = object_joint(m)
            adr = m.jnt_qposadr[j]
            lo, hi = m.jnt_range[j]
            q0 = float(d.qpos[adr])
            qpos0, qvel0 = d.qpos.copy(), d.qvel.copy()
            pad = 0.5 * (hi - lo)
            grid = np.linspace(lo - pad, hi + pad, 801)
            inside = (grid >= lo) & (grid <= hi)
            ok = []
            for q in grid:
                d.qpos[:] = qpos0
                d.qvel[:] = 0
                d.qpos[adr] = q
                mj.mj_forward(m, d)
                obs = e._get_obs()
                _, info = e.evaluate_state(obs, np.zeros(4))
                ok.append(bool(info['success']))
            ok = np.array(ok)
            d.qpos[:] = qpos0
            d.qvel[:] = qvel0
            mj.mj_forward(m, d)
            succ = grid[ok]
            succ_in = grid[ok & inside]
            out.append(dict(task=name, seed=seed, index=i, joint=m.joint(j).name or f'jnt{j}',
                            type=['free', 'ball', 'slide', 'hinge'][m.jnt_type[j]], lo=lo, hi=hi, q_init=q0,
                            init_success=int(ok[np.argmin(abs(grid - q0))]),
                            succ_min=succ.min() if len(succ) else '', succ_max=succ.max() if len(succ) else '',
                            succ_frac_of_range=(ok & inside).sum() / inside.sum(),
                            reachable_within_limits=int(len(succ_in) > 0),
                            contiguous=int(len(succ) == 0 or np.all(np.diff(np.flatnonzero(ok)) == 1)),
                            includes_lo=int(ok[np.flatnonzero(inside)[0]]), includes_hi=int(ok[np.flatnonzero(inside)[-1]])))
        e.close()
    return out


if __name__ == '__main__':
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(sweep, TASKS):
            rows.extend(r)
            a = r
            sm = [x['succ_min'] for x in a if x['succ_min'] != '']
            sM = [x['succ_max'] for x in a if x['succ_max'] != '']
            if not sm:
                print(f"{a[0]['task']:28s} no kinematic success anywhere in the swept range", flush=True)
                continue
            print(f"{a[0]['task']:28s} {a[0]['type']:6s} range=[{a[0]['lo']:.3f},{a[0]['hi']:.3f}] q_init(med)={np.median([x['q_init'] for x in a]):.4f} "
                  f"init_success={sum(x['init_success'] for x in a)} succ=[{min(sm):.4f}..{max(sm):.4f}]-[{min(sM):.4f}..{max(sM):.4f}] "
                  f"frac(med)={np.median([x['succ_frac_of_range'] for x in a]):.3f} contiguous={sum(x['contiguous'] for x in a)} "
                  f"incl_lo={sum(x['includes_lo'] for x in a)} incl_hi={sum(x['includes_hi'] for x in a)} within_limits={sum(x['reachable_within_limits'] for x in a)}", flush=True)
    with (OUT / 'joint_targets.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
