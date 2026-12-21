"""Independent re-run of the Stick Push and Hammer bypass sequences with several contact definitions.

The action sequences are re-typed from metaworld-scan/tools_audit.py (lines 14-17, 24) and
checked step-by-step against the saved trace for seed 73 index 0. Contact definitions:
  any_sub   : any robot-stick pair in data.contact at any substep or the post-step forward
              (the definition used by metaworld-scan; includes the 1 mm pad margin)
  pen_sub   : same, but only contacts with dist < 0 (geometric penetration)
  any_post  : any robot-stick pair in data.contact after env.step returns
  force_post: robot-stick contact with positive normal force after env.step
  pads_both : the env's own touching_main_object() (both pads, positive force) after env.step
  moved     : first step the stick body moves > 0.5 mm in xy from its reset position
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
import csv, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import metaworld as mw
import mujoco as mj
from metaworld.policies.sawyer_stick_push_v3_policy import SawyerStickPushV3Policy

ROOT = Path(__file__).resolve().parents[3]
SCAN = ROOT / 'metaworld-scan'
OUT = Path(__file__).resolve().parents[1] / 'out'


def moves(*segments):
    return [np.array(a, dtype=np.float32) for n, *a in segments for _ in range(n)]


HAMMER = moves((37, 1, .9, -.2, 0))
STICK = moves((50, .6, 0, 0, 1), (5, 0, 0, 0, -1), (35, -1, 0, 0, -1), (8, 0, 0, 0, -1),
              (13, 0, 0, -1, -1), (6, 0, 0, 0, -1), (20, 0, 0, 0, .8), (12, 0, 0, .6, .8))
STICK_CONTROL = STICK[:98] + moves((51, 0, 0, 0, -1))
HAMMER_CONTROL = moves((37, 1, .9, 0, 0))


def labels_for(m, nail):
    roots = m.body_rootid[m.geom_bodyid]
    robot, tool = m.body('base').id, m.body('hammerbody' if nail else 'stick').id
    target = m.body('nail_link' if nail else 'object').id
    lab = []
    for g, r in enumerate(roots):
        b = m.geom_bodyid[g]
        if r == robot:
            lab.append('robot')
        elif r == tool:
            lab.append('tool')
        elif (b if nail else r) == target:
            lab.append('target')
        else:
            lab.append('other')
    return np.array(lab)


def run(e, name, plan, horizon):
    nail = name == 'hammer-v3'
    m, d = e.model, e.data
    lab = labels_for(m, nail)
    obs, _ = e.reset()
    init = obs.copy()
    tool_body = m.body('hammer' if nail else 'stick').id
    tool0 = d.xpos[tool_body].copy()
    first = dict(any_sub=0, pen_sub=0, any_post=0, force_post=0, pads_both=0, moved=0,
                 tool_target_sub=0, robot_target_sub=0, in_range=0, success=0)
    t = 0
    seen = {'any': False, 'pen': False, 'tt': False, 'rt': False}

    def cb(model, data):
        for i in range(data.ncon):
            c = data.contact[i]
            a, b = lab[c.geom1], lab[c.geom2]
            pair = {a, b}
            if pair == {'robot', 'tool'}:
                seen['any'] = True
                if c.dist < 0:
                    seen['pen'] = True
            elif pair == {'tool', 'target'}:
                seen['tt'] = True
            elif pair == {'robot', 'target'}:
                seen['rt'] = True

    fbuf = np.zeros(6)
    mj.set_mjcb_control(cb)
    hits = []
    try:
        for t in range(1, horizon + 1):
            for k in seen:
                seen[k] = False
            a = plan[t - 1] if t <= len(plan) else np.zeros(4, np.float32)
            obs, r, term, trunc, info = e.step(a)
            if seen['any'] and not first['any_sub']:
                first['any_sub'] = t
            if seen['pen'] and not first['pen_sub']:
                first['pen_sub'] = t
            if seen['tt'] and not first['tool_target_sub']:
                first['tool_target_sub'] = t
            if seen['rt'] and not first['robot_target_sub']:
                first['robot_target_sub'] = t
            any_post = force_post = False
            for i in range(d.ncon):
                c = d.contact[i]
                if {lab[c.geom1], lab[c.geom2]} == {'robot', 'tool'}:
                    any_post = True
                    if c.efc_address >= 0:
                        mj.mj_contactForce(m, d, i, fbuf)
                        if fbuf[0] > 0:
                            force_post = True
            if any_post and not first['any_post']:
                first['any_post'] = t
            if force_post and not first['force_post']:
                first['force_post'] = t
            if not nail and e.touching_main_object and not first['pads_both']:
                first['pads_both'] = t
            if np.linalg.norm(d.xpos[tool_body][:2] - tool0[:2]) > 5e-4 and not first['moved']:
                first['moved'] = t
            metric = d.joint('NailSlideJoint').qpos.item() if nail else np.linalg.norm(obs[11:14] - init[-3:])
            if not first['in_range'] and (metric > .09 if nail else metric <= .12):
                first['in_range'] = t
            if info['success']:
                hits.append(t)
                if not first['success']:
                    first['success'] = t
    finally:
        mj.set_mjcb_control(None)
    return first, hits, obs


def job(arg):
    name, seed, modes = arg
    warnings.simplefilter('ignore')
    b = mw.MT1(name, seed=seed)
    e = b.train_classes[name]()
    rows = []
    for i, task in enumerate(b.train_tasks):
        e.set_task(task)
        for mode in modes:
            nail = name == 'hammer-v3'
            plan = {'bypass': HAMMER if nail else STICK, 'control': HAMMER_CONTROL if nail else STICK_CONTROL}[mode]
            horizon = 500
            first, hits, obs = run(e, name, plan, horizon)
            # Tool-target contact before first success?
            tt_before = int(first['tool_target_sub'] != 0 and (first['success'] == 0 or first['tool_target_sub'] <= first['success']))
            rows.append(dict(task=name, seed=seed, index=i, mode=mode, **first,
                             tool_target_before_success=tt_before, success_steps=len(hits),
                             last_success=hits[-1] if hits else 0, success_at_500=int(bool(hits) and hits[-1] == 500)))
    e.close()
    return rows


def trace_check():
    """Step-by-step equality of my replay with the saved seed-73 index-0 bypass trace."""
    warnings.simplefilter('ignore')
    ref = [r for r in csv.DictReader((SCAN / 'trace-stick-push-v3-73.csv').open()) if r['mode'] == 'bypass']
    acts = np.array([[float(r[k]) for k in ('dx', 'dy', 'dz', 'grip')] for r in ref], dtype=np.float32)
    assert np.array_equal(acts, np.array(STICK)), 'sequence mismatch'
    b = mw.MT1('stick-push-v3', seed=73)
    e = b.train_classes['stick-push-v3']()
    e.set_task(b.train_tasks[0])
    obs, _ = e.reset()
    worst = 0.0
    for t, r in enumerate(ref, 1):
        obs, rew, *_ , info = e.step(STICK[t - 1])
        mine = np.r_[obs[:3], obs[4:7], obs[11:14], rew, info['success']]
        theirs = np.array([float(r[k]) for k in ('hand_x', 'hand_y', 'hand_z', 'tool_x', 'tool_y', 'tool_z',
                                                  'object_x', 'object_y', 'object_z', 'reward', 'success')])
        worst = max(worst, float(np.abs(mine - theirs).max()))
    e.close()
    return worst


if __name__ == '__main__':
    print('max abs deviation from saved trace (149 steps):', trace_check(), flush=True)
    jobs = [('stick-push-v3', 73, ['bypass', 'control']), ('stick-push-v3', 74, ['bypass']),
            ('hammer-v3', 73, ['bypass', 'control']), ('hammer-v3', 74, ['bypass'])]
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(job, jobs):
            rows.extend(r)
            print(r[0]['task'], r[0]['seed'], 'done', flush=True)
    with (OUT / 'stick_hammer.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for name in ('stick-push-v3', 'hammer-v3'):
        for mode in ('bypass', 'control'):
            sub = [r for r in rows if r['task'] == name and r['mode'] == mode]
            if not sub:
                continue
            def rng(k):
                v = [r[k] for r in sub if r[k]]
                return f"{len(v)}/{len(sub)} " + (f"[{min(v)}-{max(v)}] median {int(np.median(v))}" if v else '')
            print(name, mode, 'n=', len(sub))
            for k in ('success', 'in_range', 'any_sub', 'pen_sub', 'any_post', 'force_post', 'pads_both', 'moved',
                      'tool_target_sub', 'robot_target_sub', 'last_success'):
                print('   ', k, rng(k))
            print('    tool-target contact at or before first success:', sum(r['tool_target_before_success'] for r in sub))
            print('    success at step 500:', sum(r['success_at_500'] for r in sub))
