"""Plate tasks: is the live expert itself open-loop in these layouts?

For each plate variant: run the live reference policy on all 100 test layouts (MT1 8701, 8702)
and compare its action sequences with each other and with the saved tape. Re-record seeds
8711-8715 index 0. For plate-slide-side, recompute the per-step distance from the replay puck
path to all 100 goals (steps where all/none qualify) and compare 50,000 flags to the archive.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
import csv, hashlib, pickle, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import metaworld as mw
from metaworld.policies import ENV_POLICY_MAP

ROOT = Path(__file__).resolve().parents[3]
REC = ROOT / 'breadth' / 'records'
OUT = Path(__file__).resolve().parents[1] / 'out'


def live(e, task, name):
    e.set_task(task)
    o, _ = e.reset()
    pol = ENV_POLICY_MAP[name]()
    acts, puck, flags = [], [], []
    for t in range(500):
        a = np.clip(pol.get_action(o), -1, 1)
        acts.append(a)
        o, r, term, trunc, info = e.step(a)
        puck.append(o[4:7].copy())
        flags.append(bool(info['success']))
    return np.array(acts, dtype=np.float64), np.array(puck), np.array(flags)


def replay(e, task, tape):
    e.set_task(task)
    o, _ = e.reset()
    puck, flags = [], []
    for t in range(500):
        o, r, term, trunc, info = e.step(tape[t].copy())
        puck.append(o[4:7].copy())
        flags.append(bool(info['success']))
    return np.array(puck), np.array(flags), o[-3:].copy()


def check(name):
    warnings.simplefilter('ignore')
    with np.load(REC / (name + '.npz')) as z:
        tape = z['actions']
        stored = np.unpackbits(z['flags'], axis=1, count=500).astype(bool)
    out = dict(task=name)
    # recordings from 8711..8715
    tapes = []
    for s in range(8711, 8716):
        b = mw.MT1(name, seed=s)
        e = b.train_classes[name]()
        a, _, _ = live(e, b.train_tasks[0], name)
        tapes.append(a)
        e.close()
    out['recording_8711_equals_saved_tape'] = int(np.array_equal(tapes[0], tape))
    out['distinct_recordings_8711_8715'] = len({t.tobytes() for t in tapes})
    # live expert on the 100 test layouts
    seqs, goals, paths, lflags = [], [], [], []
    for s in (8701, 8702):
        b = mw.MT1(name, seed=s)
        e = b.train_classes[name]()
        for task in b.train_tasks:
            a, p, f = live(e, task, name)
            seqs.append(a)
            paths.append(p)
            lflags.append(f)
            goals.append(pickle.loads(task.data)['rand_vec'][3:6])
        e.close()
    out['distinct_live_action_sequences_100_layouts'] = len({a.tobytes() for a in seqs})
    out['live_seq_equals_saved_tape'] = int(all(np.array_equal(a, tape) for a in seqs))
    out['live_flags_match_archive'] = int(np.array_equal(np.array(lflags), stored[0::2]))
    # replay path on layout 8701/0 and projection onto all goals
    b = mw.MT1(name, seed=8701)
    e = b.train_classes[name]()
    rpath, rflags, g0 = replay(e, b.train_tasks[0], tape)
    e.close()
    goals = np.array(goals)
    d = np.linalg.norm(goals[:, None, :] - rpath[None, :, :], axis=2)
    proj = d <= 0.07
    out['projection_mismatches_vs_archive_replay_flags'] = int((proj != stored[1::2]).sum())
    out['projection_cells'] = proj.size
    cover = proj.sum(0)
    out['steps_all_goals_qualify'] = ' '.join(str(i + 1) for i in np.flatnonzero(cover == len(goals)))
    out['max_goals_one_step'] = int(cover.max())
    out['goals_qualify_at_step_500'] = int(cover[-1])
    out['last_step_any_goal_qualifies'] = int(np.flatnonzero(cover > 0)[-1] + 1) if cover.any() else 0
    out['max_live_vs_replay_path_diff_m'] = float(np.abs(paths[0] - rpath).max())
    # Geometry: goal box circumradius incl. the z offset of the puck at the moment of best coverage
    lo, hi = goals.min(0), goals.max(0)
    centre = (lo + hi) / 2
    out['goal_box_extent_cm'] = ' '.join(f'{x*100:.2f}' for x in hi - lo)
    out['max_goal_to_box_centre_cm'] = round(float(np.linalg.norm(goals - centre, axis=1).max() * 100), 3)
    best = int(np.argmax(cover))
    out['puck_at_best_step'] = ' '.join(f'{x:.4f}' for x in rpath[best])
    out['max_goal_dist_at_best_step_cm'] = round(float(d[:, best].max() * 100), 3)
    return out


if __name__ == '__main__':
    names = ['plate-slide-side-v3', 'plate-slide-back-v3', 'plate-slide-back-side-v3', 'plate-slide-v3']
    with ProcessPoolExecutor(4) as pool:
        res = list(pool.map(check, names))
    for r in res:
        print(r)
    with (OUT / 'plates_check.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
