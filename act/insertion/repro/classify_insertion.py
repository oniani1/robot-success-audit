"""Classify full-length insertion rollouts saved by eval_insertion.py.

Usage: python -I classify_insertion.py OUT_PREFIX file1.npz [file2.npz ...]
Writes OUT_PREFIX_episodes.csv, OUT_PREFIX_summary.json and OUT_PREFIX_steps.csv.gz (per-step geometry).

Geometry (gym-aloha bimanual_viperx_insertion.xml): the socket is a 120 mm square tube along its local x,
open at both ends, inner clear width 36 mm; the pin (80 x 20 x 20 mm) is centred in it, so its end faces sit
20 mm inside each mouth. The peg is 120 x 20 x 20 mm. "depth" = how far the peg end that is inside the tube
cross-section has passed the mouth plane, measured at its deepest corner (0 at the mouth, 20 mm at the pin
face); see insertion_geometry.py. The end-face-centre depth is reported as a sensitivity check.
"""
import csv
import gzip
import json
import sys
from math import sqrt

import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from insertion_geometry import geometry  # noqa: E402

OUT, files = sys.argv[1], sys.argv[2:]
DWELL = 25            # 0.5 s at 50 Hz
LEROBOT_T = 400       # LeRobot AlohaEnv.episode_length
DEEP = 0.015          # "at depth": deepest peg corner within 5 mm of the pin face (pin face = 20 mm)
FLAG = {}


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    c = (k + z * z / 2) / (n + z * z)
    h = z * sqrt(k * (1 - k / n) + z * z / 4) / (n + z * z)
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def runs(mask):
    """(start, length) of each run of True."""
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if not v and start is not None:
            out.append((start, i - start))
            start = None
    if start is not None:
        out.append((start, len(mask) - start))
    return out


parts = [np.load(f) for f in files]
names = [str(x) for x in parts[0]['flag_names']]
FLAG = {n: i for i, n in enumerate(names)}
seeds = np.concatenate([p['seeds'] for p in parts])
R = np.concatenate([p['rewards'] for p in parts]).astype(int)
F = np.concatenate([p['flags'] for p in parts])
Q = np.concatenate([p['qpos'] for p in parts])
PD = np.concatenate([p['pin_dist'] for p in parts])
order = np.argsort(seeds)
seeds, R, F, Q, PD = seeds[order], R[order], F[order], Q[order], PD[order]
assert len(set(seeds.tolist())) == len(seeds)
T = R.shape[1]

episodes, step_rows = [], []
for i, seed in enumerate(seeds.tolist()):
    r, f = R[i], F[i]
    depth, ang, lat, pz, sz, cdep = geometry(Q[i, 1:], with_centre=True)   # state after each control step
    speed = np.linalg.norm(np.diff(Q[i, :, 16:19], axis=0), axis=1) / 0.02
    pin = f[:, FLAG['pin_any']]
    peg_tab, sock_tab = f[:, FLAG['peg_table']], f[:, FLAG['socket_table']]
    held_peg, held_sock = f[:, FLAG['peg_rightarm']], f[:, FLAG['socket_leftarm']]
    deep = pin | (depth >= DEEP)
    win = r == 4
    ep = dict(seed=seed, max_reward=int(r.max()), max_reward_400=int(r[:LEROBOT_T].max()),
              success_400=bool(win[:LEROBOT_T].any()), success_500=bool(win.any()),
              pin_unordered_only_steps=int((pin & ~f[:, FLAG['pin_ordered']]).sum()),
              max_depth_mm=round(1000 * float(depth.max()), 2) if np.isfinite(depth.max()) else None,
              max_peg_speed_m_s=round(float(speed.max()), 3))
    if win.any():
        t1 = int(win.argmax())
        post = slice(t1, T)
        deep_runs = [(a, n) for a, n in runs(deep) if a + n > t1]
        first_dwell = next(((max(a, t1), n - max(0, t1 - a)) for a, n in deep_runs if n - max(0, t1 - a) >= DWELL),
                           None)
        end = T - 1
        end_table = bool(peg_tab[end] or sock_tab[end])
        last_run = runs(deep)[-1] if deep.any() else None
        inserted_at_end = bool(deep[end])
        settled_from = last_run[0] if (last_run and inserted_at_end) else None
        e400 = LEROBOT_T - 1
        ep.update(
            first4_step=t1 + 1, first4_s=round((t1 + 1) * 0.02, 2),
            n4=int(win.sum()), n4_after_first=int(win[t1:].sum()), post_steps=T - t1,
            frac4_after_first=round(float(win[t1:].mean()), 3),
            pin_touch_bouts=len(runs(pin[t1:])),
            at_first4=dict(depth_mm=round(1000 * float(depth[t1]), 2), centre_depth_mm=round(1000 * float(cdep[t1]), 2),
                           misalign_deg=round(float(ang[t1]), 2),
                           lateral_mm=round(1000 * float(lat[t1]), 2), peg_table=bool(peg_tab[t1]),
                           socket_table=bool(sock_tab[t1]), peg_held_right=bool(held_peg[t1]),
                           socket_held_left=bool(held_sock[t1]), pin_dist_mm=round(1000 * float(PD[i, t1]), 3)),
            longest_deep_run_after_first4=max([n - max(0, t1 - a) for a, n in deep_runs], default=0),
            first_dwell_start_step=(first_dwell[0] + 1) if first_dwell else None,
            steps_first4_to_dwell=(first_dwell[0] - t1) if first_dwell else None,
            settled_from_step=(settled_from + 1) if settled_from is not None else None,
            end=dict(step=T, reward=int(r[end]), depth_mm=round(1000 * float(depth[end]), 2) if np.isfinite(depth[end]) else None,
                     misalign_deg=round(float(ang[end]), 2), pin=bool(pin[end]), inserted=inserted_at_end,
                     peg_table=bool(peg_tab[end]), socket_table=bool(sock_tab[end]),
                     peg_held_right=bool(held_peg[end]), socket_held_left=bool(held_sock[end]),
                     peg_z_mm=round(1000 * float(pz[end]), 1), socket_z_mm=round(1000 * float(sz[end]), 1)),
            end400=dict(reward=int(r[e400]), inserted=bool(deep[e400]),
                        table=bool(peg_tab[e400] or sock_tab[e400])) if t1 < LEROBOT_T else None,
            any_table_while_4=int((win & (peg_tab | sock_tab)).sum()),
        )
        sustained = first_dwell is not None and inserted_at_end
        if end_table and not inserted_at_end:
            cat = 'dropped'
        elif sustained and not end_table:
            cat = 'sustained insertion'
        elif sustained and end_table:
            cat = 'sustained insertion, assembly on table'
        elif first_dwell is not None:
            cat = 'inserted >=0.5 s, then withdrawn'
        else:
            cat = 'transient touch (never 0.5 s at depth)'
        ep['category'] = cat
        # same classification with LeRobot's 400-step horizon, for episodes credited within it
        if t1 < LEROBOT_T:
            d400 = deep[:LEROBOT_T]
            dw = any(n - max(0, t1 - a) >= DWELL for a, n in runs(d400) if a + n > t1)
            tab400 = bool(peg_tab[e400] or sock_tab[e400])
            if tab400 and not d400[-1]:
                c4 = 'dropped'
            elif dw and d400[-1]:
                c4 = 'sustained insertion' + (', assembly on table' if tab400 else '')
            elif dw:
                c4 = 'inserted >=0.5 s, then withdrawn'
            else:
                c4 = 'transient touch (never 0.5 s at depth)'
            ep['category_400'] = c4
    episodes.append(ep)
    for t in range(T):
        step_rows.append((seed, t + 1, int(r[t]), int(pin[t]), round(1000 * float(depth[t]), 2) if np.isfinite(depth[t]) else '',
                          round(float(ang[t]), 2), int(peg_tab[t]), int(sock_tab[t]), int(held_peg[t]), int(held_sock[t]),
                          round(1000 * float(pz[t]), 1), round(1000 * float(sz[t]), 1)))


def tally(key, subset):
    out = {}
    for e in subset:
        out[e[key]] = out.get(e[key], 0) + 1
    return dict(sorted(out.items()))


n = len(episodes)
s400 = [e for e in episodes if e['success_400']]
s500 = [e for e in episodes if e['success_500']]
summary = dict(
    episodes=n, seeds=[int(seeds.min()), int(seeds.max())], steps_simulated=T,
    success_400=len(s400), success_400_pct=round(100 * len(s400) / n, 1), success_400_wilson95=wilson(len(s400), n),
    success_500=len(s500), success_500_pct=round(100 * len(s500) / n, 1), success_500_wilson95=wilson(len(s500), n),
    categories_500_among_success_500=tally('category', s500),
    categories_400_among_success_400=tally('category_400', s400),
    categories_500_among_success_400=tally('category', s400),
    max_reward_hist_400={str(v): sum(e['max_reward_400'] == v for e in episodes) for v in range(5)},
    pin_contacts_missed_by_ordered_check=int(sum(e['pin_unordered_only_steps'] for e in episodes)),
    max_peg_speed_m_s=max(e['max_peg_speed_m_s'] for e in episodes),
    deep_without_credit=[e['seed'] for e in episodes if not e['success_500'] and (e['max_depth_mm'] or -1) >= 19.0],
)
if s500:
    st = [e for e in s500 if e['category'].startswith('sustained')]
    summary.update(
        sustained_500=len(st), sustained_500_pct_of_success=round(100 * len(st) / len(s500), 1),
        sustained_500_wilson95=wilson(len(st), len(s500)),
        at_first4_depth_mm_median=float(np.median([e['at_first4']['depth_mm'] for e in s500])),
        at_first4_misalign_deg=dict(median=float(np.median([e['at_first4']['misalign_deg'] for e in s500])),
                                    max=float(np.max([e['at_first4']['misalign_deg'] for e in s500]))),
        at_first4_table=sum(e['at_first4']['peg_table'] or e['at_first4']['socket_table'] for e in s500),
        at_first4_both_held=sum(e['at_first4']['peg_held_right'] and e['at_first4']['socket_held_left'] for e in s500),
        any_table_while_4=sum(e['any_table_while_4'] > 0 for e in s500),
        frac4_after_first_median=float(np.median([e['frac4_after_first'] for e in s500])),
        steps_first4_to_dwell=dict(
            n=sum(e['steps_first4_to_dwell'] is not None for e in s500),
            median=float(np.median([e['steps_first4_to_dwell'] for e in s500 if e['steps_first4_to_dwell'] is not None]))
            if any(e['steps_first4_to_dwell'] is not None for e in s500) else None,
            max=max([e['steps_first4_to_dwell'] for e in s500 if e['steps_first4_to_dwell'] is not None], default=None)),
        end_reward_4=sum(e['end']['reward'] == 4 for e in s500),
        end_inserted=sum(e['end']['inserted'] for e in s500),
        pin_touch_bouts_median=float(np.median([e['pin_touch_bouts'] for e in s500])),
    )
for thr, which in ((0.010, 0), (0.015, 0), (0.019, 0), (0.010, 5), (0.015, 5)):
    k = 0
    for i, e in enumerate(episodes):
        if not e['success_500']:
            continue
        depth = geometry(Q[i, 1:], with_centre=True)[which]
        deep = F[i][:, FLAG['pin_any']] | (depth >= thr)
        t1 = e['first4_step'] - 1
        dw = any(nn - max(0, t1 - a) >= DWELL for a, nn in runs(deep) if a + nn > t1)
        tab = e['end']['peg_table'] or e['end']['socket_table']
        k += bool(dw and deep[-1] and not tab)
    summary[f"sustained_500_{'corner' if which == 0 else 'centre'}_depth_threshold_{int(thr * 1000)}mm"] = k

json.dump(dict(summary=summary, episodes=episodes), open(f'{OUT}_summary.json', 'w'), indent=1)
cols = ['seed', 'success_400', 'success_500', 'max_reward_400', 'max_reward', 'category_400', 'category', 'first4_step',
        'n4', 'frac4_after_first', 'pin_touch_bouts', 'steps_first4_to_dwell', 'longest_deep_run_after_first4',
        'settled_from_step', 'max_depth_mm', 'max_peg_speed_m_s', 'pin_unordered_only_steps', 'any_table_while_4']
with open(f'{OUT}_episodes.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(cols + ['first4_depth_mm', 'first4_misalign_deg', 'first4_peg_table', 'first4_socket_table',
                       'end_reward', 'end_depth_mm', 'end_pin', 'end_peg_table', 'end_socket_table',
                       'end_peg_held_right', 'end_socket_held_left', 'end_peg_z_mm', 'end_socket_z_mm'])
    for e in episodes:
        a, z = e.get('at_first4') or {}, e.get('end') or {}
        w.writerow([e.get(c, '') for c in cols] + [a.get('depth_mm', ''), a.get('misalign_deg', ''), a.get('peg_table', ''),
                   a.get('socket_table', ''), z.get('reward', ''), z.get('depth_mm', ''), z.get('pin', ''),
                   z.get('peg_table', ''), z.get('socket_table', ''), z.get('peg_held_right', ''),
                   z.get('socket_held_left', ''), z.get('peg_z_mm', ''), z.get('socket_z_mm', '')])
with gzip.open(f'{OUT}_steps.csv.gz', 'wt', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['seed', 'step', 'reward', 'pin_contact', 'depth_mm', 'misalign_deg', 'peg_table', 'socket_table',
                'peg_touch_right_arm', 'socket_touch_left_arm', 'peg_z_mm', 'socket_z_mm'])
    w.writerows(step_rows)
print(json.dumps(summary, indent=1))
