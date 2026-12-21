"""How faithfully does the open-loop replay reproduce each demonstration? Uses only stored observation.state.

The dataset's gripper channel uses a different zero than gym-aloha's normalized finger position (frame 0 of
every episode reads 0.0 in the dataset, 0.0998 in gym-aloha for the same START_ARM_POSE). A single linear map
per gripper channel is fitted over all frames of all episodes; the per-episode residual after that map shows
whether each gripper closed on an object (peg/socket) at the same width and time as in the recording.

Usage: python -I replay_fidelity.py DATASET_DIR REPLAY_NPZ DEMOS_SUMMARY_JSON OUT_JSON
"""
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq

DS, NPZ, SUMMARY, OUT = sys.argv[1:5]
OPEN, CLOSE = 0.05800, 0.01844          # gym_aloha.constants PUPPET_GRIPPER_POSITION_OPEN / _CLOSE
d = os.path.join(DS, 'data', 'chunk-000')
t = pq.read_table([os.path.join(d, f) for f in sorted(os.listdir(d))])
ep, fr = t.column('episode_index').to_numpy(), t.column('frame_index').to_numpy()
S = np.stack(t.column('observation.state').to_numpy(zero_copy_only=False))
z = np.load(NPZ)
summ = {e['seed']: e for e in json.load(open(SUMMARY))['episodes']}

rep, rec = {}, {}
for i, e in enumerate(z['seeds'].tolist()):
    q = z['qpos'][i][:-1]                                       # state before each action, like observation.state
    g = np.stack([(q[:, 6] - CLOSE) / (OPEN - CLOSE), (q[:, 14] - CLOSE) / (OPEN - CLOSE)], 1)
    arms = np.concatenate([q[:, 0:6], q[:, 8:14]], 1)
    sel = np.flatnonzero(ep == e)
    sel = sel[np.argsort(fr[sel])]
    rep[e] = (arms, g)
    rec[e] = (np.concatenate([S[sel][:, 0:6], S[sel][:, 7:13]], 1), S[sel][:, [6, 13]])

maps = []
for c in range(2):
    x = np.concatenate([rep[e][1][:, c] for e in rep])
    y = np.concatenate([rec[e][1][:, c] for e in rep])
    A = np.stack([x, np.ones_like(x)], 1)
    maps.append(np.linalg.lstsq(A, y, rcond=None)[0])
rows = []
for e in rep:
    g = np.stack([maps[c][0] * rep[e][1][:, c] + maps[c][1] for c in range(2)], 1)
    res = np.abs(g - rec[e][1])
    arm = np.abs(rep[e][0] - rec[e][0])
    rows.append(dict(episode=e, replay_success=bool(summ[e]['success_500']), max_reward=summ[e]['max_reward'],
                     category=summ[e].get('category'),
                     arm_err_max_rad=round(float(arm.max()), 4), arm_err_p99_rad=round(float(np.percentile(arm, 99)), 5),
                     grip_left_resid_max=round(float(res[:, 0].max()), 3), grip_right_resid_max=round(float(res[:, 1].max()), 3),
                     grip_resid_p95=round(float(np.percentile(res, 95)), 3),
                     steps_grip_resid_gt_0p1=int((res > 0.1).any(1).sum())))
faithful = [r for r in rows if r['steps_grip_resid_gt_0p1'] <= 10 and r['arm_err_max_rad'] < 0.05]
out = dict(gripper_linear_maps=[[round(float(v), 4) for v in m] for m in maps],
           criterion='faithful = arm joints within 0.05 rad at every frame and gripper residual > 0.1 on at most 10 frames',
           faithful=len(faithful), faithful_success=sum(r['replay_success'] for r in faithful),
           unfaithful=len(rows) - len(faithful),
           unfaithful_success=sum(r['replay_success'] for r in rows if r not in faithful),
           faithful_categories={c: sum(r['category'] == c for r in faithful if r['replay_success'])
                                for c in sorted({r['category'] for r in faithful if r['replay_success']})},
           episodes=rows)
json.dump(out, open(OUT, 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'episodes'}, indent=1))
for r in rows:
    print(r)
