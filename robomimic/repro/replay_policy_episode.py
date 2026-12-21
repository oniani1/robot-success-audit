"""Re-run one seeded BC-RNN episode from policy_rollouts.py, check that the
per-step credit trace matches the logged one, and render the first credited
step, the first step after credit is lost, and the final step.

Usage: python -B replay_policy_episode.py <task> <ckpt.pth> <ep> [seed0] [horizon]
Writes figures/policy_<task>_ep<ep>_frames.png and figures/policy_<task>_ep<ep>_trace.csv
"""
import csv
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
from robomimic.config import config_factory

from common import OUT_ROOT, Probe, dataset_path
from render import Cam, label, side_by_side

FIG = os.path.join(os.path.dirname(OUT_ROOT), "figures")
MAIN = {"lift": "cube", "can": "can", "square": "nut", "tool_hang": "tool", "transport": "payload"}


def main(task, ckpt_path, ep, seed0=100000, horizon=700):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = config_factory(ckpt["algo_name"])
    with cfg.values_unlocked():
        cfg.update(json.loads(ckpt["config"]))
    ckpt["config"] = cfg.dump()
    policy, _ = FileUtils.policy_from_checkpoint(ckpt_dict=ckpt, device=torch.device("cpu"), verbose=False)
    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path(task))
    env = EnvUtils.create_env_from_metadata(env_meta=env_meta, render=False, render_offscreen=False,
                                            use_image_obs=False)
    raw = env.env
    logged = np.load(os.path.join(OUT_ROOT, f"policy_{task}_steps.npz"))
    logged_succ = logged["succ"][logged["ep"] == ep]
    # policy_rollouts.py seeds every episode the same way, so one episode can be re-run alone
    np.random.seed(seed0 + ep)
    torch.manual_seed(seed0 + ep)
    obs = env.reset()
    policy.start_episode()
    p = Probe(env, task)
    cam = Cam(raw, 1000, 900)
    succ = []
    rows = []
    snaps = {}
    allrobot = set().union(*p.robot_geoms)
    for t in range(horizon):
        obs, r, done, info = env.step(policy(ob=obs))
        s = bool(raw._check_success())
        succ.append(s)
        pos = p.obj_pos(MAIN[task])
        pairs = [tuple(x) for x in p.contacts()]
        rows.append(dict(step=t, credited=int(s), obj_x=round(pos[0], 4), obj_y=round(pos[1], 4), obj_z=round(pos[2], 4),
                         robot_touch=int(p.touching(pairs, allrobot, p.obj_geoms[MAIN[task]]))))
        first = next((i for i, v in enumerate(succ) if v), None)
        want = (first is not None and t == first) or (first is not None and t > first and not s and "lost" not in snaps) \
            or t == horizon - 1
        if want:
            key = "first" if t == first else ("lost" if not s and "lost" not in snaps and t != horizon - 1 else "final")
            look = 0.5 * (pos + p.eef(0))
            view = (0.75, 135, -20)
            extra = ""
            if task == "tool_hang":
                from toolhang_components import parts
                q = parts(raw)
                extra = f"hook insertion {q['insert_frac'] * 100:.1f}% (needs > 5%), hole-hook contact {q['hook_contact']}"
                print(key, t, q)
                # front view from the side opposite the robot so the hook is not hidden
                look = raw.sim.data.site_xpos[raw.obj_site_id["frame_hang_site"]].copy()
                view = (0.6, 180, -12)
            snaps[key] = (t, s, cam.shot(look, *view), extra)
    match = int(np.sum(np.array(succ) == logged_succ[:len(succ)]))
    print(f"credit trace matches logged run on {match}/{len(succ)} steps")
    os.makedirs(FIG, exist_ok=True)
    with open(os.path.join(FIG, f"policy_{task}_ep{ep}_trace.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    panels = []
    for key in ["first", "lost", "final"]:
        if key in snaps:
            t, s, img, extra = snaps[key]
            lines = [f"step {t} ({t / 20:.2f} s): _check_success() = {s}",
                     {"first": "first credit: robomimic stops here and counts a success",
                      "lost": "first step after credit is lost",
                      "final": "end of the 700-step episode"}[key]]
            if extra:
                lines.append(extra)
            panels.append(label(img, lines, 22))
    out = side_by_side(panels)
    path = os.path.join(FIG, f"policy_{task}_ep{ep}_frames.png")
    Image.fromarray(out).save(path)
    print("wrote", path, out.shape)


if __name__ == "__main__":
    task, ck, ep = sys.argv[1], sys.argv[2], int(sys.argv[3])
    seed0 = int(sys.argv[4]) if len(sys.argv) > 4 else 100000
    horizon = int(sys.argv[5]) if len(sys.argv) > 5 else 700
    main(task, ck, ep, seed0, horizon)
