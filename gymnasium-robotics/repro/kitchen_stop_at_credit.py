"""FrankaKitchen-v1: replay human demonstrations from the Minari D4RL kitchen datasets, stop the robot
at the step where a subtask is first credited, and see what state the credited object is left in.

The evaluation env is the default FrankaKitchen-v1 (remove_task_when_completed=True, so a subtask
stays credited once it has been within 0.3 of its goal). For each demo that opens the target part,
the demo's actions are replayed up to and including the first credited step, then the robot is
given zero actions for HOLD steps. The script records the opening at the moment of credit, after the
hold, and at the end of the unmodified demo. It also checks replay fidelity against the stored
achieved goals.

Usage: python -I kitchen_stop_at_credit.py DATASET_ROOT OUT_DIR [TASK] [MAX_EPISODES] [RENDER_EPISODE]
"""
import csv
import json
import os
import sys

import gymnasium as gym
import h5py
import mujoco
import numpy as np

import gymnasium_robotics

gym.register_envs(gymnasium_robotics)
ROOT, OUT = sys.argv[1], sys.argv[2]
TASK = sys.argv[3] if len(sys.argv) > 3 else "slide cabinet"
MAXEP = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
RENDER_EP = sys.argv[5] if len(sys.argv) > 5 else None
HOLD = 40
PRIMARY = {"slide cabinet": ("slide_cabinet", 0), "microwave": ("microwave", 0),
           "light switch": ("light_switch", 0), "bottom burner": ("knob_Joint_2", 0)}
joint_name, idx = PRIMARY[TASK]
os.makedirs(OUT, exist_ok=True)


def render(env, path, lookat, distance, azimuth, elevation):
    from PIL import Image

    m, d = env.unwrapped.model, env.unwrapped.data
    m.vis.global_.offwidth, m.vis.global_.offheight = 1600, 1200
    r = mujoco.Renderer(m, 1200, 1600)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    r.update_scene(d, camera=cam)
    Image.fromarray(r.render()).save(path)
    r.close()


rows = []
for name in ("complete-v2", "partial-v2"):
    path = os.path.join(ROOT, "kitchen", name, "data", "main_data.hdf5")
    with h5py.File(path, "r") as f:
        spec = json.loads(f.attrs["env_spec"])
        if TASK not in spec["kwargs"]["tasks_to_complete"]:
            continue
        done = 0
        for ep_name in f.keys():
            if done >= MAXEP:
                break
            ep = f[ep_name]
            ag = ep["observations/achieved_goal"][TASK][()]
            dg = ep["observations/desired_goal"][TASK][()]
            sat = np.linalg.norm(ag - dg, axis=-1) < 0.3
            if not sat.any() or sat[0]:
                continue
            k = int(np.flatnonzero(sat)[0])  # observation index of first credit; reached after action k-1
            acts = ep["actions"][()]
            seed = int(ep.attrs["seed"])
            res = {}
            for mode in ("stop_at_credit", "full_demo"):
                env = gym.make("FrankaKitchen-v1", tasks_to_complete=[TASK], max_episode_steps=10**6)
                obs, _ = env.reset(seed=seed)
                u = env.unwrapped
                first_err = float(np.max(np.abs(obs["achieved_goal"][TASK] - ag[0])))
                n_replay = k if mode == "stop_at_credit" else len(acts)
                credited_step = None
                max_dev = 0.0
                for t in range(n_replay):
                    obs, r, term, trunc, info = env.step(acts[t])
                    max_dev = max(max_dev, float(np.max(np.abs(obs["achieved_goal"][TASK] - ag[t + 1]))))
                    if TASK in info["step_task_completions"] and credited_step is None:
                        credited_step = t + 1
                at_credit = float(u.data.qpos[u.model.joint(joint_name).qposadr[0]])
                if mode == "stop_at_credit":
                    for t in range(HOLD):
                        obs, r, term, trunc, info = env.step(np.zeros(9))
                final = float(u.data.qpos[u.model.joint(joint_name).qposadr[0]])
                res[mode] = dict(credited=int(TASK in info["episode_task_completions"]), credited_step=credited_step,
                                 value_at_stop=at_credit, final=final, replay_max_dev=max_dev, reset_err=first_err)
                if RENDER_EP is not None and ep_name == RENDER_EP and name == "complete-v2":
                    render(env, os.path.join(OUT, f"_kitchen_{TASK.replace(' ', '_')}_{mode}.png"),
                           lookat=[0.05, 0.6, 2.45], distance=1.5, azimuth=90.0, elevation=-8.0)
                env.close()
            goal = float(dg[0, idx])
            rows.append(dict(dataset=name, episode=ep_name, seed=seed, task=TASK, dataset_first_credit_obs=k,
                             replay_first_credit_obs=res["stop_at_credit"]["credited_step"],
                             replay_reset_err=round(res["stop_at_credit"]["reset_err"], 6),
                             replay_max_dev=round(res["full_demo"]["replay_max_dev"], 5),
                             goal=goal, value_at_credit=round(res["stop_at_credit"]["value_at_stop"], 4),
                             value_after_hold=round(res["stop_at_credit"]["final"], 4),
                             credited_after_stop=res["stop_at_credit"]["credited"],
                             value_end_of_full_demo=round(res["full_demo"]["final"], 4),
                             credited_full_demo=res["full_demo"]["credited"]))
            print(rows[-1], flush=True)
            done += 1

with open(os.path.join(OUT, f"kitchen_stop_at_credit_{TASK.replace(' ', '_')}.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
v = np.array([r["value_after_hold"] for r in rows])
c = np.array([r["credited_after_stop"] for r in rows])
fd = np.array([r["value_end_of_full_demo"] for r in rows])
print(f"\n{TASK}: {len(rows)} demos; credited after stopping at first credit: {c.sum()}/{len(rows)}; "
      f"opening after hold median {np.median(v):.3f} (range {v.min():.3f}..{v.max():.3f}); "
      f"end of unmodified demo median {np.median(fd):.3f}")
