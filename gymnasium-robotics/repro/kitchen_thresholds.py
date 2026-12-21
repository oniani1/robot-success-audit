"""FrankaKitchen-v1: where each non-kettle subtask is first credited, in physical units.

For every subtask the script sweeps the task joint from its reset value across its joint range,
sets the coupled joint the way the XML equality constraint does (burner slide = knob / 174,
light slide = switch / 14), steps the env once with a zero action and reads the env's own
`info["step_task_completions"]`. It reports the credited interval in joint units, the fraction
of the goal displacement it represents, and how far the handle/knob site has moved.

Usage: python kitchen_thresholds.py [OUT_DIR]
"""
import csv
import os
import sys

import gymnasium as gym
import mujoco
import numpy as np

import gymnasium_robotics
from gymnasium_robotics.envs.franka_kitchen.kitchen_env import BONUS_THRESH, OBS_ELEMENT_GOALS

gym.register_envs(gymnasium_robotics)
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT, exist_ok=True)

# task: (primary joint, coupled joint or None, coupling divisor, site that moves with the part)
TASKS = {
    "slide cabinet": ("slide_cabinet", None, None, "slide_site"),
    "microwave": ("microwave", None, None, "microhandle_site"),
    "hinge cabinet": ("right_hinge_cabinet", None, None, "hinge_site2"),
    "light switch": ("light_switch", "light_joint", 14.0, "light_site"),
    "bottom burner": ("knob_Joint_2", "bottom_left_burner", 174.0, "knob2_site"),
    "top burner": ("knob_Joint_4", "top_left_burner", 174.0, "knob4_site"),
}


def set_task_joint(u, joint, coupled, div, value):
    m, d = u.model, u.data
    d.qpos[m.joint(joint).qposadr[0]] = value
    if coupled is not None:
        lo, hi = m.joint(coupled).range
        d.qpos[m.joint(coupled).qposadr[0]] = np.clip(value / div, lo, hi)
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)


def credited_after_step(env, task, joint, coupled, div, value, seed=0):
    env.reset(seed=seed)
    u = env.unwrapped
    set_task_joint(u, joint, coupled, div, value)
    site0 = None
    _, rew, _, _, info = env.step(np.zeros(9))
    jval = float(u.data.qpos[u.model.joint(joint).qposadr[0]])
    return task in info["step_task_completions"], float(rew), jval


def main():
    rows, summary = [], []
    for task, (joint, coupled, div, site) in TASKS.items():
        env = gym.make("FrankaKitchen-v1", tasks_to_complete=[task])
        env.reset(seed=0)
        u = env.unwrapped
        m, d = u.model, u.data
        j0 = float(d.qpos[m.joint(joint).qposadr[0]])
        site_pos0 = d.site(site).xpos.copy()
        lo, hi = m.joint(joint).range
        goal_primary = float(OBS_ELEMENT_GOALS[task][-1 if task in ("slide cabinet", "microwave") else (1 if task == "hinge cabinet" else 0)])
        grid = np.linspace(lo, hi, 441)
        cred = []
        for v in grid:
            ok, rew, jval = credited_after_step(env, task, joint, coupled, div, v)
            set_task_joint(u, joint, coupled, div, jval)
            disp = float(np.linalg.norm(d.site(site).xpos - site_pos0))
            rows.append(dict(task=task, joint=joint, commanded=round(float(v), 5), joint_after_step=round(jval, 5),
                             credited=int(ok), reward=rew, site_displacement_m=round(disp, 4)))
            cred.append((jval, ok, disp))
        on = [c for c in cred if c[1]]
        # credited interval along the path from the reset value toward the goal
        toward = sorted(on, key=lambda c: abs(c[0] - j0))
        first = toward[0]
        set_task_joint(u, joint, coupled, div, goal_primary)
        goal_disp = float(np.linalg.norm(d.site(site).xpos - site_pos0))
        summary.append(dict(
            task=task, joint=joint, joint_range=f"[{lo:.3f}, {hi:.3f}]", reset_value=round(j0, 4),
            goal_value=goal_primary, first_credited_value=round(first[0], 4),
            credited_interval=f"[{min(c[0] for c in on):.3f}, {max(c[0] for c in on):.3f}]",
            fraction_of_goal_displacement=round((first[0] - j0) / (goal_primary - j0), 3),
            site=site, site_move_at_first_credit_cm=round(100 * first[2], 1),
            site_move_at_goal_cm=round(100 * goal_disp, 1),
            full_travel_credited=int(any(c[1] for c in cred if abs(c[0] - (lo if goal_primary < j0 else hi)) < 1e-3)),
        ))
        print(summary[-1], flush=True)
        env.close()
    with open(os.path.join(OUT, "kitchen_threshold_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "kitchen_threshold_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print("BONUS_THRESH =", BONUS_THRESH)


if __name__ == "__main__":
    main()
