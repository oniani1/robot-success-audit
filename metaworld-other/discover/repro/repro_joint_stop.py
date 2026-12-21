"""Meta-World v3: success on Lever Pull and the four Button Press tasks lies beyond the part's own joint stop.

For each task it prints
  * the object joint's declared (compiled) range and limit flag,
  * the joint values at which info["success"] holds (kinematic sweep, hand parked away),
  * whether info["success"] holds with the part posed exactly at its stop,
  * the scripted expert's any-step / final success and how far it drives the part past the stop,
    as shipped and with only that joint's limit stiffened (solref = 2*dt, solimp 0.99/0.999).

Run:  python repro_joint_stop.py [n_layouts=20]     (metaworld 3.1.2, mujoco 3.3.0; ~2 min for 20 layouts)
"""
import sys

import mujoco
import numpy as np
import metaworld
from metaworld.policies import ENV_POLICY_MAP

TASKS = {
    "lever-pull-v3": "LeverAxis",
    "button-press-v3": "btnbox_joint",
    "button-press-wall-v3": "btnbox_joint",
    "button-press-topdown-v3": "btnbox_joint",
    "button-press-topdown-wall-v3": "btnbox_joint",
    "drawer-open-v3": "goal_slidey",  # control: success sits exactly at the stop, inside the range
}


def success_at(env, adr, q):
    d = env.data
    saved = d.qpos.copy(), d.qvel.copy()
    d.qpos[adr] = q
    d.qvel[:] = 0
    mujoco.mj_forward(env.model, d)
    _, info = env.evaluate_state(env._get_obs(), np.zeros(4, dtype=np.float32))
    d.qpos[:], d.qvel[:] = saved
    mujoco.mj_forward(env.model, d)
    return bool(info["success"])


def expert(task, jname, tasks, stiff):
    env = metaworld.MT1(task, seed=7).train_classes[task]()
    jid = env.model.joint(jname).id
    adr = int(env.model.jnt_qposadr[jid])
    lo, hi = env.model.jnt_range[jid]
    if stiff:
        env.model.jnt_solref[jid] = [2 * env.model.opt.timestep, 1.0]
        env.model.jnt_solimp[jid] = [0.99, 0.999, 0.001, 0.5, 2.0]
    anys, finals, beyond = [], [], []
    for t in tasks:
        env.set_task(t)
        obs, _ = env.reset()
        pol = ENV_POLICY_MAP[task]()
        s, qs = [], []
        for _ in range(500):
            obs, r, term, trunc, info = env.step(pol.get_action(obs))
            s.append(info["success"])
            qs.append(env.data.qpos[adr])
        qs = np.array(qs)
        anys.append(max(s))
        finals.append(s[-1])
        beyond.append(max(np.max(lo - qs), np.max(qs - hi), 0.0))
    env.close()
    return np.mean(anys), np.mean(finals), np.median(beyond)


def main(n):
    for task, jname in TASKS.items():
        mt = metaworld.MT1(task, seed=7)
        env = mt.train_classes[task]()
        env.set_task(mt.train_tasks[0])
        env.reset()
        jid = env.model.joint(jname).id
        adr = int(env.model.jnt_qposadr[jid])
        lo, hi = env.model.jnt_range[jid]
        hinge = env.model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE
        grid = np.linspace(-2 * np.pi, 2 * np.pi, 2001) if hinge else np.linspace(lo - 0.1, hi + 0.1, 2001)
        ok = np.array([success_at(env, adr, q) for q in grid])
        band = (grid[ok].min(), grid[ok].max()) if ok.any() else (None, None)
        at_lo, at_hi = success_at(env, adr, lo), success_at(env, adr, hi)
        env.close()
        unit = "rad" if hinge else "m"
        print(f"\n{task}: joint {jname} limited={int(env.model.jnt_limited[jid])} declared range [{lo:+.3f}, {hi:+.3f}] {unit}")
        print(f"  success holds for q in [{band[0]:+.4f}, {band[1]:+.4f}] {unit}; posed at lower stop: {at_lo}, at upper stop: {at_hi}")
        for stiff in (False, True):
            a, f, b = expert(task, jname, mt.train_tasks[:n], stiff)
            label = "stiffened limit" if stiff else "as shipped     "
            print(f"  expert, {label}: any-step success {a:.2f}, final-step success {f:.2f}, "
                  f"median max excursion beyond the stop {b:.4f} {unit}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
