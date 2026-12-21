"""Probe joint limits of articulated tasks and where the success predicate lies.

For each articulated task: compiled joint range/limited flag, the success set in
joint space (kinematic sweep with the hand parked far away), and the scripted
expert's joint excursion. Prints a compact table.
"""
import sys
import numpy as np
import mujoco
import metaworld
from metaworld.policies import ENV_POLICY_MAP

TASKS = {
    "button-press-v3": "btnbox_joint",
    "button-press-wall-v3": "btnbox_joint",
    "button-press-topdown-v3": "btnbox_joint",
    "button-press-topdown-wall-v3": "btnbox_joint",
    "coffee-button-v3": None,
    "lever-pull-v3": "LeverAxis",
    "drawer-open-v3": None,
    "handle-pull-v3": None,
    "handle-pull-side-v3": None,
}


def object_joint(env):
    m = env.model
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
    arm = {"right_j0", "right_j1", "right_j2", "right_j3", "right_j4", "right_j5", "right_j6", "r_close", "l_close"}
    return [n for n in names if n and n not in arm]


def main(task, seed=7, n=5):
    mt = metaworld.MT1(task, seed=seed)
    env = mt.train_classes[task]()
    env.set_task(mt.train_tasks[0])
    env.reset()
    m, d = env.model, env.data
    jn = object_joint(env)
    print(task, "object joints:", jn)
    for name in jn:
        j = m.joint(name)
        print(f"  {name}: type={int(j.type[0])} limited={int(m.jnt_limited[j.id])} range={m.jnt_range[j.id]} "
              f"qposadr={int(j.qposadr[0])} solreflimit={m.jnt_solref[j.id]} solimplimit={m.jnt_solimp[j.id]} "
              f"stiffness={float(m.jnt_stiffness[j.id]):.3g} springref={float(m.qpos_spring[j.qposadr[0]]):.3g} damping={float(m.dof_damping[j.dofadr[0]]):.3g}")
    print("  opt.timestep", m.opt.timestep, "integrator", int(m.opt.integrator), "cone", int(m.opt.cone),
          "solver", int(m.opt.solver), "iterations", int(m.opt.iterations), "frame_skip", env.frame_skip)
    pol = ENV_POLICY_MAP[task]()
    for i in range(n):
        env.set_task(mt.train_tasks[i])
        obs, _ = env.reset()
        qs, succ, first = [], [], None
        for t in range(500):
            a = pol.get_action(obs)
            obs, r, term, trunc, info = env.step(a)
            qs.append([float(d.joint(nm).qpos[0]) for nm in jn])
            succ.append(info["success"])
            if info["success"] and first is None:
                first = t + 1
        qs = np.array(qs)
        print(f"  layout {i}: first_success={first} any={max(succ):.0f} final={succ[-1]:.0f} "
              f"q_min={qs.min(0)} q_max={qs.max(0)} q_final={qs[-1]}")


if __name__ == "__main__":
    for t in (sys.argv[1:] or TASKS):
        main(t)
