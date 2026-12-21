"""Does success on articulated tasks depend on driving the part through its own joint stop?

For each task: the part's object joint, its declared (compiled) range, and the
set of joint values that satisfy the success predicate (kinematic sweep, hand
parked away). Then the official scripted expert on 100 MT1 layouts (seeds 7, 8)
under several physics conditions:
  default     Meta-World as shipped (dt = 2.5 ms, frame_skip 5, solreflimit 0.02)
  stiff       object-joint limit stiffened: solreflimit = (2*dt, 1), solimplimit = (0.99, 0.999, 0.001)
  halfdt      default parameters, dt = 1.25 ms, frame_skip 10 (same 12.5 ms control period)
Per episode: any-step / final success, first-success step, joint value at first
success, most extreme joint value, final joint value.

Usage: python limit_dependence.py OUT.csv task1,task2,... [conditions] [n_layouts]
"""
import csv
import sys

import mujoco
import numpy as np

ARM = {"right_j0", "right_j1", "right_j2", "right_j3", "right_j4", "right_j5", "right_j6", "r_close", "l_close"}


def obj_joints(m):
    out = []
    for j in range(m.njnt):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        if n not in ARM and m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE):
            out.append(j)
    return out


def main_joint(task, m):
    """Joint id of the articulated part (first non-arm hinge/slide joint)."""
    pref = {"hammer-v3": "NailSlideJoint"}
    if task in pref:
        return m.joint(pref[task]).id
    return obj_joints(m)[0]


def apply_condition(env, cond, jid):
    m = env.model
    if cond == "stiff":
        m.jnt_solref[jid] = [2 * m.opt.timestep, 1.0]
        m.jnt_solimp[jid] = [0.99, 0.999, 0.001, 0.5, 2.0]
    elif cond == "halfdt":
        m.opt.timestep = 0.00125
        env.frame_skip = 10
    elif cond == "default":
        pass
    else:
        raise ValueError(cond)


def kinematic_band(env, jid, n=4001):
    """Joint values (over a wide sweep) at which the success predicate holds, hand parked far away."""
    m, d = env.model, env.data
    adr = int(m.jnt_qposadr[jid])
    lo, hi = m.jnt_range[jid]
    span = hi - lo
    if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE:
        grid = np.linspace(-2 * np.pi, 2 * np.pi, n)
    else:
        grid = np.linspace(lo - 1.5 * span, hi + 1.5 * span, n)
    q0 = d.qpos.copy()
    v0 = d.qvel.copy()
    mocap0 = d.mocap_pos.copy()
    ok = np.zeros(n, dtype=bool)
    for k, q in enumerate(grid):
        qq = q0.copy()
        qq[adr] = q
        d.qpos[:] = qq
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        obs = env._get_obs()
        _, info = env.evaluate_state(obs, np.zeros(4, dtype=np.float32))
        ok[k] = bool(info["success"])
    d.qpos[:] = q0
    d.qvel[:] = v0
    d.mocap_pos[:] = mocap0
    mujoco.mj_forward(m, d)
    sel = grid[ok]
    in_range = ok & (grid >= lo - 1e-9) & (grid <= hi + 1e-9)
    return (float(lo), float(hi), (float(sel.min()) if sel.size else None),
            (float(sel.max()) if sel.size else None), bool(in_range.any()))


def run(task, cond, n_layouts=100, seeds=(7, 8)):
    import metaworld
    from metaworld.policies import ENV_POLICY_MAP
    layouts = []
    for s in seeds:
        mt = metaworld.MT1(task, seed=s)
        layouts += [(s, i, t) for i, t in enumerate(mt.train_tasks)]
        cls = mt.train_classes[task]
    layouts = layouts[:n_layouts]
    env = cls()
    env.set_task(layouts[0][2])
    env.reset()
    jname = main_joint(task, env.model)
    band = kinematic_band(env, jname)
    apply_condition(env, cond, jname)
    adr = int(env.model.jnt_qposadr[jname])
    lo, hi = band[0], band[1]
    pol = ENV_POLICY_MAP[task]()
    rows = []
    for (s, i, t) in layouts:
        env.set_task(t)
        obs, _ = env.reset()
        q0 = float(env.data.qpos[adr])
        qs = np.zeros(500)
        succ = np.zeros(500, dtype=bool)
        rew = np.zeros(500)
        for k in range(500):
            obs, r, term, trunc, info = env.step(pol.get_action(obs))
            qs[k] = env.data.qpos[adr]
            succ[k] = bool(info["success"])
            rew[k] = r
        first = int(np.argmax(succ)) if succ.any() else -1
        beyond = np.maximum(lo - qs, qs - hi)  # >0 when outside declared range
        rows.append(dict(
            task=task, cond=cond, seed=s, idx=i, joint=(mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_JOINT, jname) or f"jid{jname}"), lo=lo, hi=hi,
            succ_band_lo=band[2], succ_band_hi=band[3], success_reachable_within_range=int(band[4]),
            q_init=q0, succ_any=int(succ.any()), succ_final=int(succ[-1]),
            first_success=(first + 1 if first >= 0 else -1),
            q_at_first=(float(qs[first]) if first >= 0 else None),
            beyond_at_first=(float(beyond[first]) if first >= 0 else None),
            q_min=float(qs.min()), q_max=float(qs.max()), q_final=float(qs[-1]),
            max_beyond=float(beyond.max()), steps_beyond=int((beyond > 1e-4).sum()),
            n_success_steps=int(succ.sum()), ret=float(rew.sum()),
        ))
    env.close()
    return rows


def _job(args):
    return run(*args)


def main():
    out = sys.argv[1]
    tasks = sys.argv[2].split(",")
    conds = sys.argv[3].split(",") if len(sys.argv) > 3 else ["default", "stiff", "halfdt"]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    nw = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    jobs = [(t, c, n) for t in tasks for c in conds]
    w = None
    with open(out, "w", newline="") as f:
        if nw > 1:
            from multiprocessing import Pool
            it = Pool(nw).imap(_job, jobs)
        else:
            it = map(_job, jobs)
        for rows in it:
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
            w.writerows(rows)
            f.flush()
            r0 = rows[0]
            sa = np.mean([r["succ_any"] for r in rows])
            sf = np.mean([r["succ_final"] for r in rows])
            mb = np.median([r["max_beyond"] for r in rows])
            print(f"{r0['task']:30s} {r0['cond']:8s} range=[{r0['lo']:.3f},{r0['hi']:.3f}] "
                  f"succ_q=[{r0['succ_band_lo']},{r0['succ_band_hi']}] in_range={r0['success_reachable_within_range']} "
                  f"any={sa:.2f} final={sf:.2f} median_max_beyond={mb:.4f}", flush=True)


if __name__ == "__main__":
    main()
