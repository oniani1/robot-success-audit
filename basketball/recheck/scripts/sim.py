"""Stock-stepping replays with exact 2.5 ms tick reconstruction on a shadow MjData.

The live environment is stepped only through the unmodified env.step(). Before each step the full
integration state is copied; after the step the shadow MjData replays the same five physics ticks
with the controls and mocap targets the live step used, and every tick is recorded. The shadow's
end state is asserted bit-identical to the live state, so the recorded ticks are the ones the
stock simulation went through.

Nothing from the study code is imported. The policy forward pass is re-implemented from
learning/model.py; the scripted branches are re-implemented from basketball-check/audit.py.
"""
import os

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_k] = "1"

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import metaworld
import mujoco as mj
import numpy as np
from metaworld.policies import ENV_POLICY_MAP

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "out"
CACHE = OUT / "cache"
NAME = "basketball-v3"

# tick flag bits
RIM, PAD_L, PAD_R, ROBOT_OTHER, ENV_OTHER = 1, 2, 4, 8, 16


def load_net(folder, label, fit):
    with np.load(folder / f"{label}-{fit}.npz") as f:
        return [f[f"arr_{i}"] for i in range(6)]


def make_learned(net, clock=True):
    w, b, u, c, v, d = net

    def act(o, t):
        tt = t if clock else 0
        x = np.concatenate(((o[:3] - o[4:7]) * 10, (o[4:7] - o[-3:]) * 5, o[3:4], o[2:3] * 5,
                            [tt / 100])).astype(np.float32)
        h = np.maximum(w @ x + b, 0)
        return np.clip(v @ np.maximum(u @ h + c, 0) + d, -1, 1)

    return act


def scripted_action(policy, obs, mode, elapsed):
    """Branches of basketball-check/audit.py action(), re-typed."""
    if not elapsed or mode == "script":
        return policy.get_action(obs)
    if mode == "retreat":
        return np.r_[25 * (np.array([0., .55, .38]) - obs[:3]), .6]
    if mode == "center" and elapsed <= 60:
        return np.r_[12 * (obs[-3:] + [0., 0., .108] - obs[4:7]), .6]
    return np.array([0., 0., 0., -1.])


class Geoms:
    def __init__(self, m):
        self.ball = m.geom("objGeom").id
        self.left = m.geom("leftpad_geom").id
        self.right = m.geom("rightpad_geom").id
        hoop = m.body("hooplink").id
        self.rim = set(np.flatnonzero((m.geom_bodyid == hoop) & (m.geom_type == mj.mjtGeom.mjGEOM_CAPSULE)).tolist())
        base = m.body("base").id
        self.robot = set(np.flatnonzero(m.body_rootid[m.geom_bodyid] == base).tolist())
        assert len(self.rim) == 8 and self.left in self.robot and self.right in self.robot


def contacts(m, d, G, force):
    flags, fl, fr, depth = 0, 0.0, 0.0, 0.0
    for j in range(d.ncon):
        c = d.contact[j]
        if c.geom1 != G.ball and c.geom2 != G.ball:
            continue
        other = c.geom1 + c.geom2 - G.ball
        if other in G.rim:
            flags |= RIM
            depth = max(depth, -c.dist)
        elif other == G.left or other == G.right:
            flags |= PAD_L if other == G.left else PAD_R
            if c.efc_address >= 0:
                mj.mj_contactForce(m, d, j, force)
                if other == G.left:
                    fl += force[0]
                else:
                    fr += force[0]
        elif other in G.robot:
            flags |= ROBOT_OTHER
        else:
            flags |= ENV_OTHER
    return flags, fl, fr, depth


def episode(env, task, seed, idx, policy_step, shadow, G, spec, state, force):
    """policy_step(obs, t, first) -> action. t is zero-based; first is the 1-based first success step or 0."""
    m, live = env.model, env.data
    env.set_task(task)
    o, _ = env.reset(seed=seed + idx)
    start = o.copy()
    ticks = np.zeros((2501, 3))
    tflag = np.zeros(2501, np.uint8)
    tforce = np.zeros((2501, 2))
    tdepth = np.zeros(2501)
    obs = np.zeros((501, 3))
    oflag = np.zeros(501, np.uint8)
    oforce = np.zeros((501, 2))
    rew = np.zeros(501)
    succ = np.zeros(501, bool)
    acts = np.zeros((501, 4))
    qpos = np.zeros((501, m.nq))
    obs[0] = o[4:7]
    qpos[0] = live.qpos
    first = 0
    for t in range(500):
        a = policy_step(o, t, first)
        acts[t + 1] = a
        mj.mj_getState(m, live, state, spec)
        o, r, term, trunc, info = env.step(a)
        assert not term and trunc == (t == 499) and not env._did_see_sim_exception
        obs[t + 1] = o[4:7]
        rew[t + 1] = r
        succ[t + 1] = bool(info["success"])
        qpos[t + 1] = live.qpos
        if succ[t + 1] and not first:
            first = t + 1
        oflag[t + 1], oforce[t + 1, 0], oforce[t + 1, 1], _ = contacts(m, live, G, force)
        mj.mj_setState(m, shadow, state, spec)
        shadow.ctrl[:] = live.ctrl
        shadow.mocap_pos[:] = live.mocap_pos
        shadow.mocap_quat[:] = live.mocap_quat
        for k in range(5 * t, 5 * t + 5):
            mj.mj_step(m, shadow)
            # Euler: geometry, contacts and solved forces refer to the state before this integration.
            ticks[k] = shadow.geom_xpos[G.ball]
            tflag[k], tforce[k, 0], tforce[k, 1], tdepth[k] = contacts(m, shadow, G, force)
        assert np.array_equal(shadow.qpos, live.qpos) and np.array_equal(shadow.qvel, live.qvel)
    ticks[2500] = live.geom_xpos[G.ball]
    tflag[2500], tforce[2500, 0], tforce[2500, 1], tdepth[2500] = contacts(m, live, G, force)
    assert np.array_equal(ticks[::5], obs)
    return dict(start=start, ticks=ticks, tflag=tflag, tforce=tforce, tdepth=tdepth, obs=obs, oflag=oflag,
                oforce=oforce, rew=rew, succ=succ, acts=acts, qpos=qpos)


def run(job):
    kind, label, fit, seed = job
    t0 = time.perf_counter()
    bench = metaworld.MT1(NAME, seed=seed)
    env = bench.train_classes[NAME]()
    m = env.model
    assert m.opt.integrator == mj.mjtIntegrator.mjINT_EULER and m.opt.timestep == .0025 and env.frame_skip == 5
    G = Geoms(m)
    shadow = mj.MjData(m)
    spec = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(m, spec))
    force = np.empty(6)
    out = []
    for idx, task in enumerate(bench.train_tasks):
        if kind == "clock":
            act = make_learned(load_net(ROOT / "learning", label, fit), clock=True)
            step = lambda o, t, first: act(o, t)
        elif kind == "noclock":
            act = make_learned(load_net(ROOT / "learning/no-clock", label, fit), clock=False)
            step = lambda o, t, first: act(o, t)
        elif kind == "pilot":
            pol = ENV_POLICY_MAP[NAME]()
            mode = label
            # elapsed is measured from the first success step, exactly as audit.py: t is 1-based there
            step = lambda o, t, first: np.clip(scripted_action(pol, o, mode, (t + 1) - first if first else 0), -1., 1.)
        else:
            raise ValueError(kind)
        out.append(episode(env, task, seed, idx, step, shadow, G, spec, state, force))
    env.close()
    CACHE.mkdir(parents=True, exist_ok=True)
    keys = out[0].keys()
    np.savez_compressed(CACHE / f"{kind}-{label}-{fit}-{seed}.npz", **{k: np.stack([e[k] for e in out]) for k in keys})
    print(job, "success", sum(e["succ"].any() for e in out), f"{time.perf_counter() - t0:.0f}s", flush=True)
    return job


def jobs_for(which):
    if which == "clock":
        return [("clock", s, f, seed) for s in ("script", "center") for f in range(5) for seed in (9017, 9018)]
    if which == "clock-minari":
        return [("clock", "minari", f, seed) for f in range(5) for seed in (9017, 9018)]
    if which == "noclock":
        return [("noclock", s, f, seed) for s in ("script", "center") for f in range(5) for seed in (9017, 9018)]
    if which == "pilot":
        return [("pilot", mode, 0, seed) for mode in ("script", "retreat", "release", "center") for seed in (42, 2026)]
    if which == "subset":
        return [("clock", s, f, 9017) for s in ("script", "center") for f in (0, 3)]
    raise ValueError(which)


if __name__ == "__main__":
    which = sys.argv[1]
    jobs = jobs_for(which)
    todo = [j for j in jobs if not (CACHE / f"{j[0]}-{j[1]}-{j[2]}-{j[3]}.npz").exists()]
    print(len(todo), "jobs", flush=True)
    with ProcessPoolExecutor(min(4, len(todo) or 1)) as pool:
        list(pool.map(run, todo))
