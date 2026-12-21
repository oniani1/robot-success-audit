from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
import time

import metaworld
import mujoco as mj
import numpy as np

POLICIES = Path("../learning/no-clock")
CACHE = Path("cache")
TASK = "basketball-v3"
JOBS = list(product(("center", "script"), range(5), (9017, 9018)))


def run(job):
    start_time = time.perf_counter()
    arm, fit, seed = job
    with np.load(POLICIES / f"{arm}-{fit}.npz") as params:
        w, b, u, c, v, d = (params[f"arr_{i}"] for i in range(6))
    suite = metaworld.MT1(TASK, seed=seed)
    env = suite.train_classes[TASK]()
    m, live = env.model, env.data
    assert len(suite.train_tasks) == 50 and env.reward_function_version == "v2"
    assert m.opt.integrator == mj.mjtIntegrator.mjINT_EULER
    assert m.opt.timestep == .0025 and env.frame_skip == 5
    ball, left, right = [m.geom(g).id for g in ("objGeom", "leftpad_geom", "rightpad_geom")]
    rim = set(np.flatnonzero((m.geom_bodyid == m.body("hooplink").id) &
                             (m.geom_type == mj.mjtGeom.mjGEOM_CAPSULE)))
    assert len(rim) == 8 and m.geom_size[ball,0] == .03
    shadow = mj.MjData(m)
    spec = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(m, spec))
    force = np.empty(6)
    starts = []
    obs = np.zeros((50,501,6))
    ticks = np.zeros((50,2501,4))
    x = np.zeros(9, np.float32)
    for i, task in enumerate(suite.train_tasks):
        env.set_task(task)
        o, _ = env.reset(seed=seed+i)
        starts.append(o.copy())
        assert np.array_equal(o[-3:], live.body("hooplink").xpos) and o[-1] == .25
        assert np.allclose(live.geom_xpos[list(rim)].mean(0), o[-3:]-[0,0,.001], atol=1e-14, rtol=0)
        obs[i,0,:3] = o[4:7]
        for t in range(500):
            x[:3] = (o[:3]-o[4:7])*10
            x[3:6] = (o[4:7]-o[-3:])*5
            x[6:9] = o[3], 5*o[2], 0
            h = np.maximum(w @ x + b, 0)
            action = np.clip(v @ np.maximum(u @ h + c, 0) + d, -1, 1)
            assert env.action_space.contains(action)
            mj.mj_getState(m, live, state, spec)
            o, reward, term, trunc, info = env.step(action)
            assert not term and trunc == (t == 499) and not env._did_see_sim_exception
            assert np.array_equal(o[-3:], starts[-1][-3:])
            pads = 0
            for j, contact in enumerate(live.contact):
                a, g = contact.geom1, contact.geom2
                if ball in (a,g) and a+g-ball in (left,right) and contact.efc_address >= 0:
                    mj.mj_contactForce(m,live,j,force)
                    if force[0] > 0:
                        pads |= 1 if a+g-ball == left else 2
            obs[i,t+1] = *o[4:7], reward, info["success"], pads == 3

            # Replay only in separate data. Euler geometry is from BEFORE each integration.
            mj.mj_setState(m, shadow, state, spec)
            shadow.ctrl[:] = live.ctrl
            shadow.mocap_pos[:] = live.mocap_pos
            shadow.mocap_quat[:] = live.mocap_quat
            for k in range(t*5,t*5+5):
                mj.mj_step(m, shadow)
                ticks[i,k,:3] = shadow.geom_xpos[ball]
                mask = 0
                for contact in shadow.contact:
                    a, g = contact.geom1, contact.geom2
                    if ball in (a,g):
                        mask |= 1 if a+g-ball in rim else 2
                ticks[i,k,3] = mask
            assert np.array_equal(shadow.qpos,live.qpos) and np.array_equal(shadow.qvel,live.qvel)
        ticks[i,-1,:3] = live.geom_xpos[ball]
        for contact in live.contact:
            a, g = contact.geom1, contact.geom2
            if ball in (a,g):
                ticks[i,-1,3] = int(ticks[i,-1,3]) | (1 if a+g-ball in rim else 2)
        assert np.array_equal(ticks[i,::5,:3], obs[i,:,:3])
    env.close()
    np.savez(CACHE / f"{arm}-{fit}-{seed}.npz", starts=starts, obs=obs, ticks=ticks)
    print(*job, round(time.perf_counter()-start_time,1), flush=True)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run, JOBS))
