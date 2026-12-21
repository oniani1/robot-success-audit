"""Dial Turn ("Rotate a dial 180 degrees"): which dial angles does the success predicate accept, and how far does the expert turn?"""
import sys

import numpy as np


def main(n=50, seed=7):
    import metaworld
    import mujoco
    from metaworld.policies import ENV_POLICY_MAP
    mt = metaworld.MT1("dial-turn-v3", seed=seed)
    env = mt.train_classes["dial-turn-v3"]()
    env.set_task(mt.train_tasks[0])
    env.reset()
    m, d = env.model, env.data
    adr = int(m.joint("knob_Joint_1").qposadr[0])
    q0 = d.qpos.copy()
    ok = []
    grid = np.radians(np.arange(-180, 180.5, 0.5))
    for th in grid:
        d.qpos[:] = q0
        d.qpos[adr] = th
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        _, info = env.evaluate_state(env._get_obs(), np.zeros(4, dtype=np.float32))
        ok.append(bool(info["success"]))
    ok = np.array(ok)
    acc = np.degrees(grid[ok])
    print(f"accepted |angle| range: {np.abs(acc).min():.1f} .. {np.abs(acc).max():.1f} deg "
          f"(fraction of a full turn accepted: {ok.mean():.3f})")
    pol = ENV_POLICY_MAP["dial-turn-v3"]()
    firsts, finals, maxabs, fs = [], [], [], []
    for t in mt.train_tasks[:n]:
        env.set_task(t)
        obs, _ = env.reset()
        first = None
        qs = []
        for k in range(500):
            obs, r, term, trunc, info = env.step(pol.get_action(obs))
            qs.append(float(d.qpos[adr]))
            if info["success"] and first is None:
                first = np.degrees(qs[-1])
        firsts.append(first if first is not None else np.nan)
        finals.append(np.degrees(qs[-1]))
        maxabs.append(np.degrees(np.max(np.abs(qs))))
        fs.append(int(info["success"]))
    firsts, finals, maxabs = map(np.array, (firsts, finals, maxabs))
    print(f"expert, {n} layouts: angle at first success median {np.nanmedian(firsts):.1f} deg "
          f"[{np.nanmin(firsts):.1f}, {np.nanmax(firsts):.1f}]; final angle median {np.median(finals):.1f} deg "
          f"[{finals.min():.1f}, {finals.max():.1f}]; max |angle| median {np.median(maxabs):.1f}; final success {np.mean(fs):.2f}; "
          f"layouts ending with |angle| >= 170 deg: {(np.abs(finals) >= 170).sum()}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50)
