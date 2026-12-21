"""Final frame of a lever-pull episode in which the expert winds the lever about 300 deg (MT1 seed 7, layout 1)."""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from render_lever_button import W, H, make_env, cam, snap


def main(fig_dir, idx=1):
    from metaworld.policies import ENV_POLICY_MAP
    env = make_env("lever-pull-v3", seed=7, idx=idx)
    m, d = env.model, env.data
    adr = int(m.joint("LeverAxis").qposadr[0])
    obs, _ = env.reset()
    axle = np.array(m.body("lever").pos) + np.array([0.12, 0.0, 0.25])
    camera = cam(axle + np.array([0.0, -0.02, -0.02]), 1.05, 180.0, -12.0)
    r = mujoco.Renderer(m, H, W)
    pol = ENV_POLICY_MAP["lever-pull-v3"]()
    qs, succ = [], []
    for k in range(500):
        obs, rew, term, trunc, info = env.step(pol.get_action(obs))
        qs.append(float(d.qpos[adr]))
        succ.append(int(info["success"]))
    Image.fromarray(snap(r, env, camera)).save(Path(fig_dir) / f"lever_spin_layout{idx}_step500.png")
    first = succ.index(1) + 1 if 1 in succ else -1
    lab = f"layout {idx}, step 500: q = {qs[-1]:+.2f} rad ({np.degrees(qs[-1]):.0f} deg), success = {succ[-1]} (first success at step {first})"
    (Path(fig_dir) / f"lever_spin_layout{idx}.json").write_text(json.dumps(lab))
    print(lab, "min q", min(qs))
    r.close()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
