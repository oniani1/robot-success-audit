"""Render the constructed Square never-release state at the step where the
unmodified checker first credits the nut while both fingerpads still hold it.

Usage: python -B fig_square.py <demo>
Writes figures/square_<demo>_credited_while_held.png
"""
import os
import sys

import h5py
import numpy as np
import pandas as pd
from PIL import Image

from common import OUT_ROOT, Probe, dataset_path, make_env, reset_to
from continue_demos import gripper_state
from render import Cam, label, side_by_side

FIG = os.path.join(os.path.dirname(OUT_ROOT), "figures")


def main(demo):
    env, _ = make_env("square")
    raw = env.env
    f = h5py.File(dataset_path("square"), "r")
    nr = pd.read_csv(os.path.join(OUT_ROOT, "square_never_release.csv")).set_index("demo")
    t_rel = int(nr.loc[demo, "start_state"])
    g = f["data"][demo]
    states, actions = g["states"][()], g["actions"][()]
    reset_to(env, states[0], g.attrs["model_file"])
    p = Probe(env, "square")
    cam = Cam(raw, 1000, 900)
    reset_to(env, states[t_rel])
    raw.robots[0].gripper.current_action = gripper_state(actions[:t_rel], 0)
    raw.robots[0].controller.update(force=True)
    raw.robots[0].controller.reset_goal()
    for s in range(60):
        a = np.zeros(7)
        a[2] = -0.3
        a[6] = 1.0
        raw.step(a)
        pairs = [tuple(x) for x in p.contacts()]
        both = all(p.touching(pairs, {gid}, p.obj_geoms["nut"]) for gid in p.pad_geoms[0])
        if raw._check_success() and both:
            break
    nut = p.obj_pos("nut")
    d = float(np.linalg.norm(p.eef() - nut))
    h = float(nut[2] - raw.table_offset[2])
    look = 0.5 * (nut + p.eef())
    a = cam.shot(look, 0.45, 150, -12)
    b = cam.shot(look, 0.45, 240, -30)
    a = label(a, [f"Square (NutAssemblySquare), constructed from PH {demo}",
                  "gripper closed on the handle, never opened",
                  f"_check_success() = True, both fingerpads touching the nut",
                  f"gripper site {d * 100:.1f} cm from nut centre (proxy: > 4.24 cm = 'released')",
                  f"nut centre {h * 100:.1f} cm above table (on_peg: < 5 cm)"], 22)
    b = label(b, ["same state, second view"], 22)
    out = side_by_side([a, b])
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, f"square_{demo}_credited_while_held.png")
    Image.fromarray(out).save(path)
    print("wrote", path, out.shape, "step", s + 1)


if __name__ == "__main__":
    main(sys.argv[1])
