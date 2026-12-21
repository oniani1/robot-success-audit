"""ToolHang figures: per-step credit raster of every PH demo whose credit is
lost after the first credit, and, for chosen demos, the first credited state
next to the same scene 2 s later with the robot made non-colliding.

Usage: python -B fig_toolhang.py <demo> [<demo> ...]
Writes figures/toolhang_transient_raster.png (+ .csv) and figures/toolhang_<demo>_credit_then_slide.png
"""
import csv
import os
import sys

import h5py
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from common import OUT_ROOT, Probe, dataset_path, make_env, reset_to  # noqa: E402
from render import Cam, label, side_by_side  # noqa: E402

FIG = os.path.join(os.path.dirname(OUT_ROOT), "figures")


def frames(demo, az=180, el=-12, dist=0.55):
    """First credited saved state of a PH demo and the same scene 2 s later with
    every robot geom made non-colliding (ghost), as in continue_demos.py."""
    from continue_demos import restore
    from toolhang_components import parts
    env, _ = make_env("tool_hang")
    raw = env.env
    f = h5py.File(dataset_path("tool_hang"), "r")
    d = pd.read_csv(os.path.join(OUT_ROOT, "tool_hang_demos.csv")).set_index("demo")
    g = f["data"][demo]
    states, actions = g["states"][()], g["actions"][()]
    k = int(d.loc[demo, "first_succ_state"])
    reset_to(env, states[0], g.attrs["model_file"])
    p = Probe(env, "tool_hang")
    cam = Cam(raw, 1000, 900)
    restore(env, p, states, actions, k, None)
    q0 = parts(raw)
    assert q0["succ"] == 1
    look = raw.sim.data.site_xpos[raw.obj_site_id["frame_hang_site"]].copy()
    a = cam.shot(look, dist, az, el)
    m = raw.sim.model._model
    ids = np.array(sorted(set().union(*p.robot_geoms)))
    m.geom_contype[ids] = 0
    m.geom_conaffinity[ids] = 0
    raw.sim.forward()
    for _ in range(40):
        act = np.zeros(7)
        act[6] = -1.0
        raw.step(act)
    q1 = parts(raw)
    b = cam.shot(look, dist, az, el)
    a = label(a, [f"ToolHang PH {demo}, first credited saved state ({k})",
                  f"_check_success() = True; hook insertion {q0['insert_frac'] * 100:.1f}% (threshold 5%)",
                  "robomimic (terminate_on_success) would end the rollout here"], 22)
    b = label(b, ["same scene 2.0 s later, robot made non-colliding",
                  f"_check_success() = {bool(q1['succ'])}; hook insertion {q1['insert_frac'] * 100:.1f}%",
                  f"tool still touching hook: {bool(q1['hook_contact'])}"], 22)
    out = side_by_side([a, b])
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, f"toolhang_{demo}_credit_then_slide.png")
    Image.fromarray(out).save(path)
    print("wrote", path, out.shape)


def raster():
    z = np.load(os.path.join(OUT_ROOT, "tool_hang_states.npz"))
    d = pd.read_csv(os.path.join(OUT_ROOT, "tool_hang_demos.csv"))
    tr = d[d.lost_after_first == 1].copy()
    tr["idx"] = tr.demo.str.split("_").str[1].astype(int)
    tr["after"] = tr["T"] - tr["first_succ_state"]
    tr = tr.sort_values("after")
    rows = []
    pre, post = 5, 80
    mat = np.full((len(tr), pre + post), np.nan)
    for r, (_, row) in enumerate(tr.iterrows()):
        m = z["demo"] == row.idx
        s = z["succ"][m].astype(float)
        touch = z["robot_touch"][m]
        k = int(row.first_succ_state)
        for j in range(-pre, post):
            t = k + j
            if 0 <= t < len(s):
                mat[r, j + pre] = s[t]
                rows.append(dict(demo=row.demo, rel_step=j, state=t, credited=int(s[t]), robot_touch_tool=int(touch[t])))
    fig, ax = plt.subplots(figsize=(12, 7), dpi=110)
    cmap = matplotlib.colors.ListedColormap(["#d95f02", "#1b9e77"])
    cmap.set_bad("#f2f2f2")
    ax.imshow(np.ma.masked_invalid(mat), aspect="auto", cmap=cmap, interpolation="nearest",
              extent=[-pre - .5, post - .5, len(tr) - .5, -.5])
    ax.axvline(-0.5, color="k", lw=1)
    ax.set_xlabel("env steps (20 Hz) after the first credited saved state")
    ax.set_ylabel("ToolHang PH demo (only the 43 of 200 that lose credit)")
    ax.set_yticks(range(len(tr)))
    ax.set_yticklabels(tr.demo, fontsize=6)
    ax.set_title("ToolHang PH: _check_success() per saved state after first credit\n"
                 "green = credited, orange = not credited, grey = demo already ended")
    fig.tight_layout()
    path = os.path.join(FIG, "toolhang_transient_raster.png")
    fig.savefig(path)
    with open(path.replace(".png", ".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


if __name__ == "__main__":
    raster()
    for demo in sys.argv[1:]:
        frames(demo)
