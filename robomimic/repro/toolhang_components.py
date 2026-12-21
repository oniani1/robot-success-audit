"""ToolHang: which sub-condition of the unmodified checker fails after first
credit, when every robot geom is made non-colliding ('ghost') and the scene
runs on for 2 s. Re-evaluates the sub-conditions of tool_hang.py
_check_tool_on_frame / _check_frame_assembled with the same formulas.

Usage: python -B toolhang_components.py [demo,demo,...]   (default: every demo)
Writes results/tool_hang_ghost_components.csv
"""
import csv
import os
import sys

import h5py
import numpy as np
import pandas as pd

from common import OUT_ROOT, Probe, dataset_path, make_env, reset_to
from continue_demos import restore
from robosuite.utils.sim_utils import check_contact


def parts(raw):
    pads = [raw.robots[0].gripper.important_geoms["left_fingerpad"], raw.robots[0].gripper.important_geoms["right_fingerpad"]]
    pad_contact = any(check_contact(raw.sim, gg, raw.tool.contact_geoms) for gg in pads)
    holes = ["tool_hole1_hc_{}".format(i) for i in range(raw.tool_args["ngeoms"])]
    hook_contact = check_contact(raw.sim, holes, "frame_horizontal_frame")
    sx = raw.sim.data.site_xpos
    hook_end = sx[raw.obj_site_id["frame_hang_site"]]
    v = sx[raw.obj_site_id["frame_intersection_site"]] - hook_end
    L = np.linalg.norm(v)
    v = v / L
    c = sx[raw.obj_site_id["tool_hole1_center"]] - hook_end
    dot = float(np.dot(c, v))
    ortho = float(np.linalg.norm(c - dot * v))
    close = ortho < raw.tool_args["inner_radius_1"] - raw.frame_args["frame_thickness"] / 2.0
    g2 = raw.tool_args["ngeoms"] // 2
    gp = raw.sim.data.geom_xpos
    g1v = gp[raw.obj_geom_id["tool_hole1_hc_0"]] - hook_end
    g2v = gp[raw.obj_geom_id["tool_hole1_hc_{}".format(g2)]] - hook_end
    between = float(np.dot(np.cross(g1v, v), np.cross(g2v, v))) < 0
    frac = dot / L
    return dict(frame_ok=int(raw._check_frame_assembled()), pad_contact=int(pad_contact), hook_contact=int(hook_contact),
                hole_close=int(close), hole_between=int(between), insert_frac=round(frac, 3),
                inserted=int(0.05 < frac < 1.0), succ=int(raw._check_success()))


def main(sel):
    env, _ = make_env("tool_hang")
    raw = env.env
    f = h5py.File(dataset_path("tool_hang"), "r")
    d = pd.read_csv(os.path.join(OUT_ROOT, "tool_hang_demos.csv")).set_index("demo")
    rows = []
    p = None
    for dk in sel or list(d.index):
        g = f["data"][dk]
        states, actions = g["states"][()], g["actions"][()]
        k = int(d.loc[dk, "first_succ_state"])
        if reset_to(env, states[0], g.attrs["model_file"]) or p is None:
            p = Probe(env, "tool_hang")
        restore(env, p, states, actions, k, None)
        m = raw.sim.model._model
        ids = np.array(sorted(set().union(*p.robot_geoms)))
        col = (m.geom_contype[ids].copy(), m.geom_conaffinity[ids].copy())
        m.geom_contype[ids] = 0
        m.geom_conaffinity[ids] = 0
        raw.sim.forward()
        r0 = parts(raw)
        z0 = p.obj_pos("tool").copy()
        for s in range(40):
            a = np.zeros(7)
            a[6] = -1.0
            raw.step(a)
        r1 = parts(raw)
        m.geom_contype[ids], m.geom_conaffinity[ids] = col
        raw.sim.forward()
        row = dict(demo=dk, k=k)
        row.update({f"k_{a}": b for a, b in r0.items()})
        row.update({f"end_{a}": b for a, b in r1.items()})
        row["tool_dz_mm"] = round(float((p.obj_pos("tool")[2] - z0[2]) * 1000), 2)
        rows.append(row)
    out = os.path.join(OUT_ROOT, "tool_hang_ghost_components.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    df = pd.DataFrame(rows)
    bad = df[df.end_succ == 0]
    print("demos:", len(df), " credited 2 s after ghosting:", int(df.end_succ.sum()))
    print("failed sub-conditions at 2 s among the", len(bad), "lost:")
    for c in ["end_frame_ok", "end_hook_contact", "end_hole_close", "end_hole_between", "end_inserted", "end_pad_contact"]:
        print(f"  {c}: {int((bad[c] == (1 if c == 'end_pad_contact' else 0)).sum())} failing")
    print(bad[["demo", "k_insert_frac", "end_insert_frac", "end_hook_contact", "end_hole_close", "end_hole_between", "end_frame_ok", "tool_dz_mm"]].to_string())


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else None)
