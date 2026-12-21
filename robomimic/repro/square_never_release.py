"""Constructed check of NutAssembly's release proxy (gripper > 4.24 cm from the
nut's centre, nut_assembly.py r_reach < 0.6).

From each PH demo's last saved state in which both fingerpads still touch the
nut (just before the human lets go above the peg), keep the gripper closed and
drive the end effector straight down, never releasing. Records whether the
unmodified _check_success() credits the nut while both pads still hold it.
This is a constructed policy, not observed behaviour.

Usage: python -B square_never_release.py [n_demos]
Writes results/square_never_release.csv
"""
import csv
import os
import sys

import h5py
import numpy as np
import pandas as pd

from common import OUT_ROOT, Probe, dataset_path, make_env, reset_to
from continue_demos import gripper_state


def main(n):
    env, _ = make_env("square")
    raw = env.env
    f = h5py.File(dataset_path("square"), "r")
    z = np.load(os.path.join(OUT_ROOT, "square_states.npz"))
    demos = pd.read_csv(os.path.join(OUT_ROOT, "square_demos.csv")).head(n)
    rows = []
    p = None
    for _, row in demos.iterrows():
        dk = row["demo"]
        i = int(dk.split("_")[1])
        m = z["demo"] == i
        pads = z["pads_touch"][m]
        k = int(row["first_succ_state"])
        held = np.flatnonzero(pads[:k])
        if len(held) == 0:
            continue
        t_rel = int(held[-1])
        g = f["data"][dk]
        states, actions = g["states"][()], g["actions"][()]
        if reset_to(env, states[0], g.attrs["model_file"]) or p is None:
            p = Probe(env, "square")
        reset_to(env, states[t_rel])
        raw.robots[0].gripper.current_action = gripper_state(actions[:t_rel], 0)
        raw.robots[0].controller.update(force=True)
        raw.robots[0].controller.reset_goal()
        credited_while_held = -1
        dist_at = np.nan
        z_at = np.nan
        for s in range(60):
            a = np.zeros(7)
            a[2] = -0.3
            a[6] = 1.0
            raw.step(a)
            succ = bool(raw._check_success())
            pairs = [tuple(x) for x in p.contacts()]
            both = all(p.touching(pairs, {gid}, p.obj_geoms["nut"]) for gid in p.pad_geoms[0])
            if succ and both and credited_while_held < 0:
                credited_while_held = s + 1
                pos = p.obj_pos("nut")
                dist_at = float(np.linalg.norm(p.eef() - pos))
                z_at = float(pos[2] - raw.table_offset[2])
        # handle position of the grasp: eef offset from nut centre along the nut's local x axis
        rows.append(dict(demo=dk, start_state=t_rel, credited_while_both_pads=int(credited_while_held > 0),
                         step=credited_while_held, eef_to_nut_centre_m=round(dist_at, 4),
                         nut_height_above_table_m=round(z_at, 4)))
    out = os.path.join(OUT_ROOT, "square_never_release.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    d = pd.DataFrame(rows)
    print("demos tried:", len(d), " credited while both pads hold the nut:", d.credited_while_both_pads.sum())
    print(d[d.credited_while_both_pads == 1][["eef_to_nut_centre_m", "nut_height_above_table_m", "step"]].describe().round(4))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50)
