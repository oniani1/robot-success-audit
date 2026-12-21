"""Print the numbers quoted in REPORT.md from results/*.csv.

Usage: python -B summarize.py
"""
import os

import numpy as np
import pandas as pd

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def demos(task):
    p = os.path.join(R, f"{task}_demos.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    print(f"\n== {task}: {len(d)} PH demos")
    print(f"  stored r(s') labels reproduced from saved states: {d.label_agree.sum()}/{d.label_cmp.sum()}")
    print(f"  saved states after first credit (T-k): {d['T'].sub(d.first_succ_state).value_counts().sort_index().to_dict()}")
    print(f"  credit lost after first credit: {d.lost_after_first.sum()}  final saved state credited: {d.final_succ.sum()}"
          f"  stored last label 1: {(d.label_last_reward > .5).sum()}")
    print(f"  robot touching main object at first credit: {(d.robot_touch_at_k == 1).sum()}"
          f"  both pads: {(d.pads_touch_at_k == 1).sum()}")
    print(f"  object speed at first credit m/s: median {d.obj_speed_at_k.median():.3f}  "
          f"IQR {d.obj_speed_at_k.quantile(.25):.3f}-{d.obj_speed_at_k.quantile(.75):.3f}  "
          f">0.1 m/s: {(d.obj_speed_at_k > .1).sum()}")
    dz = (d.obj_z_at_k - d.obj_z_final) * 1000
    print(f"  height above last saved height at first credit mm: median {dz.median():.1f} max {dz.max():.1f}")


def cont(task, start):
    p = os.path.join(R, f"{task}_continue_{start}.csv")
    if not os.path.exists(p):
        return
    c = pd.read_csv(p)
    print(f"\n== {task} continuation from {start} credited state ({c.demo.nunique()} demos)")
    k = c.drop_duplicates("demo")
    print(f"  reconstructed credit at k: {k.recon_succ_k.sum()}  live env.step from k-1 credits: {k.live_succ_k.sum()}"
          f"  live-vs-saved object position error mm: median {k.live_step_obj_err_mm.median():.3f} max {k.live_step_obj_err_mm.max():.3f}")
    for mode, g in c.groupby("mode", sort=False):
        print(f"  {mode:5s}: credited at 1 s {g.succ_1s.sum()}/{len(g)}  at end {g.succ_end.sum()}/{len(g)}"
              f"  lost at some step {g.ever_fail.sum()}  obj dz median {g.obj_dz_mm.median():.1f} mm"
              f"  robot touching object at end {g.robot_touch_end.sum()}  away-start robot contact {g.away_start_touch.sum()}")


def policy(task):
    p = os.path.join(R, f"policy_{task}_episodes.csv")
    if not os.path.exists(p):
        return
    e = pd.read_csv(p)
    n = len(e)
    s = e[e.any_succ == 1]
    print(f"\n== BC-RNN {task}: {n} episodes, full horizon, no early termination")
    print(f"  any-step success (robomimic/DP rule): {e.any_succ.sum()}/{n}   final-step success: {e.final_succ.sum()}/{n}")
    print(f"  credited then lost at some later step: {s.lost_after_first.sum()}   credited but failed at final step: "
          f"{((e.any_succ == 1) & (e.final_succ == 0)).sum()}")
    print(f"  robot touching object at first credit: {(s.robot_touch_at_k == 1).sum()}  both pads: {(s.pads_touch_at_k == 1).sum()}")
    print(f"  robot touching at final step among final successes: {((e.final_succ == 1) & (e.robot_touch_end == 1)).sum()}"
          f"  pads at final: {((e.final_succ == 1) & (e.pads_touch_end == 1)).sum()}")


def toolhang_extra():
    c = os.path.join(R, "tool_hang_ghost_components.csv")
    h = os.path.join(R, "tool_hang_contacts_first.csv")
    g = os.path.join(R, "tool_hang_continue_first.csv")
    if os.path.exists(c):
        c = pd.read_csv(c)
        bad = c[c.end_succ == 0]
        print(f"\n== tool_hang hook insertion at first credit: min {c.k_insert_frac.min():.3f} median {c.k_insert_frac.median():.3f}"
              f" max {c.k_insert_frac.max():.3f} (threshold 0.05)")
        print(f"  2 s after ghosting: credited {int(c.end_succ.sum())}/{len(c)}; of the {len(bad)} lost, insertion < 5 %: "
              f"{int((bad.end_inserted == 0).sum())}, hole-hook contact lost: {int((bad.end_hook_contact == 0).sum())};"
              f" lost insertion range {bad.end_insert_frac.min():.3f}-{bad.end_insert_frac[bad.end_inserted == 0].max():.3f}")
    if os.path.exists(h) and os.path.exists(g):
        h = pd.read_csv(h)
        g = pd.read_csv(g)
        t = h[h.n_geoms > 0]
        print(f"\n== tool_hang robot-tool contact at first credit: {len(t)}/{len(h)}")
        print("  " + t.robot_tool_geoms.value_counts().to_string().replace("\n", "\n  "))
        f = -t.robot_lift_force_N
        print(f"  downward push on tool N: median {f.median():.2f} (x{(f / t.tool_weight_N).median():.1f} weight), max {f.max():.1f}")
        x = g[g["mode"] == "ghost"].merge(h[["demo", "n_geoms"]], on="demo")
        for touch, gg in x.groupby(x.n_geoms > 0):
            print(f"  ghost 2 s, {'contact' if touch else 'no contact'} at credit: credited {gg.succ_end.sum()}/{len(gg)}")


if __name__ == "__main__":
    for t in ["lift", "can", "square", "tool_hang", "transport"]:
        demos(t)
    toolhang_extra()
    for t in ["can", "square", "tool_hang", "transport"]:
        for st in ["first", "final"]:
            cont(t, st)
    for t in ["lift", "can", "square", "tool_hang", "transport"]:
        policy(t)
    for t in ["can", "square", "tool_hang", "transport", "lift"]:
        p = os.path.join(R, f"{t}_final_label.csv")
        if os.path.exists(p):
            f = pd.read_csv(p)
            print(f"\n== {t} last-transition label ({len(f)} demos): stored label 1: {f.label_last.sum()}"
                  f"  saved last state credited: {f.saved_last_state_succ.sum()}"
                  f"  live step, gripper state reset (robomimic): {f.live_stale_gripper_succ.sum()}"
                  f"  live step, gripper state replayed: {f.live_replayed_gripper_succ.sum()}"
                  f"  stored==reset-gripper: {(f.label_last == f.live_stale_gripper_succ).sum()}"
                  f"\n   final next_obs gripper qpos |stored - reset-gripper sim| max-abs mm: median {f.stored_vs_stale_gripper_mm.median():.3f}"
                  f"; |stored - replayed-gripper sim|: median {f.stored_vs_replayed_gripper_mm.median():.3f}")
