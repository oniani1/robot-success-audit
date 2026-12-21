"""Summaries for REPORT.md: init-state scan and LIBERO-Goal cross-task matrix."""
import csv
import glob
import os
import sys
from collections import defaultdict

data = sys.argv[1]


def rows(pattern):
    out = []
    for p in sorted(glob.glob(os.path.join(data, pattern))):
        with open(p, newline="", encoding="utf-8-sig") as f:
            out += list(csv.DictReader(f))
    return out


scan = rows("initscan_[AB].csv") + rows("initscan_90*.csv")
by = defaultdict(list)
for r in scan:
    by[(r["suite"], int(r["index"]))].append(r)
print("== init-state scan: tasks", len(by), "episodes", len(scan))
suite_tot = defaultdict(lambda: [0, 0, 0, 0, 0])
for (s, i), rs in sorted(by.items()):
    t0 = sum(r["succ_t0"] == "1" for r in rs)
    wait = sum("1" in r["succ_steps"] for r in rs)
    lng = sum(r.get("long_end_succ") == "1" for r in rs)
    big = sum(float(r["max_xy_disp_mm"] or 0) > 20 for r in rs)
    st = suite_tot[s]
    st[0] += len(rs); st[1] += t0; st[2] += wait; st[3] += lng; st[4] += big
    partial = sorted({r["pred_wait"] for r in rs if "1" in r["pred_wait"]})
    if t0 or wait or lng or big or partial:
        print(f"{s}:{i} {rs[0]['task'][:58]:58s} n={len(rs)} t0={t0} wait={wait} long={lng} "
              f">20mm={big} partial_preds={partial} max_disp={max(float(r['max_xy_disp_mm'] or 0) for r in rs):.0f}mm")
for s, st in suite_tot.items():
    print(f"SUITE {s}: episodes={st[0]} success_t0={st[1]} success_during_wait={st[2]} success_long={st[3]} "
          f"episodes_with_object_moved>20mm={st[4]}")

ct = rows("crosstask_goal.csv")
if ct:
    print("\n== LIBERO-Goal cross-task: share of task-A demos that satisfy goal B (any frame, pre-integration)")
    names = {}
    M = defaultdict(lambda: [0, 0, 0, 0])
    for r in ct:
        a, b = int(r["demo_task"]), int(r["goal_task"])
        names[a] = r["demo_task_name"]
        M[(a, b)][0] += 1
        M[(a, b)][1] += int(r["any_pre"])
        M[(a, b)][2] += int(r["last_pre"])
        M[(a, b)][3] += int(r["any_post"])
    print("A\\B " + " ".join(f"{b:>5d}" for b in range(10)))
    for a in range(10):
        print(f"{a:3d} " + " ".join(f"{M[(a, b)][1]:>5d}" for b in range(10)), names[a][:40])
    print("off-diagonal hits (any frame pre / post, final frame pre):")
    for (a, b), v in sorted(M.items()):
        if a != b and (v[1] or v[3]):
            print(f"  demos of {names[a]} -> goal of {names[b]}: any_pre {v[1]}/{v[0]}, any_post {v[3]}/{v[0]}, final {v[2]}/{v[0]}")
    for a in range(10):
        v = M[(a, a)]
        print(f"  diagonal {names[a][:45]}: any_pre {v[1]}/{v[0]} final_pre {v[2]}/{v[0]} any_post {v[3]}/{v[0]}")
