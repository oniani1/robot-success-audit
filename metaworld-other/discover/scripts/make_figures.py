"""Compose the report figures from raw MuJoCo frames and CSVs (run with the plotting venv).

Usage: python make_figures.py FIG_DIR OUT_DIR
Inputs  FIG_DIR/raw/{lever_frame*.png, lever_spin_layout1_step500.png, lever_trace.csv, button_frame*.png}
        OUT_DIR/limit_dependence_part{1,2}.csv
Outputs FIG_DIR/fig1_lever_pull.png, fig2_lever_trace.png, fig3_button_press.png, fig4_stiff_limit_success.png
        FIG_DIR/fig4_stiff_limit_success.csv (the numbers behind fig 4)
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402


def panels(images, titles, suptitle, out, ncols):
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(6.4 * ncols, 5.2 * nrows), dpi=100)
    axs = np.atleast_1d(axs).ravel()
    for ax in axs:
        ax.axis("off")
    for ax, im, t in zip(axs, images, titles):
        ax.imshow(im)
        ax.set_title(t, fontsize=12)
    fig.suptitle(suptitle, fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.93 if nrows == 1 else 0.955])
    fig.savefig(out)
    plt.close(fig)


def main(fig_dir, out_dir):
    raw = fig_dir / "raw"
    lab = json.loads((raw / "lever_frames.json").read_text())
    spin = json.loads((raw / "lever_spin_layout1.json").read_text())
    imgs = [Image.open(raw / f"lever_frame{i}.png") for i in range(4)] + [Image.open(raw / "lever_spin_layout1_step500.png")]
    titles = ["(a) reset, layout 0: " + lab[0].split(": ")[1],
              "(b) posed at the declared stop q = +1.57 rad\n(lever down, as the docs describe): success = 0",
              "(c) expert, " + lab[2].replace("expert, ", "") + "\nlever up, 82-97 deg beyond its stop: success = 1",
              "(d) expert, " + lab[3].replace("expert, ", ""),
              "(e) " + spin.replace("layout 1, ", "expert, layout 1, ").replace(" (first", "\n(first")]
    panels(imgs, titles, "lever-pull-v3 (MT1 seed 7). LeverAxis is declared limited to [0, +1.57] rad (downward); "
           "info['success'] needs q in [-1.70, -1.44] rad (upward).", fig_dir / "fig1_lever_pull.png", ncols=3)

    rows = list(csv.DictReader(open(raw / "lever_trace.csv")))
    t = np.array([int(r["step"]) for r in rows])
    q = np.array([float(r["q_rad"]) for r in rows])
    s = np.array([int(r["success"]) for r in rows])
    fig, ax = plt.subplots(figsize=(14, 5.2), dpi=110)
    ax.axhspan(0, 1.57, color="#9db8d9", alpha=0.6, label="declared joint range [0, +1.57] rad")
    ax.axhspan(-np.pi / 2 - np.pi / 24, -np.pi / 2 + np.pi / 24, color="#f2b880", alpha=0.8,
               label="success band: |(-q) - pi/2| <= pi/24")
    ax.plot(t, q, color="black", lw=1.8, label="LeverAxis q under the scripted expert (layout 0)")
    on = np.where(s == 1)[0]
    if on.size:
        ax.axvspan(t[on[0]] - 0.5, t[on[-1]] + 0.5, color="#2a9d8f", alpha=0.18, label="info['success'] = 1")
    ax.set_xlabel("environment step (12.5 ms each)")
    ax.set_ylabel("q (rad)")
    ax.set_ylim(-2.4, 2.0)
    ax.set_xlim(0, 500)
    ax.legend(loc="lower left", fontsize=10)
    ax.set_title("lever-pull-v3: credit is earned only while the lever is 1.44-1.70 rad on the wrong side of its own joint stop")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_lever_trace.png")
    plt.close(fig)

    blab = json.loads((raw / "button_frames.json").read_text())
    bimgs = [Image.open(raw / f"button_frame{i}.png") for i in range(3)]
    btitles = ["(a) " + blab[0].replace(": obj", ":\nobj"), "(b) " + blab[1].replace(": q", ":\nq"), "(c) " + blab[2].replace(": q", ":\nq")]
    panels(bimgs, btitles, "button-press-v3 (MT1 seed 7, layout 0), side view. btnbox_joint is declared limited to "
           "[-0.060, 0] m; info['success'] needs q <= -0.073 m.", fig_dir / "fig3_button_press.png", ncols=3)

    agg = defaultdict(lambda: [0, 0, 0, []])
    for name in ("limit_dependence_part1.csv", "limit_dependence_part2.csv", "limit_dependence_part3.csv"):
        p = out_dir / name
        if not p.exists():
            continue
        for r in csv.DictReader(open(p)):
            a = agg[(r["task"], r["cond"])]
            a[0] += 1
            a[1] += int(r["succ_any"])
            a[2] += int(r["succ_final"])
            a[3].append(float(r["max_beyond"]))
    tasks = []
    for (task, cond) in agg:
        if task not in tasks:
            tasks.append(task)
    order = ["button-press-v3", "button-press-wall-v3", "button-press-topdown-v3", "button-press-topdown-wall-v3",
             "lever-pull-v3", "coffee-button-v3", "drawer-open-v3"]
    tasks = [x for x in order if x in tasks] + [x for x in tasks if x not in order]
    with open(fig_dir / "fig4_stiff_limit_success.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "condition", "episodes", "any_step_success", "final_step_success", "median_max_beyond_stop"])
        for task in tasks:
            for cond in ("default", "halfdt", "stiff"):
                if (task, cond) in agg:
                    a = agg[(task, cond)]
                    w.writerow([task, cond, a[0], a[1], a[2], f"{np.median(a[3]):.4f}"])
    fig, ax = plt.subplots(figsize=(15, 5.5), dpi=110)
    x = np.arange(len(tasks))
    wdt = 0.38
    d = [100 * agg[(tk, "default")][1] / max(1, agg[(tk, "default")][0]) for tk in tasks]
    st = [100 * agg[(tk, "stiff")][1] / max(1, agg[(tk, "stiff")][0]) if (tk, "stiff") in agg else np.nan for tk in tasks]
    ax.bar(x - wdt / 2, d, wdt, color="#4c72b0", label="Meta-World as shipped (joint-limit solref 0.02 s)")
    ax.bar(x + wdt / 2, st, wdt, color="#dd8452", label="object-joint limit stiffened (solref 0.005 s, solimp 0.99/0.999)")
    for i, (a, b) in enumerate(zip(d, st)):
        ax.text(i - wdt / 2, a + 1.5, f"{a:.0f}", ha="center", fontsize=9)
        ax.text(i + wdt / 2, (0 if np.isnan(b) else b) + 1.5, "-" if np.isnan(b) else f"{b:.0f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([tk.replace("-v3", "") for tk in tasks], rotation=20, ha="right")
    ax.set_ylabel("scripted expert, any-step success (%)")
    ax.set_ylim(0, 132)
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    ax.set_title("Only the stiffness of the object's own joint stop changes; tasks whose success lies beyond the stop drop to 0%")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_stiff_limit_success.png")
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
