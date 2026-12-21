"""Compose the report figures from raw MuJoCo frames written by the repro scripts.

Frames are pasted side by side unchanged (no resampling, no retouching); a caption strip with the
env's own verdict is added above each panel. Camera settings are documented in REPORT.md.

Usage: python make_figures.py DATA_DIR FIG_DIR
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

DATA, FIG = sys.argv[1], sys.argv[2]
os.makedirs(FIG, exist_ok=True)
font = ImageFont.load_default(size=30)
small = ImageFont.load_default(size=24)


def panel_pair(left, right, captions, title, out):
    a, b = Image.open(left).convert("RGB"), Image.open(right).convert("RGB")
    h_cap, h_title, gap = 96, 60, 16
    W = a.width + b.width + gap
    H = max(a.height, b.height) + h_cap + h_title
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    d.text((16, 14), title, fill="black", font=font)
    for x0, img, (l1, l2) in ((0, a, captions[0]), (a.width + gap, b, captions[1])):
        d.text((x0 + 16, h_title + 8), l1, fill="black", font=font)
        d.text((x0 + 16, h_title + 50), l2, fill=(150, 0, 0) if "FAIL" in l2 else (0, 110, 0), font=small)
        canvas.paste(img, (x0, h_title + h_cap))
    canvas.save(out)
    print("wrote", out, canvas.size)


panel_pair(
    os.path.join(DATA, "_frame_block_shortest.png"),
    os.path.join(DATA, "_frame_block_long_way.png"),
    [("Block rotated +90.3 deg (shortest way) onto the goal",
      "true orientation error 0.000 deg -> is_success = 0  (FAIL, reward -1)"),
     ("Same block rotated -269.7 deg onto the same goal",
      "true orientation error 0.000 deg -> is_success = 1  (credited, reward 0)")],
    "HandManipulateBlockRotateZ-v1, seed 5: identical final pose, opposite verdicts (target shown offset to the right)",
    os.path.join(FIG, "fig1_hand_block_same_pose_two_verdicts.png"),
)
panel_pair(
    os.path.join(DATA, "_frame_pen_credited.png"),
    os.path.join(DATA, "_frame_pen_rejected.png"),
    [("Seed 0: pen placed exactly on its goal pose",
      "position error 0.00 mm, orientation error 0.000 deg -> is_success = 1"),
     ("Seed 7: pen placed exactly on its goal pose",
      "position error 0.00 mm, orientation error 0.000 deg -> d_rot = 6.283 rad, is_success = 0  (FAIL)")],
    "HandManipulatePen-v1: the goal pose itself is scored as a failure for ~8% of sampled goals (target ghost hidden inside the pen)",
    os.path.join(FIG, "fig2_hand_pen_exact_goal_rejected.png"),
)
if os.path.exists(os.path.join(DATA, "_kitchen_slide_cabinet_stop_at_credit.png")):
    panel_pair(
        os.path.join(DATA, "_kitchen_slide_cabinet_stop_at_credit.png"),
        os.path.join(DATA, "_kitchen_slide_cabinet_full_demo.png"),
        [("Human demo replayed until first credit, then zero actions",
          "slide door open ~6 cm (goal 37 cm) -> 'slide cabinet' credited"),
         ("Same demo replayed to the end",
          "slide door open ~40 cm -> 'slide cabinet' credited")],
        "FrankaKitchen-v1, Minari D4RL/kitchen/complete-v2 episode 0: 6 cm and 40 cm earn the same subtask credit",
        os.path.join(FIG, "fig3_kitchen_slide_cabinet_6cm_credited.png"),
    )
