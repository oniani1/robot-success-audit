"""2x2 figure for the StackPyramid finding: four settled arrangements, each read by the unmodified
checker after 40 control steps of physics (seed 0). Camera as in stackpyramid_configs.py
(eye [0.32,-0.22,0.22] -> [0.02,0,0.04], fov 0.7, 1600x1200; default is 512x512 from [0.6,0.7,0.6]).
Usage: python -I figure_stackpyramid.py OUT_DIR
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stackpyramid_configs as sc  # noqa: E402
from ms_helpers import gym  # noqa: E402

import PIL.Image  # noqa: E402
import PIL.ImageDraw  # noqa: E402
import PIL.ImageFont  # noqa: E402
from mani_skill.utils import sapien_utils  # noqa: E402

PANELS = [
    ("true_pyramid (C bridges A and B)", "Intended: blue bridges red and green"),
    ("C on A only, B beside A (4.5 cm)", "Blue rests on red only; green merely nearby"),
    ("tower B-A-C (A on B, C on A)", "Three-cube tower (green, red, blue)"),
    ("tower A-C-B (C sandwiched)", "Tower with the blue cube in the middle"),
]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    env = gym.make("StackPyramid-v1", obs_mode="state", control_mode="pd_joint_delta_pos",
                   sim_backend="physx_cpu", render_mode="rgb_array", render_backend="sapien_cpu",
                   human_render_camera_configs=dict(
                       pose=sapien_utils.look_at([0.32, -0.22, 0.22], [0.02, 0.0, 0.04]),
                       width=1600, height=1200, fov=0.7))
    try:
        font = PIL.ImageFont.truetype("arial.ttf", 50)
    except OSError:
        font = PIL.ImageFont.load_default()
    tiles, rows = [], []
    for i, (key, label) in enumerate(PANELS):
        tmp = os.path.join(out, f"_sp{i}.png")
        r = sc.run(env, 0, sc.CONFIGS[key], tmp)
        rows.append(dict(config=key, seed=0, **r))
        im = PIL.Image.open(tmp).convert("RGB")
        os.remove(tmp)
        d = PIL.ImageDraw.Draw(im)
        d.rectangle([0, 0, im.width, 150], fill=(255, 255, 255))
        d.text((24, 14), label, fill=(0, 0, 0), font=font)
        d.text((24, 80), f"StackPyramid checker: success = {bool(r['success'])}", fill=(0, 0, 0), font=font)
        tiles.append(im.resize((1200, 900)))
    env.close()
    W = PIL.Image.new("RGB", (2 * 1200 + 20, 2 * 900 + 20), (255, 255, 255))
    for i, t in enumerate(tiles):
        W.paste(t, ((i % 2) * 1220, (i // 2) * 920))
    W.save(os.path.join(out, "stackpyramid_accepted_arrangements.png"))
    with open(os.path.join(out, "stackpyramid_accepted_arrangements.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(rows)


if __name__ == "__main__":
    main()
