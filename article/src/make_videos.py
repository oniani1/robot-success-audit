"""Compose the two article clips in the article's footage style from the Blender re-renders (src/blender).

The simulator footage is continuous at constant speed: one rendered frame per output frame, no cuts. The overlays
(chips, step counter, timeline) come from the episode traces; the last frame holds for HOLD seconds at the end.
01-tdmpc2.mp4: released TD-MPC2 checkpoint, real time (30 fps, env step = frame x 80/30).
04-pair.mp4:   our controllers A and B on the same start, half speed (env step = frame x 40/30).
Run with a Python that has Pillow and numpy, with ffmpeg on PATH:  python x-article-v2/src/make_videos.py [tdmpc2|pair] [--preview]
"""
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SRC = Path(__file__).resolve().parent
MEDIA = SRC.parent / 'media'
FONTS = SRC / 'fonts'
R = Path('<data>/render')
B = R / 'blender'
W, H, FPS, HOLD = 1920, 1080, 30, 1.6
VIOLET, LIME, WHITE, SOFT = (108, 100, 221), (212, 255, 63), (255, 255, 255), (184, 179, 238)
INK, DIM, DIM2, LINE = (23, 22, 31), (201, 200, 210), (154, 153, 166), (52, 52, 63)


def font(name, size):
    return ImageFont.truetype(str(FONTS / f'{name}.ttf'), size)


AD = lambda s: font('AnybodyDeck-Display', s)  # noqa: E731
AH = lambda s: font('AnybodyDeck-Heading', s)  # noqa: E731
AT = lambda s: font('AtkinsonHyperlegibleNext-Regular', s)  # noqa: E731
ATM = lambda s: font('AtkinsonHyperlegibleNext-Medium', s)  # noqa: E731


def field():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((x / W - 0.62) / 0.70) ** 2 + ((y / H - 0.50) / 0.95) ** 2)
    t = np.clip(1 - d, 0, 1) ** 1.6
    img = np.array([14, 14, 18], np.float32)[None, None] * (1 - t[..., None]) + np.array([29, 26, 56], np.float32)[None, None] * t[..., None]
    img += np.random.default_rng(7).uniform(-1.2, 1.2, img.shape)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), 'RGB').convert('RGBA')


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 1.0 if x >= 1 else 1 - 2 ** (-10 * x)


def read(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def pill(d, x, y, text, style, size=27, h=54, alpha=255):
    f = ATM(size)
    w = int(d.textlength(text, font=f)) + 44
    fill, ink, edge = {'violet': (VIOLET, WHITE, None), 'lime': (LIME, INK, None), 'line': (None, WHITE, WHITE),
                       'dim': (None, DIM2, LINE)}[style]
    a = lambda c: c + (alpha,) if c else None  # noqa: E731
    d.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=a(fill), outline=a(edge), width=2 if edge else 0)
    d.text((x + 22, y + h / 2), text, font=f, fill=a(ink), anchor='lm')
    return x + w


def brackets(d, box, arm=34, gap=14, color=SOFT, width=3):
    x0, y0, x1, y1 = box[0] - gap, box[1] - gap, box[2] + gap, box[3] + gap
    for (cx, cy, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        d.line((cx, cy, cx + sx * arm, cy), fill=color, width=width)
        d.line((cx, cy, cx, cy + sy * arm), fill=color, width=width)


def encode(frames_dir, out):
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', str(frames_dir / '%04d.png'),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '17', '-preset', 'slow', '-movflags', '+faststart', str(out)], check=True)


def timeline(d, x0, x1, y, n_steps, step, credited, marks, label_right):
    d.rectangle((x0, y, x1, y + 10), fill=(255, 255, 255, 22))
    X = lambda s: x0 + (x1 - x0) * s / n_steps  # noqa: E731
    run = None
    for s in range(0, min(step, n_steps) + 1):
        if credited[s] and run is None:
            run = s
        if (not credited[s] or s == min(step, n_steps)) and run is not None:
            d.rectangle((X(run), y, X(s), y + 10), fill=VIOLET + (255,))
            run = None
    for s, text, color in marks:
        d.line((X(s), y - 16, X(s), y + 26), fill=color + (255,), width=3)
        d.text((X(s), y + 34), text, font=ATM(23), fill=color + (255,), anchor='ma')
    d.line((X(step), y - 22, X(step), y + 32), fill=WHITE + (255,), width=4)
    d.text((x1, y - 26), label_right, font=ATM(23), fill=DIM2 + (255,), anchor='rd')


def scrim(x_full, x_zero, y_zero=None, y_full=None, alpha=238):
    """Slate panels (left, and optionally bottom) that fade out before the subject, so overlays read over the render."""
    ax = np.clip((x_zero - np.arange(W, dtype=np.float32)) / (x_zero - x_full), 0, 1)[None, :] if x_full is not None else np.zeros((1, W))
    ay = np.clip((np.arange(H, dtype=np.float32) - y_zero) / (y_full - y_zero), 0, 1)[:, None] if y_zero is not None else np.zeros((H, 1))
    rgba = np.zeros((H, W, 4), np.uint8)
    rgba[..., :3] = (14, 14, 18)
    rgba[..., 3] = (np.maximum(ax, ay) * alpha).astype(np.uint8)
    return Image.fromarray(rgba, 'RGBA')


def tdmpc2(preview=False, shift=(100, -120)):
    src = B / 'tdmpc2'
    steps = {int(r['frame']): int(r['env_step']) for r in read(src / 'main' / 'frames.csv')}
    trace = read(R / 'tdmpc2-clip' / 'trace.csv')
    credited = [r['success'] == '1' for r in trace]
    first = credited.index(True)
    n_steps = len(trace) - 1
    bg, veil = field(), scrim(560, 800, 850, 945)
    tmp = R / 'compose-tdmpc2'
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    frames = sorted(steps)
    out_frames = frames + [frames[-1]] * int(HOLD * FPS)
    pick = set(range(0, len(out_frames), max(1, len(out_frames) // 6))) if preview else None
    for k, fr in enumerate(out_frames):
        if pick is not None and k not in pick:
            continue
        step = steps[fr]
        t = k / FPS
        im = bg.copy()
        layer = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        layer.alpha_composite(Image.open(src / f'main{fr:04d}.png').convert('RGBA'), (shift[0], 0), (0, -shift[1]))
        layer.alpha_composite(Image.open(src / 'main_zonepass' / f'{fr:04d}.png').convert('RGBA'), (shift[0], 0), (0, -shift[1]))
        im.alpha_composite(layer)
        im.alpha_composite(veil)
        a, rise = 255, 0
        ins = Image.open(src / 'inset' / f'{fr:04d}.png').convert('RGBA').resize((400, 295), Image.LANCZOS)
        ins_box = (80, 560, 480, 855)
        im.alpha_composite(Image.new('RGBA', (400, 295), (23, 22, 31, 255)), ins_box[:2])
        im.alpha_composite(ins, ins_box[:2])
        ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        d.rectangle(ins_box, outline=LINE + (255,), width=2)
        d.text((80, ins_box[3] + 16), 'Whole scene', font=ATM(22), fill=DIM2 + (a,))
        d.text((80, 76), 'Released TD-MPC2 checkpoint', font=ATM(26), fill=DIM + (a,), anchor='lm')
        d.text((80, 106), 'Meta-World Basketball · real time · no cuts', font=ATM(22), fill=DIM2 + (a,), anchor='lm')
        d.text((80, 150 + rise), 'Scored a success.', font=AD(60), fill=WHITE + (a,))
        d.text((80, 214 + rise), 'Never dunks.', font=AD(60), fill=LIME + (a,))
        on = credited[step]
        pill(d, 80, 326, 'Success flag: on' if on else 'Success flag: off', 'violet' if on else 'dim', alpha=a)
        pill(d, 80, 394, 'Through the hoop: no', 'line', alpha=a)
        d.rectangle((80, 480, 108, 502), fill=VIOLET + (int(0.55 * a),), outline=VIOLET + (a,), width=2)
        d.text((122, 491), 'Zone the check credits', font=ATM(23), fill=DIM + (a,), anchor='lm')
        d.text((W - 120, 186), f'{step}', font=AD(96), fill=WHITE + (a,), anchor='rs')
        d.text((W - 120, 222), 'env step · 12.5 ms each', font=ATM(23), fill=DIM2 + (a,), anchor='rs')
        if step > 201:
            pill(d, W - 120 - 452, 246, 'After step 201: continued by us', 'dim', size=24, h=48, alpha=a)
        marks = [(first, f'first credit, step {first}', SOFT), (201, 'TD-MPC2 scores here, step 201', WHITE)]
        timeline(d, 80, W - 80, 968, n_steps, step, credited, marks, '')
        brackets(d, (640, 70, W - 80, 880))
        im.alpha_composite(ov)
        im.convert('RGB').save(tmp / f'{k:04d}.png')
    if preview:
        print('preview frames in', tmp)
        return
    encode(tmp, MEDIA / '01-tdmpc2.mp4')
    Image.open(tmp / f'{len(frames) - 1:04d}.png').save(MEDIA / '01-tdmpc2.jpg', quality=92)
    shutil.rmtree(tmp)
    print('tdmpc2 frames', len(out_frames))


def pair(preview=False):
    a_dir, b_dir = B / 'pair' / 'A', B / 'pair' / 'B'
    steps = {int(r['frame']): int(r['env_step']) for r in read(a_dir / 'main' / 'frames.csv')}
    ra, rb = read(R / 'pair' / 'script' / 'trace.csv'), read(R / 'pair' / 'center' / 'trace.csv')
    cross = next(int(r['step']) for r in rb[1:] if float(r['ball_z_mm']) < 249 and int(r['step']) > 100)
    ca, cb = [r['success'] == '1' for r in ra], [r['success'] == '1' for r in rb]
    n_steps = len(ra) - 1
    bg = field()
    veil = scrim(None, None, 800, 905)
    top = Image.fromarray(np.flipud(np.array(scrim(None, None, 750, 850))), 'RGBA')
    tmp = R / 'compose-pair'
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    frames = sorted(steps)
    out_frames = frames + [frames[-1]] * int(HOLD * FPS)
    pick = set(range(0, len(out_frames), max(1, len(out_frames) // 6))) if preview else None
    if preview:
        pick |= {next(k for k, fr in enumerate(frames) if steps[fr] >= s_) for s_ in (93, 169, 175)}
    for k, fr in enumerate(out_frames):
        if pick is not None and k not in pick:
            continue
        step = steps[fr]
        im = bg.copy()
        for d_, x in ((a_dir, 0), (b_dir, 960)):
            im.alpha_composite(Image.open(d_ / 'main' / f'{fr:04d}.png').convert('RGBA'), (x, 0))
            im.alpha_composite(Image.open(d_ / 'main_zonepass' / f'{fr:04d}.png').convert('RGBA'), (x, 0))
        im.alpha_composite(veil)
        im.alpha_composite(top)
        ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        d.line((960, 150, 960, 880), fill=LINE + (255,), width=2)
        d.text((80, 62), 'Our two controllers, one start', font=ATM(26), fill=DIM + (255,), anchor='lm')
        d.text((80, 92), 'Meta-World Basketball · half speed · no cuts', font=ATM(22), fill=DIM2 + (255,), anchor='lm')
        d.text((W - 80, 104), f'step {step}', font=AD(56), fill=WHITE + (255,), anchor='rs')
        d.rectangle((W - 80 - 300, 122, W - 80 - 272, 144), fill=VIOLET + (140,), outline=VIOLET + (255,), width=2)
        d.text((W - 80, 133), 'Zone the check credits', font=ATM(22), fill=DIM + (255,), anchor='rm')
        for col, label, sub, cred, through in ((0, 'A', 'copies the expert', ca[step], False), (960, 'B', 'edited ending', cb[step], step >= cross)):
            d.text((col + 80, 158), label, font=AD(72), fill=WHITE + (255,))
            d.text((col + 150, 196), sub, font=AH(34), fill=DIM + (255,), anchor='lm')
            x = pill(d, col + 80, 912, 'Success flag: on' if cred else 'Success flag: off', 'violet' if cred else 'dim')
            pill(d, x + 14, 912, 'Through the hoop' if through else 'Not through', 'lime' if through else 'line')
        X = lambda s_: 80 + (W - 160) * s_ / n_steps  # noqa: E731
        for row, (lab, cred) in enumerate((('A', ca), ('B', cb))):
            y = 1004 + row * 26
            d.text((62, y + 4), lab, font=ATM(20), fill=DIM2 + (255,), anchor='rm')
            d.rectangle((80, y, W - 80, y + 10), fill=(255, 255, 255, 22))
            run = None
            for s_ in range(0, step + 1):
                if cred[s_] and run is None:
                    run = s_
                if (not cred[s_] or s_ == step) and run is not None:
                    d.rectangle((X(run), y, X(s_), y + 10), fill=VIOLET + (255,))
                    run = None
        if step >= cross:
            d.line((X(cross), 992, X(cross), 1048), fill=LIME + (255,), width=3)
            d.text((X(cross) + 10, 994), f'B dunks, step {cross}', font=ATM(20), fill=LIME + (255,), anchor='lb')
        d.line((X(step), 994, X(step), 1046), fill=WHITE + (255,), width=3)
        im.alpha_composite(ov)
        im.convert('RGB').save(tmp / f'{k:04d}.png')
    if preview:
        print('preview frames in', tmp)
        return
    encode(tmp, MEDIA / '04-pair.mp4')
    still = next(k for k, fr in enumerate(frames) if steps[fr] >= cross + 2)
    Image.open(tmp / f'{still:04d}.png').save(MEDIA / '04-pair.jpg', quality=92)
    shutil.rmtree(tmp)
    print('pair frames', len(out_frames), 'B crosses the rim plane at step', cross)


if __name__ == '__main__':
    which = [a for a in sys.argv[1:] if not a.startswith('--')] or ['tdmpc2', 'pair']
    for w in which:
        {'tdmpc2': tdmpc2, 'pair': pair}[w](preview='--preview' in sys.argv)
