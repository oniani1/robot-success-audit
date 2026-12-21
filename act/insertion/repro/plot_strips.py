"""One row per credited episode, one column per control step: what the peg is doing before and after credit.

Usage: python -I plot_strips.py SUMMARY_JSON STEPS_CSV_GZ OUT_PNG TITLE
"""
import csv
import gzip
import json
import sys

from PIL import Image, ImageDraw, ImageFont

SUMMARY, STEPS, OUT, TITLE = sys.argv[1:5]
F = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 17)
FB = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 22)
PX, ROW, LEFT, TOP = 2.6, 14, 330, 120
COL = dict(pin=(170, 0, 0), deep=(235, 120, 100), mouth=(250, 205, 190), out=(232, 232, 232))
SHORT = {'sustained insertion': 'sustained', 'sustained insertion, assembly on table': 'sustained, on table',
         'inserted >=0.5 s, then withdrawn': 'held >=0.5 s, then out', 'transient touch (never 0.5 s at depth)': 'transient',
         'dropped': 'dropped'}
ORDER = list(SHORT)

eps = [e for e in json.load(open(SUMMARY))['episodes'] if e.get('first4_step')]
eps.sort(key=lambda e: (ORDER.index(e['category']), e['first4_step']))
steps = {}
with gzip.open(STEPS, 'rt') as fh:
    for row in csv.DictReader(fh):
        steps.setdefault(int(row['seed']), []).append(row)
T = max(len(v) for v in steps.values())
img = Image.new('RGB', (int(LEFT + T * PX + 40), TOP + ROW * len(eps) + 70), 'white')
dr = ImageDraw.Draw(img)
dr.text((10, 10), TITLE, fill='black', font=FB)
x = 10
for name, lab in (('pin', 'peg touching pin (reward 4)'), ('deep', 'peg >= 15 mm deep, no pin contact'),
                  ('mouth', 'peg 0-15 mm into the tube'), ('out', 'peg not in the tube')):
    dr.rectangle([x, 48, x + 22, 64], fill=COL[name])
    dr.text((x + 28, 46), lab, fill='black', font=F)
    x += 40 + dr.textlength(lab, font=F)
dr.rectangle([10, 78, 32, 82], fill=(30, 80, 220))
dr.text((38, 72), 'peg or socket touching the table', fill='black', font=F)
dr.line([300, 80, 300, 80], fill='black')
dr.text((330, 72), '| black tick = first reward 4 (gym-aloha/LeRobot stop here)    dashed line = step 400 (LeRobot horizon)',
        fill='black', font=F)
for i, e in enumerate(eps):
    y = TOP + i * ROW
    dr.text((10, y - 3), f"{e['seed']}  {SHORT[e['category']]}", fill='black', font=F)
    for r in steps[e['seed']]:
        t = int(r['step']) - 1
        dep = float(r['depth_mm']) if r['depth_mm'] else -1e9
        c = COL['pin'] if r['pin_contact'] == '1' else COL['deep'] if dep >= 15 else COL['mouth'] if dep > 0 else COL['out']
        x0 = LEFT + t * PX
        dr.rectangle([x0, y, x0 + PX, y + ROW - 4], fill=c)
        if r['peg_table'] == '1' or r['socket_table'] == '1':
            dr.rectangle([x0, y + ROW - 4, x0 + PX, y + ROW - 2], fill=(30, 80, 220))
    xt = LEFT + (e['first4_step'] - 1) * PX
    dr.rectangle([xt - 1, y - 2, xt + 1, y + ROW - 2], fill='black')
y1 = TOP + ROW * len(eps)
for s in range(0, T + 1, 50):
    x0 = LEFT + s * PX
    dr.line([x0, y1, x0, y1 + 6], fill='black')
    dr.text((x0 - 10, y1 + 8), str(s), fill='black', font=F)
dr.text((LEFT + T * PX / 2 - 120, y1 + 32), 'control step (50 Hz; 25 steps = 0.5 s)', fill='black', font=F)
x400 = LEFT + 400 * PX
for yy in range(TOP - 6, y1, 8):
    dr.line([x400, yy, x400, yy + 4], fill='black')
img.save(OUT)
print('wrote', OUT, img.size)
