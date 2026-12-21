"""Article figures: paper, slate and violet fields; Anybody states the
claim and the number, Atkinson Hyperlegible Next states the evidence. Built for phone width (text >= 28 px on 1600 px).

Colour keeps one meaning in every figure:
  violet #6C64DD  = the score says success
  lime   #D4FF3F  = the task was actually done (dark fields only, as the brand's one thing to remember)
  ink on paper / grey on slate = a neutral second series.
Checked with the dataviz validator: worst CVD separation dE 31 (deutan), every mark >= 3:1 on its field. Lime and the
greys sit outside the categorical lightness band by design (emphasis and context, not extra series).
Run with a Python that has Playwright, numpy and Pillow:  python x-article-v2/src/figures2.py [names...]
"""
import base64
import csv
import io
import json
import shutil
import subprocess
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
PROJ = ROOT.parent
DATA = ROOT / 'data'
MEDIA = ROOT / 'media'
BUILD = SRC / 'build2'
DISC = PROJ / 'audit' / 'discover'

VIOLET, DEEP, NIGHT, SOFT, MIST, LIME = '#6C64DD', '#4A42C0', '#2A2476', '#B8B3EE', '#E8E5FA', '#D4FF3F'
THEMES = {
    'paper': dict(bg='#F4F3F8', ink='#17161F', ink2='#4B4958', ink3='#6E6C7C', rule='#D3D1DC', track='#E6E4EE',
                  score=VIOLET, neutral='#17161F', emph=DEEP, panel='#FFFFFF',
                  on=DEEP, done=SOFT, off='#D3D1DC'),
    'slate': dict(bg='#0E0E12', ink='#FFFFFF', ink2='#C9C8D2', ink3='#9A99A6', rule='#34343F', track='rgba(255,255,255,.075)',
                  score=VIOLET, neutral='#9A99A6', emph=LIME, panel=NIGHT,
                  on=LIME, done=VIOLET, off='#34343F'),
    'violet': dict(bg=VIOLET, ink='#FFFFFF', ink2='#F1EFFD', ink3='#E8E5FA', rule=SOFT, track='rgba(255,255,255,.12)',
                   score=NIGHT, neutral='#E8E5FA', emph=LIME, panel=DEEP,
                   on=LIME, done='#FFFFFF', off=SOFT),
}
SECTIONS = ['Basketball', "Scored before it's done", 'Scored for the wrong thing', 'What held up', 'What to ask']
T = THEMES['paper']
MOTION_DIR = Path('<data>/render/motion')
ANIM_JS = """const E=x=>x>=1?1:1-Math.pow(2,-10*x),C=x=>Math.max(0,Math.min(1,x));
window.setT=t=>{for(const el of document.querySelectorAll('[data-a]')){const a=JSON.parse(el.dataset.a),r=C((t-a.t0)/a.d),p=E(r);
if(a.k==='w')el.setAttribute('width',a.w*p);
else if(a.k==='h'){el.setAttribute('height',a.h*p);el.setAttribute('y',a.y+a.h*(1-p));}
else if(a.k==='o')el.style.opacity=p;
else if(a.k==='at')el.style.opacity=t>=a.t0?1:0;
else if(a.k==='cx')el.setAttribute('cx',a.f+(a.to-a.f)*p);
else if(a.k==='x1')el.setAttribute('x1',a.f+(a.to-a.f)*p);
else{const P=a.x0+(a.x1-a.x0)*r;
 if(a.k==='play')el.setAttribute('width',Math.max(0,Math.min(a.w,P-a.x)));
 if(a.k==='px'){el.setAttribute('x1',P);el.setAttribute('x2',P);el.style.opacity=(t>=a.t0&&t<=a.t0+a.d+0.25)?1:0;}}}};"""


def A(**kw):
    """Motion: the element's state at time t, for setT(t). The markup itself is the finished (static) state."""
    return "data-a='" + json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in kw.items()}) + "'"


def theme(name):
    global T
    T = THEMES[name]
    return T


def field_png(kind):
    """The deck's soft-glow field (tools/make_bg.py), square so CSS 'cover' keeps the glow right of centre."""
    path = BUILD / f'field_{kind}.png'
    if path.exists():
        return path.name
    base, glow, cx, cy, rx, ry, edge = {'slate': ('0E0E12', '1D1A38', 0.74, 0.46, 0.70, 0.80, None),
                                        'violet': ('6C64DD', '7C75EA', 0.70, 0.48, 0.66, 0.80, '5F57D4')}[kind]
    W = H = 1600
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((x / W - cx) / rx) ** 2 + ((y / H - cy) / ry) ** 2)
    t = np.clip(1 - d, 0, 1) ** 1.6
    hexrgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)  # noqa: E731
    img = hexrgb(base)[None, None] * (1 - t[..., None]) + hexrgb(glow)[None, None] * t[..., None]
    if edge:
        c = np.clip((np.sqrt((x / W - 0.5) ** 2 + (y / H - 0.5) ** 2) - 0.45) / 0.35, 0, 1) ** 1.5
        img = img * (1 - c[..., None]) + hexrgb(edge)[None, None] * c[..., None]
    img += np.random.default_rng(7).uniform(-1.2, 1.2, img.shape)
    BUILD.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), 'RGB').save(path)
    return path.name


def css():
    fonts = ''.join(f'@font-face{{font-family:{fam};src:url(../fonts/{f}.ttf);font-weight:{w}}}' for fam, f, w in (
        ('AD', 'AnybodyDeck-Display', 400), ('AH', 'AnybodyDeck-Heading', 400), ('AT', 'AtkinsonHyperlegibleNext-Regular', 400),
        ('AT', 'AtkinsonHyperlegibleNext-Medium', 500), ('AT', 'AtkinsonHyperlegibleNext-Bold', 700)))
    return fonts + f"""
*{{box-sizing:border-box}}body{{margin:0;background:#777}}
main{{width:1600px;padding:78px 78px 46px;font:400 38px/1.28 AT;position:relative}}
main.paper{{background:{THEMES['paper']['bg']};color:{THEMES['paper']['ink']}}}
main.slate{{background:#0E0E12 url({field_png('slate')}) center/cover;color:#fff}}
main.violet{{background:{VIOLET} url({field_png('violet')}) center/cover;color:#fff}}main.violet h1 b{{color:{LIME}}}
main.violet .sub{{color:#F1EFFD}}main.violet .cap,main.violet footer{{color:#E8E5FA}}main.violet .note{{color:#F1EFFD}}
h1{{font:400 84px/0.95 AD;letter-spacing:-0.028em;margin:0 0 26px}}
h1 b{{font-weight:400}}main.paper h1 b{{color:{DEEP}}}main.slate h1 b{{color:{LIME}}}
.sub{{margin:0 0 44px;max-width:1380px}}main.paper .sub{{color:#4B4958}}main.slate .sub{{color:#C9C8D2}}
.cap{{font:400 29px/1.38 AT;margin:34px 0 0}}main.paper .cap{{color:#6E6C7C}}main.slate .cap{{color:#9A99A6}}
.head{{font:400 40px/1.1 AH;margin:0 0 6px}}.note{{font:400 32px/1.3 AT;margin:0 0 18px}}
main.paper .note{{color:#4B4958}}main.slate .note{{color:#C9C8D2}}
footer{{display:flex;align-items:center;justify-content:flex-end;gap:20px;margin-top:46px;font:500 25px/1 AT}}
main.paper footer{{color:#6E6C7C}}main.slate footer{{color:#9A99A6}}
.steps{{display:flex;align-items:center}}.steps i{{display:block;border-radius:50%}}.steps s{{display:block;width:18px;height:2px}}
svg{{display:block;overflow:visible}}svg text{{font-family:AT}}
img.shot{{display:block}}main.slate img.shot{{outline:2px solid #34343F;outline-offset:-1px}}
.tag{{display:inline-block;font:500 27px/1 AT;padding:10px 18px;border-radius:30px;margin-top:14px}}
main.slate .tag{{background:#17161F;color:#fff;border:1.5px solid #34343F}}main.paper .tag{{background:#fff;color:#17161F;border:1.5px solid #D3D1DC}}
"""


def stepper(section):
    k = SECTIONS.index(section)
    out = []
    for i in range(len(SECTIONS)):
        if i:
            out.append(f'<s style="background:{T["done"] if i <= k else T["off"]}"></s>')
        if i == k:
            out.append(f'<i style="width:20px;height:20px;background:{T["on"]}"></i>')
        elif i < k:
            out.append(f'<i style="width:13px;height:13px;background:{T["done"]}"></i>')
        else:
            out.append(f'<i style="width:13px;height:13px;border:2px solid {T["off"]}"></i>')
    return '<span class=steps>' + ''.join(out) + '</span>'


def page(name, field, title, sub, body, caption, section, num):
    theme(field)
    html = (f'<!doctype html><meta charset=utf-8><style>{css()}</style><main class={field}>'
            f'<h1>{title}</h1>' + (f'<p class=sub>{sub}</p>' if sub else '') + body
            + (f'<p class=cap>{caption}</p>' if caption else '')
            + f'<footer><span>{section}</span>{stepper(section)}<span>{num}</span></footer></main>'
            + f'<script>{ANIM_JS}</script>')
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / f'{name}.html').write_text(html, encoding='utf-8')


def read(path):
    with Path(path).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def t(x, y, s, size=38, fill=None, anchor='start', fam='AT', weight=400, rot=0, extra=''):
    turn = f' transform="rotate({rot} {x:.1f} {y:.1f})"' if rot else ''
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-family="{fam}" font-weight="{weight}" '
            f'fill="{fill or T["ink"]}" text-anchor="{anchor}"{turn} {extra}>{s}</text>')


def rect(x, y, w, h, fill, extra=''):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{h:.1f}" fill="{fill}" {extra}/>' if w > 0 else ''


def svg(w, h, parts):
    return f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">{"".join(parts)}</svg>'


def png64(img):
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()


def key(x, y, color, label, disc=False, ring=False):
    if ring:
        mark = f'<circle cx="{x + 13}" cy="{y - 12}" r="11" fill="none" stroke="{color}" stroke-width="5"/>'
    elif disc:
        mark = f'<circle cx="{x + 13}" cy="{y - 12}" r="13" fill="{color}"/>'
    else:
        mark = rect(x, y - 27, 27, 27, color)
    return mark + t(x + 42, y, label, 32, T['ink2'], weight=500)


def check(cx, cy, r, ok, fill):
    if ok:
        return (f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}"/>'
                f'<path d="M{cx - r * .45:.1f} {cy + r * .02:.1f}l{r * .3:.1f} {r * .32:.1f}l{r * .58:.1f} {-r * .62:.1f}" '
                f'fill="none" stroke="#fff" stroke-width="{r * .2:.1f}" stroke-linecap="square"/>')
    return f'<circle cx="{cx}" cy="{cy}" r="{r - 2}" fill="none" stroke="{T["neutral"]}" stroke-width="3"/>'


# ------------------------------------------------------------------ where: zone (side) + parking (top)
def where():
    theme('paper')
    pts = read(DATA / 'parking.csv')
    s, ox, oz = 3.5, 395, 600
    X = lambda mm: ox + mm * s          # noqa: E731
    Z = lambda mm: oz - (mm - 210) * s  # noqa: E731
    L = [rect(X(73), Z(360), 20 * s, 140 * s, '#C9C8D2'),
         t(X(93) + 34, Z(360), 'backboard', 30, T['ink2'], 'end', weight=500, rot=-90),
         f'<ellipse cx="{X(0)}" cy="{Z(300)}" rx="{80 * s}" ry="{40 * s}" fill="{VIOLET}" fill-opacity=".14" stroke="{VIOLET}" stroke-width="4"/>',
         t(X(-22), Z(318), 'credited zone', 34, DEEP, 'middle', 'AH'),
         t(X(-22), Z(306) + 16, '(ball centre)', 29, DEEP, 'middle')]
    for xx in (-44.5, 44.5):
        L.append(f'<circle cx="{X(xx):.1f}" cy="{Z(249):.1f}" r="{10 * s:.1f}" fill="#2B2A34"/>')
    L.append(f'<line x1="{X(-95):.1f}" x2="{X(60):.1f}" y1="{Z(260):.1f}" y2="{Z(260):.1f}" stroke="{T["ink2"]}" stroke-width="2.5" stroke-dasharray="10 7"/>')
    L.append(f'<line x1="{X(-95):.1f}" x2="{X(60):.1f}" y1="{Z(249):.1f}" y2="{Z(249):.1f}" stroke="{T["ink2"]}" stroke-width="2.5"/>')
    L.append(t(X(-95), Z(260) - 14, '260 mm', 32, fam='AH'))
    L.append(t(X(-95), Z(249) + 44, '249 mm', 32, fam='AH'))
    L.append(t(X(-44.5), Z(249) + 80, 'rim', 29, T['ink2'], 'middle'))
    L.append(f'<circle cx="{X(43):.1f}" cy="{Z(291):.1f}" r="{30 * s:.1f}" fill="{VIOLET}" stroke="{T["ink"]}" stroke-width="3"/>')
    L.append(t(X(-20), Z(194), 'typical published hold', 29, T['ink2'], 'middle'))
    L.append(f'<line x1="{X(20):.1f}" y1="{Z(201):.1f}" x2="{X(34):.1f}" y2="{Z(263):.1f}" stroke="{T["ink2"]}" stroke-width="2.5"/>')
    left = svg(760, 700, L)
    c, k = 342, 3.4
    R = [f'<line x1="{c - 100 * k:.1f}" x2="{c + 100 * k:.1f}" y1="{c - 73 * k:.1f}" y2="{c - 73 * k:.1f}" stroke="#C9C8D2" stroke-width="12"/>',
         t(c, c - 73 * k - 20, 'backboard', 30, T['ink2'], 'middle', weight=500),
         f'<circle cx="{c}" cy="{c}" r="{54.5 * k:.1f}" fill="#2B2A34" fill-opacity=".14"/>',
         f'<circle cx="{c}" cy="{c}" r="{34.5 * k:.1f}" fill="{T["bg"]}"/>',
         f'<circle cx="{c}" cy="{c}" r="{34 * k:.1f}" fill="none" stroke="{T["ink"]}" stroke-width="2.5" stroke-dasharray="9 7"/>',
         f'<circle cx="{c}" cy="{c}" r="5" fill="{T["ink"]}"/>']
    for p in pts:
        x, y = c + float(p['dx_mm']) * k, c - float(p['dy_mm']) * k
        R.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7.5" fill="{VIOLET}" stroke="{T["bg"]}" stroke-width="2.5" opacity=".92"/>'
                 if p['policy'] == 'TD-MPC2' else
                 f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="none" stroke="{VIOLET}" stroke-width="3.5"/>')
    R.append(t(c, 640, 'dashed ring: where the ball must pass', 29, T['ink2'], 'middle'))
    right = svg(684, 700, R)
    near = sum(40 <= float(p['dy_mm']) <= 46 for p in pts)
    inner = sum(float(p['dx_mm']) ** 2 + float(p['dy_mm']) ** 2 < 34 ** 2 for p in pts)
    legend = svg(1444, 60, [key(0, 46, VIOLET, 'TD-MPC2, 3 released checkpoints (300 episodes)', disc=True),
                            key(860, 46, VIOLET, 'Sample Factory (100)', ring=True)])
    body = (f'<div style="display:grid;grid-template-columns:760px 684px;gap:0;align-items:end">'
            f'<div><div class=head>Side view</div><div class=note>Credit needs the ball centre in the violet zone</div>{left}</div>'
            f'<div><div class=head>Top view, 400 episodes at their scored step</div><div class=note>{near} against the backboard · {inner} above the opening · 0 through</div>{right}</div></div>'
            + legend)
    page('02-where', 'paper', 'Credit ends above the rim. <b>Robots park the ball there.</b>', None, body,
         'Meta-World Basketball v2, rebuilt on MuJoCo 3.3. Ball positions at each policy\'s scored step.', 'Basketball', '02')


# ------------------------------------------------------------------ scoreboard
def scoreboard():
    theme('slate')
    rows = {r['key']: r for r in read(DATA / 'scoreboard.csv')}
    order = [('expert', "Meta-World's own expert", 'Scripted, ships with the benchmark'),
             ('tdmpc2', 'TD-MPC2, released', 'Published · scored at the final step'),
             ('sf', 'Sample Factory, released', 'Published'),
             ('clones', 'Copies of the expert', 'Ours: 5 networks'),
             ('edited', 'Edited ending', 'Ours: the control that lets go')]
    W, x0, span = 1444, 600, 650
    P = [key(x0, 34, VIOLET, 'credited'), key(x0 + 230, 34, LIME, 'ball through the hoop')]
    y = 74
    for i, (k, label, tag) in enumerate(order):
        r = rows[k]
        if k == 'edited':
            P.append(f'<line x1="0" x2="{W}" y1="{y + 4}" y2="{y + 4}" stroke="#C9C8D2" stroke-width="2"/>')
            y += 30
        elif i:
            P.append(f'<line x1="0" x2="{W}" y1="{y + 4}" y2="{y + 4}" stroke="{T["rule"]}" stroke-width="1.5"/>')
        P.append(t(0, y + 66, label, 40, fam='AH'))
        P.append(t(0, y + 110, tag, 29, T['ink3']))
        for j, (val, color) in enumerate(((float(r['success_pct']), VIOLET), (float(r['through_pct']), LIME))):
            by = y + 28 + j * 60
            grow = A(k='w', w=span * val / 100, t0=0.35 + 0.16 * i, d=1.0) if j == 0 else A(k='w', w=span * val / 100, t0=2.9, d=1.1)
            show = A(k='o', t0=0.9 + 0.16 * i, d=0.35) if j == 0 else A(k='o', t0=3.6 if val else 2.0 + 0.14 * i, d=0.35)
            P.append(rect(x0, by, span, 48, T['track']) + rect(x0, by, span * val / 100, 48, color, grow))
            P.append(t(x0 + span + 24, by + 42, f'{val:.0f}%', 46, color if j else '#fff', fam='AD', extra=show))
        y += 158
    body = svg(W, y + 6, P)
    page('03-scoreboard', 'slate', 'Four robots ace the dunk test. <b>None of them dunks.</b>',
         'Only the control we edited to let go puts the ball through the hoop, and its score barely moves.', body,
         'Success at any step, except TD-MPC2: final step, as its paper scores it. Published checkpoints run with deterministic actions. 1,500 episodes.',
         'Basketball', '03')


# ------------------------------------------------------------------ two rules + reward (opening pair)
def rules_reward():
    theme('slate')
    rows = read(DATA / 'opening_pair.csv')
    W, x0, x1 = 1444, 210, 1190
    X = lambda st: x0 + (x1 - x0) * st / 500  # noqa: E731
    T0, D = 0.4, 5.0
    sweep = dict(x0=x0, x1=x1, t0=T0, d=D)
    when = lambda st: A(k='at', t0=T0 + D * st / 500, d=1)  # noqa: E731
    P = [t(x1 + 26, 26, 'at the end', 29, T['ink3'])]
    for label, col, y in (('A', 'success_A', 50), ('B', 'success_B', 130)):
        P.append(t(0, y + 42, f'{label}: credited', 36, fam='AH'))
        P.append(rect(x0, y, x1 - x0, 56, T['track']))
        on, start = False, 0
        for r in rows + [dict(step='501', **{col: '0'})]:
            st, v = int(r['step']), r[col] == '1'
            if v and not on:
                on, start = True, st
            elif not v and on:
                on = False
                P.append(rect(X(start - 1), y, X(st - 1) - X(start - 1), 56, VIOLET,
                              A(k='play', x=X(start - 1), w=X(st - 1) - X(start - 1), **sweep)))
        end_on = rows[-1][col] == '1'
        P.append(t(x1 + 26, y + 42, 'yes' if end_on else 'no', 38, '#fff' if end_on else T['ink3'], fam='AH', extra=A(k='o', t0=T0 + D, d=0.4)))
    y0, y1 = 690, 330
    Y = lambda v: y0 - (y0 - y1) * v / 4500  # noqa: E731
    P.append(t(0, y1 - 22, 'Cumulative reward', 36, fam='AH'))
    for v in (0, 2000, 4000):
        P.append(f'<line x1="{x0}" x2="{x1}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{T["rule"]}" stroke-width="1.5"/>')
        P.append(t(x0 - 18, Y(v) + 11, f'{v:,}', 30, T['ink3'], 'end'))
    P.append(f'<clipPath id=sweep><rect x="{x0 - 8}" y="0" width="{x1 - x0 + 16}" height="{y0 + 20}" {A(k="play", x=x0 - 8, w=x1 - x0 + 16, **sweep)}/></clipPath><g clip-path="url(#sweep)">')
    for col, color in (('cum_A', VIOLET), ('cum_B', LIME)):
        d = 'M' + ' L'.join(f'{X(int(r["step"])):.1f} {Y(float(r[col])):.1f}' for r in rows)
        P.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="7" stroke-linejoin="round"/>')
    P.append('</g>')
    a, b = float(rows[-1]['cum_A']), float(rows[-1]['cum_B'])
    P.append(t(x1 + 26, Y(a) + 16, f'A {a:,.0f}', 44, VIOLET, fam='AD', extra=A(k='o', t0=T0 + D, d=0.4))
             + t(x1 + 26, Y(b) + 16, f'B {b:,.0f}', 44, LIME, fam='AD', extra=A(k='o', t0=T0 + D, d=0.4)))
    P.append(f'<line x1="{X(93):.1f}" x2="{X(93):.1f}" y1="36" y2="{y0}" stroke="#C9C8D2" stroke-width="2.5" stroke-dasharray="9 7" {when(93)}/>')
    P.append(f'<line x1="{X(169):.1f}" x2="{X(169):.1f}" y1="{130}" y2="{y0}" stroke="{LIME}" stroke-width="3" stroke-dasharray="9 7" {when(169)}/>')
    P.append(t(X(93) - 12, 28, 'step 93: both credited', 30, '#fff', 'end', weight=500, extra=when(93)))
    P.append(t(X(169) + 14, 250, 'step 169: B dunks', 32, LIME, fam='AH', extra=when(169)))
    P.append(f'<line x1="{x0}" x2="{x0}" y1="40" y2="{y0}" stroke="#fff" stroke-width="3" style="opacity:0" {A(k="px", **sweep)}/>')
    for st in (0, 100, 200, 300, 400, 500):
        P.append(t(X(st), y0 + 46, f'{st}', 30, T['ink3'], 'middle'))
    P.append(t(x1, y0 + 92, 'step (12.5 ms each)', 29, T['ink3'], 'end'))
    body = svg(W, y0 + 104, P)
    cell = lambda name, who, a_ok, b_ok: (  # noqa: E731
        f'<div style="background:{NIGHT};padding:26px 30px"><div class=head>{name}</div><div class=note style="margin-bottom:16px">{who}</div>'
        + svg(560, 54, [check(26, 27, 25, a_ok, VIOLET), t(64, 40, 'A', 38, fam='AH'), check(186, 27, 25, b_ok, VIOLET), t(224, 40, 'B', 38, fam='AH'),
                        t(300, 40, 'credited' if a_ok and b_ok else 'B fails', 32, T['ink2'])]) + '</div>')
    body += (f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:26px" {A(k="o", t0=T0 + D + 0.3, d=0.5)}>'
             + cell('Any-step rule', 'Meta-World helper, DP3', True, True) + cell('Final-step rule', 'TD-MPC2, TemporalOT', True, False) + '</div>')
    page('06-rules-reward', 'slate', 'Neither rule checks for a dunk. <b>The reward pays to hold.</b>', None, body,
         'A copies the built-in expert; B learned the same demonstrations with an edited ending. Meta-World 3.1.2, one start, 500 steps.',
         'Basketball', '06')


# ------------------------------------------------------------------ archive: ranking by return
def archive():
    theme('slate')
    allrows = read(DATA / 'archive_returns.csv')
    rows = [r for r in allrows if r['reached_zone'] == '1']
    rets = [float(r['ret']) for r in rows]
    cross = sorted(float(r['ret']) for r in rows if r['through_hoop'] == '1')
    cutoff = sorted((float(r['ret']) for r in allrows), reverse=True)[999]
    W, x0, x1, y0 = 1444, 20, 1424, 470
    lo, hi, nb = 0, 2000, 40
    bw = (hi - lo) / nb
    counts = [sum(lo + i * bw <= v < lo + (i + 1) * bw for v in rets) for i in range(nb)]
    mx = max(counts)
    X = lambda v: x0 + (x1 - x0) * (v - lo) / (hi - lo)  # noqa: E731
    P = []
    for i, c in enumerate(counts):
        h = 330 * c / mx
        P.append(rect(X(lo + i * bw) + 2, y0 - h, X(lo + (i + 1) * bw) - X(lo + i * bw) - 4, h, VIOLET, A(k='h', y=y0 - h, h=h, t0=0.3 + 0.03 * i, d=0.9)))
    P.append(f'<line x1="{x0}" x2="{x1}" y1="{y0}" y2="{y0}" stroke="#C9C8D2" stroke-width="2"/>')
    for j, v in enumerate(cross):
        P.append(f'<circle cx="{X(v):.1f}" cy="{y0 + 44}" r="10" fill="{LIME}" stroke="#0E0E12" stroke-width="2.5" {A(k="o", t0=2.0 + 0.03 * j, d=0.3)}/>')
    late = A(k='o', t0=3.6, d=0.5)
    P.append(f'<line x1="{X(cutoff):.1f}" x2="{X(cutoff):.1f}" y1="70" y2="{y0 + 76}" stroke="#fff" stroke-width="3" stroke-dasharray="10 7" {late}/>')
    P.append(t(X(cutoff) + 16, 92, 'top 1,000 by return', 32, '#fff', fam='AH', extra=late))
    P.append(t(X(cutoff) + 16, 132, f'from {cutoff:,.0f} up', 29, T['ink3'], extra=late))
    P.append(t(X(statistics.median(cross)), y0 + 112, f'the {len(cross)} episodes that put the ball through', 32, LIME, 'middle', 'AH', extra=A(k='o', t0=2.9, d=0.4)))
    for v in (0, 500, 1000, 1500, 2000):
        P.append(t(X(v), y0 + 166, f'{v:,}', 30, T['ink3'], 'middle'))
    P.append(t(x1, y0 + 206, 'episode return', 29, T['ink3'], 'end'))
    body = svg(W, y0 + 216, P)
    page('05-archive', 'slate', 'Rank by reward and <b>the dunks disappear.</b>',
         f'Returns of the {len(rets):,} episodes that reached the scoring zone. A dunk ends the 10-point-per-step stream, so every one ranks low.',
         body, 'Public replay buffer of a SAC agent on Basketball v2 (ml-jku/meta-world), 10,000 episodes. Through: ball centre down through the rim plane within 34 mm of the hoop axis, which clears the rim.',
         'Basketball', '05')


# ------------------------------------------------------------------ ManiSkill: once vs at end (all ten), plus RollBall frames
def maniskill():
    theme('slate')
    comp = Image.open(DISC / 'maniskill' / 'figures' / 'rollball_pass_through.png').convert('RGB')
    w3 = comp.width // 3
    crops = [png64(comp.crop((k * w3 + 60, 280, k * w3 + w3 - 80, comp.height - 30))) for k in range(3)]
    rows = read(DISC / 'maniskill' / 'figures' / 'published_ppo_success_once_vs_at_end_cpu.csv')
    nice = {'PushCube-v1': 'Push Cube', 'PullCube-v1': 'Pull Cube', 'RollBall-v1': 'Roll Ball', 'LiftPegUpright-v1': 'Lift Peg Upright',
            'PushT-v1': 'Push T', 'TwoRobotStackCube-v1': 'Two-robot Stack', 'StackCube-v1': 'Stack Cube', 'PokeCube-v1': 'Poke Cube',
            'TwoRobotPickCube-v1': 'Two-robot Pick', 'PickCube-v1': 'Pick Cube'}
    rows.sort(key=lambda r: int(r['success_at_end']) / int(r['episodes']) - int(r['success_once']) / int(r['episodes']))
    W, x0, x1 = 1444, 400, 1290
    X = lambda p: x0 + (x1 - x0) * p / 100  # noqa: E731
    P = [key(x0, 34, VIOLET, 'credited at some step', disc=True), key(x0 + 420, 34, '#C9C8D2', 'credited at the end', disc=True)]
    for i, r in enumerate(rows):
        n = int(r['episodes'])
        a, b = 100 * int(r['success_once']) / n, 100 * int(r['success_at_end']) / n
        y = 104 + i * 68
        P.append(f'<line x1="{x0}" x2="{x1}" y1="{y}" y2="{y}" stroke="{T["rule"]}" stroke-width="1.5"/>')
        P.append(t(x0 - 26, y + 13, nice[r['env_id']], 36, '#fff', 'end', 'AH'))
        slide = dict(f=X(a), t0=0.6 + 0.1 * i, d=1.4)
        P.append(f'<line x1="{X(b):.1f}" x2="{X(a):.1f}" y1="{y}" y2="{y}" stroke="#C9C8D2" stroke-opacity=".55" stroke-width="6" {A(k="x1", to=X(b), **slide)}/>')
        P.append(f'<circle cx="{X(b):.1f}" cy="{y}" r="14" fill="#C9C8D2" stroke="#0E0E12" stroke-width="3" {A(k="cx", to=X(b), **slide)}/>')
        P.append(f'<circle cx="{X(a):.1f}" cy="{y}" r="14" fill="{VIOLET}" stroke="#0E0E12" stroke-width="3"/>')
    H = 104 + len(rows) * 68
    for p in (0, 50, 100):
        P.append(t(X(p), H + 6, f'{p}%', 30, T['ink3'], 'middle'))
    frames = ''.join(f'<div><img class=shot src="data:image/png;base64,{c}" style="width:468px"><span class=tag>{cap}</span></div>'
                     for c, cap in zip(crops, ('step 46 · credited', 'step 52 · past the goal', 'step 80 · off the table')))
    body = (f'<div class=head>Roll Ball, one rollout of the published PPO policy</div>'
            f'<div style="display:grid;grid-template-columns:repeat(3,468px);gap:20px;margin:18px 0 48px">{frames}</div>'
            f'<div class=head style="margin-bottom:10px">Published PPO checkpoints, run to the end</div>' + svg(W, H + 18, P))
    page('07-maniskill', 'slate', 'Credited on the way past. <b>Gone by the end.</b>',
         'Roll Ball counts any instant the ball is over the goal. All 830 official demos end with the ball still rolling across it.', body,
         'mani_skill 3.0.1, CPU physics (the checkpoints were trained on GPU), deterministic actions, 50 to 100 episodes per task.',
         "Scored before it's done", '07')


# ------------------------------------------------------------------ SimplerEnv
def simpler():
    theme('slate')
    rows = [r for r in read(DISC / 'vla-sims' / 'simplerenv' / 'hover_episodes.csv') if r['variant'] == 'hover']
    tasks = [('carrot', 'Carrot on plate'), ('spoon', 'Spoon on towel'), ('eggplant', 'Eggplant in basket'), ('stack', 'Block on block')]
    W, x0, span = 1444, 420, 760
    P = []
    for i, (k, label) in enumerate(tasks):
        g = [r for r in rows if r['task'] == k]
        hit = sum(r['official_verdict_success'] == 'True' and r['last_grasped'] == 'True' for r in g)
        y = 6 + i * 82
        P.append(t(x0 - 26, y + 42, label, 36, '#fff', 'end', 'AH'))
        P.append(rect(x0, y + 8, span, 50, T['track']) + rect(x0, y + 8, span * hit / len(g), 50, VIOLET))
        P.append(t(x0 + span + 24, y + 48, f'{hit} of {len(g)}', 44, '#fff', fam='AD'))
    mark = f'box-shadow:inset 0 -6px 0 {LIME};padding-bottom:2px'
    code = (f'<div style="background:#17161F;border:1.5px solid #34343F;padding:30px 34px;font:400 33px/1.62 Consolas,monospace;color:#E8E5FA;margin-bottom:22px">'
            '<span style="color:#9A99A6">put_on_in_scene.py</span><br>'
            'src_on_target = xy_flag and z_flag<br>'
            f'<span style="{mark}">ignore_actor_names = [tgt_obj_name] + robot_link_names</span><br>'
            '<span style="color:#9A99A6">...</span><br>'
            f'<span style="{mark}">success = src_on_target</span></div>')
    notes = (f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:24px;margin-bottom:46px">'
             f'<div class=head style="font-size:36px">The contact check skips the robot.</div>'
             f'<div class=head style="font-size:36px">Nothing checks for a release.</div></div>')
    body = code + notes + '<div class=head style="margin-bottom:16px">A robot that never lets go, credited</div>' + svg(W, 334, P)
    page('08-simpler', 'slate', 'The robot <b>never has to let go.</b>',
         'Grasp, carry over the target, hold: credited with the object still in the gripper, a median 1.4 cm above the target.',
         body, 'Scripted policy, 24 episodes per task; published VLA policies were not run. The contact check runs only for carrot and block. Reported in SimplerEnv issues #113 and #129; the rates are new.',
         "Scored before it's done", '08')


# ------------------------------------------------------------------ ACT (published): transfer + insertion
def act():
    theme('slate')
    tr = read(DATA / 'act_published.csv')
    ins = read(DISC / 'act-insertion' / 'figures' / 'fig4_data_policy_episodes.csv')
    ins_c = [r for r in ins if r['success_500'] == 'True']
    t_ok = sum('sustained' in r['category'] for r in tr)
    i_ok = sum(r['category'] == 'sustained insertion' for r in ins_c)
    i_end = sum(r['end_reward'] in ('4', '4.0') for r in ins_c)
    W = 1444
    P = []

    def seg(y, ok, n, label_ok, label_rest):
        w = W * ok / n
        P.append(rect(0, y, w - 4, 68, LIME) + rect(w + 4, y, W - w - 4, 68, '#5B5A68'))
        P.append(t(26, y + 47, f'{ok} {label_ok}', 34, '#0E0E12', weight=700))
        P.append(t(W, y + 112, f'{n - ok} {label_rest}', 30, T['ink3'], 'end'))
    P.append(t(0, 44, f'Transfer Cube: {len(tr)} credited handoffs', 38, fam='AH'))
    seg(68, t_ok, len(tr), 'end with the receiver holding the cube alone', 'dropped after credit')
    P.append(t(0, 270, f'Insertion: {len(ins_c)} credited episodes', 38, fam='AH'))
    seg(294, i_ok, len(ins_c), 'keep the peg inserted, in mid-air, to the end', 'other outcomes')
    P.append(t(0, 492, f'But only {i_end} of the {len(ins_c)} still show the reward at the last step:', 36, '#fff', weight=500))
    P.append(t(0, 540, 'pin contact flickers. A final-step rule would fail 31 real insertions.', 36, T['ink2']))
    body = svg(W, 560, P)
    page('13-act', 'slate', 'Here the score is <b>early, not wrong.</b>',
         'Credit arrives a median 0.38 s before the giving arm lets go, but the outcomes are real.', body,
         'LeRobot act_aloha_sim_transfer_cube_human (150 episodes, 400 steps) and act_aloha_sim_insertion_human (500 episodes, run to ACT\'s 500 steps), gym-aloha.',
         'What held up', '13')


# ------------------------------------------------------------------ Meta-World joint limits
def limits():
    theme('paper')
    base = DISC / 'metaworld' / 'figures'
    imgs = [png64(Image.open(SRC / 'renders' / n).crop((0, 200, 1492, 1498))) for n in ('lever_stop.png', 'lever_success.png')]
    val = {(r['task'], r['condition']): int(r['any_step_success']) for r in read(base / 'fig4_stiff_limit_success.csv')}
    tasks = [('lever-pull-v3', 'Lever Pull'), ('button-press-topdown-v3', 'Button Press Topdown'), ('button-press-v3', 'Button Press'),
             ('button-press-wall-v3', 'Button Press Wall'), ('button-press-topdown-wall-v3', 'Topdown Wall'), ('drawer-open-v3', 'Drawer Open (control)')]
    W, x0, x1 = 1444, 500, 1300
    X = lambda p: x0 + (x1 - x0) * p / 100  # noqa: E731
    P = [key(x0, 34, VIOLET, 'as shipped', disc=True), key(x0 + 270, 34, T['ink'], 'one joint limit stiffer', disc=True)]
    for i, (k, label) in enumerate(tasks):
        y = 104 + i * 68
        a, b = val[k, 'default'], val[k, 'stiff']
        P.append(f'<line x1="{x0}" x2="{x1}" y1="{y}" y2="{y}" stroke="{T["rule"]}" stroke-width="1.5"/>')
        P.append(t(x0 - 26, y + 13, label, 36, fam='AH', anchor='end'))
        slide = dict(f=X(a), t0=0.6 + 0.12 * i, d=1.4)
        P.append(f'<line x1="{X(b):.1f}" x2="{X(a):.1f}" y1="{y}" y2="{y}" stroke="{T["ink3"]}" stroke-opacity=".5" stroke-width="6" {A(k="x1", to=X(b), **slide)}/>')
        P.append(f'<circle cx="{X(b):.1f}" cy="{y}" r="14" fill="{T["ink"]}" stroke="{T["bg"]}" stroke-width="3" {A(k="cx", to=X(b), **slide)}/>')
        P.append(f'<circle cx="{X(a):.1f}" cy="{y}" r="14" fill="{VIOLET}" stroke="{T["bg"]}" stroke-width="3"/>')
    H = 104 + len(tasks) * 68
    for p in (0, 50, 100):
        P.append(t(X(p), H + 6, f'{p}%', 30, T['ink3'], 'middle'))
    panel = lambda img, head, sub: (f'<div><img class=shot src="data:image/png;base64,{img}" style="width:712px">'  # noqa: E731
                                    f'<div class=head style="margin-top:18px">{head}</div><div class=note>{sub}</div></div>')
    body = (f'<div style="display:grid;grid-template-columns:712px 712px;gap:20px;margin-bottom:30px">'
            + panel(imgs[0], 'At its declared stop: no credit', 'Posed by us for comparison')
            + panel(imgs[1], 'Expert, first success: credited', 'Lever forced 84° past its stop')
            + '</div><div class=head style="margin-bottom:10px">Expert success, 100 layouts per task</div>' + svg(W, H + 18, P))
    page('09-limits', 'paper', 'Success that exists <b>only because joints are soft.</b>',
         "The success threshold sits past the joint's own limit. The expert pushes through it.", body,
         'Any-step success, MT1 seeds 7 and 8, MuJoCo 3.3. Even as shipped, Lever Pull ends 0% at the final step. Renders: the simulator states re-rendered in Blender; the violet wedge marks the angles the check credits.',
         'Scored for the wrong thing', '09')


# ------------------------------------------------------------------ Shadow Hand quaternion sign
def hand():
    theme('paper')
    gym = DISC / 'gymrobotics' / 'data'
    frames = [png64(Image.open(SRC / 'renders' / n).crop((48, 48, 1450, 731))) for n in ('hand_shortest.png', 'hand_long_way.png')]
    rows = read(gym / 'hand_rotation_sign_summary.csv')
    label = {'HandManipulateBlockRotateParallel-v1': 'Block, parallel', 'HandManipulateBlockRotateZ-v1': 'Block, Z',
             'HandManipulateBlockRotateXYZ-v1': 'Block, XYZ', 'HandManipulateEggRotate-v1': 'Egg, rotate',
             'HandManipulateBlock-v1': 'Block, full', 'HandManipulateEgg-v1': 'Egg, full',
             'HandManipulatePenRotate-v1': 'Pen, rotate*', 'HandManipulatePen-v1': 'Pen, full*'}
    rows = sorted((r for r in rows if r['env_id'] in label), key=lambda r: -float(r['shortest_rotation_rejected_pct']))
    W, x0, span = 1444, 330, 900
    P = []
    for i, r in enumerate(rows):
        y = 6 + i * 70
        v = float(r['shortest_rotation_rejected_pct'])
        P.append(t(x0 - 26, y + 40, label[r['env_id']], 36, fam='AH', anchor='end'))
        P.append(rect(x0, y + 8, span, 46, T['track']) + rect(x0, y + 8, span * v / 100, 46, T['ink']))
        P.append(t(x0 + span * v / 100 + 20, y + 46, f'{v:.0f}%', 42, fam='AD'))
    H = 6 + len(rows) * 70
    panel = lambda img, head, color, sub: (  # noqa: E731
        f'<div><img class=shot src="data:image/png;base64,{img}" style="width:712px">'
        f'<div class=head style="margin-top:18px;color:{color}">{head}</div><div class=note>{sub}</div></div>')
    body = (f'<div style="display:grid;grid-template-columns:712px 712px;gap:20px;margin-bottom:30px">'
            + panel(frames[0], 'Turned +90°: scored a failure', T['ink'], 'The short way')
            + panel(frames[1], 'Turned −270°: scored a success', DEEP, 'The long way, same final pose')
            + '</div><div class=head style="margin-bottom:14px">Short turn onto the goal scored a failure, 2,000 episodes each</div>' + svg(W, H, P))
    page('10-hand', 'paper', 'Same pose. <b>Opposite verdicts.</b>',
         'The check ignores that q and −q are the same rotation, so a correct pose can fail.', body,
         '*Pen: 8% of goals can never be credited, even placed exactly. Reported in issue #359 (fix proposed in PR #360); the rates are new. Renders: the simulator states re-rendered in Blender, the block in its own lettered texture; the faint block is the goal.',
         'Scored for the wrong thing', '10')


# ------------------------------------------------------------------ FrankaKitchen thresholds
def kitchen():
    theme('paper')
    rows = read(DISC / 'gymrobotics' / 'data' / 'kitchen_threshold_summary.csv')
    nice = {'slide cabinet': 'Slide cabinet', 'microwave': 'Microwave', 'hinge cabinet': 'Hinge cabinet',
            'light switch': 'Light switch', 'bottom burner': 'Bottom knob', 'top burner': 'Top knob'}
    W, x0, span = 1444, 310, 800
    P = [t(x0, 30, 'closed', 29, T['ink3']), t(x0 + span, 30, 'fully open', 29, T['ink3'], 'end'), t(x0 + span + 30, 30, 'credited', 29, T['ink3'])]
    for i, r in enumerate(rows):
        lo, hi = [float(v) for v in r['joint_range'].strip('[]').split(',')]
        limit = hi if abs(hi) > abs(lo) else lo
        a, b = [float(v) for v in r['credited_interval'].strip('[]').split(',')]
        f1, f2 = sorted((abs(a) / abs(limit), abs(b) / abs(limit)))
        g = abs(float(r['goal_value'])) / abs(limit)
        y = 60 + i * 92
        P.append(t(x0 - 26, y + 40, nice[r['task']], 36, fam='AH', anchor='end'))
        P.append(rect(x0, y + 8, span, 46, T['track']) + rect(x0 + span * f1, y + 8, span * (f2 - f1), 46, VIOLET))
        P.append(rect(x0 + span * g - 3, y - 4, 6, 70, T['ink']))
        if r['task'] == 'light switch':
            note = f'{100 * f1:.0f}–{100 * f2:.0f}%'
        elif r['task'] == 'slide cabinet':
            note = f'{abs(a) * 100:.0f}–{abs(b) * 100:.0f} cm'
        else:
            d1, d2 = sorted((abs(a) * 57.2958, abs(b) * 57.2958))
            note = f'{d1:.0f}–{d2:.0f}°'
        P.append(t(x0 + span + 30, y + 46, note, 42, DEEP if r['task'] == 'slide cabinet' else T['ink'], fam='AD'))
    H = 60 + len(rows) * 92
    P.append(key(x0, H + 34, VIOLET, 'credited span'))
    P.append(rect(x0 + 290, H + 2, 6, 40, T['ink']) + t(x0 + 312, H + 34, 'stated goal', 32, T['ink2'], weight=500))
    page('11-kitchen', 'paper', '"Slide open the cabinet" <b>counts at 7&nbsp;cm.</b>',
         "One tolerance, 0.3, in each joint's raw units: 30 cm of slack for a sliding door, 17° for a hinge.",
         svg(W, H + 52, P), 'At first credit, 43 human demonstrations had the door a median 8.4 cm open of 44. All stay credited: the default evaluation never re-checks a completed subtask.',
         'Scored for the wrong thing', '11')


# ------------------------------------------------------------------ Plate Slide Side
def plate():
    theme('paper')
    rows = read(DATA / 'plate_targets.csv')
    img = base64.b64encode((SRC / 'renders' / 'plate_targets.png').read_bytes()).decode()
    gaps = {k: [float(r['gap_mm']) for r in rows if r['task'] == k] for k in ('plate-slide-v3', 'plate-slide-side-v3')}
    W = 616
    P = [t(0, 40, 'Cabinet-to-target gap', 36, fam='AH')]
    for i, (k, label) in enumerate((('plate-slide-v3', 'Plate Slide'), ('plate-slide-side-v3', 'Plate Slide Side'))):
        y = 160 + i * 220
        P.append(t(0, y - 46, label, 32, T['ink2'], weight=500))
        P.append(f'<line x1="20" x2="{W - 20}" y1="{y}" y2="{y}" stroke="{T["rule"]}" stroke-width="2"/>')
        for g in gaps[k]:
            P.append(f'<circle cx="{20 + g / 80 * (W - 60):.1f}" cy="{y}" r="12" fill="{VIOLET}" stroke="{T["bg"]}" stroke-width="2.5" opacity=".9"/>')
        m = max(gaps[k])
        P.append(t(0, y + 70, 'always 0 mm' if m == 0 else f'{min(gaps[k]):.0f}–{m:.0f} mm', 46, DEEP if m else T['ink'], fam='AD'))
    for v in (0, 40, 80):
        P.append(t(20 + v / 80 * (W - 60), 590, f'{v} mm', 29, T['ink3'], 'start' if v == 0 else ('end' if v == 80 else 'middle')))
    body = (f'<div style="display:grid;grid-template-columns:790px 1fr;gap:38px;align-items:start">'
            f'<div><img class=shot src="data:image/png;base64,{img}" style="width:790px">'
            f'<div class=head style="margin-top:18px">All 50 layouts: the same cabinet</div><div class=note>Violet: the scored targets (overlay)</div></div>'
            f'{svg(W, 610, P)}</div>')
    page('12-plate', 'paper', 'The goal moves. <b>The cabinet doesn\'t.</b>',
         'A reset line writes to a value MuJoCo recomputes, so the cabinet never moves to the new goal.', body,
         'sawyer_plate_slide_side_v3.py:114. In the sister task the cabinet follows the target. Render: the simulator state re-rendered in Blender, arm hidden, targets drawn as violet discs. No earlier report found.',
         'Scored for the wrong thing', '12')


# ------------------------------------------------------------------ closing card: four questions
def questions():
    theme('violet')
    qs = [('Any step, or the final step?', 'Under one rule a dunk changes nothing. Under the other it is a failure.'),
          ('Does evaluation stop at the first success?', 'Then nobody records what the robot does next.'),
          ('What does the check measure, in code?', 'Read the success function, not the task description.'),
          ('What does the robot do next?', 'Run past the credit: does it hold, drop, undo or finish?')]
    rows = ''.join(f'<div style="display:grid;grid-template-columns:150px 1fr;align-items:start;padding:34px 0;border-top:2px solid {SOFT}">'
                   f'<div style="font:400 92px/0.8 AD;color:{SOFT}">{i + 1:02d}</div>'
                   f'<div><div style="font:400 52px/1.02 AH;margin-bottom:12px">{q}</div><div class=note style="font-size:35px;margin:0">{a}</div></div></div>'
                   for i, (q, a) in enumerate(qs))
    page('14-questions', 'violet', 'Four questions for <b>any robot success rate.</b>', None,
         f'<div style="margin-top:20px;border-bottom:2px solid {SOFT}">{rows}</div>',
         'From our audit of eight benchmarks. Each question found something.', 'What to ask', '14')


FIGS = dict(where=where, scoreboard=scoreboard, rules_reward=rules_reward, archive=archive, maniskill=maniskill, simpler=simpler,
            act=act, limits=limits, hand=hand, kitchen=kitchen, plate=plate, questions=questions)


def render(stems):
    MEDIA.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={'width': 1700, 'height': 1400})
        for html in sorted(BUILD.glob('*.html')):
            if (stems and html.stem not in stems) or html.stem == 'cover':
                continue
            pg.goto(html.resolve().as_uri())
            fonts = pg.evaluate("async()=>{await Promise.all([...document.fonts].map(f=>f.load()));await document.fonts.ready;"
                                "return [...document.fonts].filter(f=>f.status!=='loaded').map(f=>f.family)}")
            dest = ROOT / 'followup' / 'media' if html.stem.startswith('f') else MEDIA
            dest.mkdir(parents=True, exist_ok=True)
            pg.locator('main').screenshot(path=str(dest / f'{html.stem}.png'))
            over = pg.evaluate("()=>[...document.querySelectorAll('main *')].filter(e=>e.clientWidth && e.scrollWidth>e.clientWidth+3).map(a=>a.className||a.tagName)")
            print(html.stem, 'overflow:', over[:4], 'fonts failed:', fonts)
        b.close()


MOTION = {'scoreboard': ('03-scoreboard', 4.1), 'rules_reward': ('06-rules-reward', 6.3), 'archive': ('05-archive', 4.2),
          'maniskill': ('07-maniskill', 3.6), 'limits': ('09-limits', 3.4)}


def motion(names, fps=30, hold=2.6, lead=0.25):
    """Capture each figure's timeline frame by frame (deterministic, no wall-clock animation) into an MP4 whose last
    frame is the static PNG. Frames go to D: and are deleted after encoding."""
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={'width': 1700, 'height': 1800})
        for n in names:
            stem, dur = MOTION[n]
            tmp = MOTION_DIR / stem
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            pg.goto((BUILD / f'{stem}.html').resolve().as_uri())
            pg.evaluate("async()=>{await Promise.all([...document.fonts].map(f=>f.load()));await document.fonts.ready}")
            box = pg.locator('main').bounding_box()
            clip = dict(x=box['x'], y=box['y'], width=box['width'], height=box['height'] - box['height'] % 2)
            frames = int((dur + hold) * fps)
            for i in range(frames):
                pg.evaluate(f'setT({i / fps - lead})')
                pg.screenshot(path=str(tmp / f'{i:04d}.png'), clip=clip)
            dest = (ROOT / 'followup' / 'media' if stem.startswith('f') else MEDIA) / f'{stem}.mp4'
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', str(tmp / '%04d.png'),
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '14', '-preset', 'slow', '-tune', 'animation',
                            '-movflags', '+faststart', str(dest)], check=True)
            shutil.rmtree(tmp)
            print(stem, 'motion', frames, 'frames', f'{dest.stat().st_size / 1e6:.1f} MB')
        b.close()


def gifs(names):
    """GIF twins of the motion MP4s (X autoplays and loops GIFs): 1200 px, 20 fps, 128 colours, ordered dither."""
    for n in names:
        stem = MOTION[n][0]
        mp4 = (ROOT / 'followup' / 'media' if stem.startswith('f') else MEDIA) / f'{stem}.mp4'
        vf = ('fps=20,scale=1200:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=full[p];'
              '[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(mp4), '-vf', vf, '-loop', '0', str(mp4.with_suffix('.gif'))], check=True)
        print(stem, 'gif', f'{mp4.with_suffix(".gif").stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--gif']:
        gifs(sys.argv[2:] or list(MOTION))
        sys.exit()
    if sys.argv[1:2] == ['--motion']:
        motion(sys.argv[2:] or list(MOTION))
        sys.exit()
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        FIGS[n]()
    built = {n.replace('_', '-') for n in names}
    render(None if not sys.argv[1:] else [h.stem for h in BUILD.glob('*.html') if any(n in h.stem for n in built)])
