"""2000x800 X Article header in the article's cover style: violet glow field, Anybody claim, lime phrase, and the
released TD-MPC2 checkpoint at env step 200 re-rendered in Blender from the recorded simulator state (src/blender).

Run with a Python that has Playwright, numpy and Pillow:  python x-article-v2/src/cover.py [hero.png]
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

SRC = Path(__file__).resolve().parent
BUILD = SRC / 'build2'
HERO = SRC / 'renders' / 'hero_evidence.png'


def field(path, W=2000, H=800):
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((x / W - 0.72) / 0.55) ** 2 + ((y / H - 0.52) / 0.95) ** 2)
    t = np.clip(1 - d, 0, 1) ** 1.6
    rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)  # noqa: E731
    img = rgb('6C64DD')[None, None] * (1 - t[..., None]) + rgb('7C75EA')[None, None] * t[..., None]
    c = np.clip((np.sqrt((x / W - 0.5) ** 2 + (y / H - 0.5) ** 2) - 0.42) / 0.4, 0, 1) ** 1.5
    img = img * (1 - c[..., None]) + rgb('5F57D4')[None, None] * c[..., None]
    img += np.random.default_rng(7).uniform(-1.2, 1.2, img.shape)
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), 'RGB').save(path)


def main(hero):
    BUILD.mkdir(parents=True, exist_ok=True)
    field(BUILD / 'field_cover.png')
    art = f'<img class=hero src="{Path(hero).resolve().as_uri()}">' if Path(hero).exists() else ''
    fonts = ''.join(f'@font-face{{font-family:{fam};src:url(../fonts/{f}.ttf);font-weight:{w}}}' for fam, f, w in (
        ('AD', 'AnybodyDeck-Display', 400), ('AT', 'AtkinsonHyperlegibleNext-Regular', 400), ('AT', 'AtkinsonHyperlegibleNext-Medium', 500)))
    html = f"""<!doctype html><meta charset=utf-8><style>{fonts}
body{{margin:0}}main{{width:2000px;height:800px;position:relative;overflow:hidden;background:url(field_cover.png);color:#fff}}
.l{{position:absolute;left:140px;top:0;bottom:0;width:1000px;display:flex;flex-direction:column;justify-content:center}}
h1{{font:400 128px/0.9 AD;letter-spacing:-0.03em;margin:0}}h1 b{{font-weight:400;color:#D4FF3F;display:block}}
p{{font:400 32px/1.36 AT;color:#F1EFFD;margin:36px 0 0;max-width:780px}}
.hero{{position:absolute;right:40px;top:50%;transform:translateY(-50%);max-height:760px;max-width:940px}}
.cap{{position:absolute;right:64px;bottom:30px;font:500 19px/1 AT;color:#E8E5FA;opacity:.85}}
</style><main><div class=l>
<h1>100% success.<b>Zero dunks.</b></h1>
<p>Published robot policies ace Meta-World's dunk test without one dunk. Inside the success checks of eight robot benchmarks.</p></div>
{art}<div class=cap>Released TD-MPC2 checkpoint, step 200, re-rendered from the simulator state</div></main>"""
    (BUILD / 'cover.html').write_text(html, encoding='utf-8')
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={'width': 2000, 'height': 800})
        pg.goto((BUILD / 'cover.html').resolve().as_uri())
        pg.evaluate("async()=>{await Promise.all([...document.fonts].map(f=>f.load()));await document.fonts.ready}")
        pg.locator('main').screenshot(path=str(SRC.parent / 'media' / '00-cover.png'))
        b.close()
    print('cover written', 'with hero' if art else 'WITHOUT hero (render not found)')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else HERO)
