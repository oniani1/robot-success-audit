"""Build offline reading copies of the drafts, with every figure and clip in place:
x-article-v2/preview.html from article.md, and x-article-v2/followup/preview.html from followup/article.md.

Media stay as relative links, so keep each preview next to its media folder.
Each media item carries a grey tag naming its file, which marks where to upload it when pasting into X.
Run with a Python that has the `markdown` package:  python x-article-v2/src/build_preview.py
"""
import os
import re
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / 'src' / 'fonts'

CSS = """
@font-face{font-family:AD;src:url(FONTS_URL/AnybodyDeck-Display.ttf)}
@font-face{font-family:AH;src:url(FONTS_URL/AnybodyDeck-Heading.ttf)}
@font-face{font-family:AT;src:url(FONTS_URL/AtkinsonHyperlegibleNext-Regular.ttf);font-weight:400}
@font-face{font-family:AT;src:url(FONTS_URL/AtkinsonHyperlegibleNext-Medium.ttf);font-weight:500}
@font-face{font-family:AT;src:url(FONTS_URL/AtkinsonHyperlegibleNext-Bold.ttf);font-weight:700}
html{background:#F4F3F8;color:#17161F}
body{margin:0;font:400 19px/1.62 AT,system-ui,sans-serif}
main{max-width:720px;margin:0 auto;padding:40px 22px 90px}
h1{font:400 50px/0.98 AD;letter-spacing:-0.028em;margin:30px 0 16px}
h2{font:400 32px/1.02 AD;letter-spacing:-0.02em;margin:60px 0 14px}
h3{font:400 23px/1.15 AH;margin:42px 0 8px;color:#4A42C0}
p,li{margin:0 0 16px}ul{padding-left:22px}
a{color:#4A42C0;text-underline-offset:3px}
code{font:500 16px Consolas,monospace;background:#E8E5FA;padding:1px 5px}
blockquote{margin:0 0 24px;padding:16px 20px;background:#0E0E12;color:#fff}
blockquote code{background:#2A2476;color:#fff}
img,video{display:block;width:100%;height:auto;margin:28px 0 6px;background:#0E0E12}
img.wide,video.wide{width:min(1000px,calc(100vw - 32px));margin-left:50%;transform:translateX(-50%)}
.tag{font:500 13px/1.4 AT;color:#6E6C7C;margin:0 0 14px}
p.dek{font:400 21px/1.5 AT;color:#4B4958}
p.cap{font-size:15.5px;color:#4B4958;margin-top:0}
.banner{background:#D4FF3F;color:#17161F;font:500 14px/1.5 AT;padding:10px 16px;outline:1px solid #17161F}
strong{font-weight:700}
p.dek em,p.cap em{font-style:normal}
"""


def media_tag(src):
    return f'<div class="tag">&#9650; upload {src} here</div>'


def build(md_path, out_path, banner, cover=None):
    html = markdown.markdown(md_path.read_text(encoding='utf-8'), extensions=['sane_lists'])

    def video(m):
        alt, src = m.group(1), m.group(2)
        poster = src[:-4] + '.jpg'
        attr = f' poster="{poster}"' if (out_path.parent / poster).exists() else ''
        return f'<video src="{src}"{attr} controls loop muted playsinline preload="metadata" aria-label="{alt}"></video>{media_tag(src)}'

    html = re.sub(r'<p><img alt="([^"]*)" src="([^"]+\.mp4)"\s*/?></p>', video, html)
    def still(m):
        alt, src = m.group(1), m.group(2)
        clip = src[:-4] + '.mp4'
        if (out_path.parent / clip).exists():
            return (f'<video class="wide" src="{clip}" poster="{src}" autoplay loop muted playsinline aria-label="{alt}"></video>'
                    f'<div class="tag">&#9650; upload {clip} here (motion version; {src} is the same figure, still)</div>')
        return f'<img class="wide" alt="{alt}" src="{src}">{media_tag(src)}'

    html = re.sub(r'<p><img alt="([^"]*)" src="([^"]+\.png)"\s*/?></p>', still, html)
    html = re.sub(r'<p><em>([^<]{0,400})</em></p>', r'<p class="cap"><em>\1</em></p>', html)
    html = re.sub(r'(</h1>\s*)<p class="cap">', r'\1<p class="dek">', html, count=1)
    fonts_url = Path(os.path.relpath(FONTS, out_path.parent)).as_posix()
    head = f'<div class="banner">{banner}</div>'
    if cover:
        head += f'<img class="wide" alt="Header image" src="{cover}">{media_tag(cover + " as the header image")}'
    page = (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Preview: {md_path.parent.name}/{md_path.name}</title><style>{CSS.replace("FONTS_URL", fonts_url)}</style>'
            f'<main>{head}{html}</main></html>')
    out_path.write_text(page, encoding='utf-8')
    print(out_path.relative_to(ROOT.parent), len(page), 'bytes')


if __name__ == '__main__':
    build(ROOT / 'article.md', ROOT / 'preview.html',
          'DRAFT, NOT PUBLISHED · offline preview of the X Article', cover='media/00-cover.png')
    build(ROOT / 'followup' / 'article.md', ROOT / 'followup' / 'preview.html',
          'DRAFT, HOLD UNTIL ORGANIZERS REPLY · follow-up on physical and agent leaderboards')
