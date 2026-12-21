"""Count X (Twitter) post length for every blockquoted post in a Markdown file.

Usage: python xcount.py ../publishing.md

A post is a run of consecutive lines starting with '>'. Weighting follows twitter-text v3:
code points in U+0000-10FF, U+2000-200D, U+2010-201F and U+2032-2037 count 1, everything else
(emoji, U+2212 minus, U+2192 arrow, U+2026 ellipsis) counts 2, and every URL counts 23.
The placeholder [link] is counted as a URL because the real link will replace it.
"""
import re
import sys
import unicodedata
from pathlib import Path

LIMIT = 280
ONE = ((0x0000, 0x10FF), (0x2000, 0x200D), (0x2010, 0x201F), (0x2032, 0x2037))
URL = re.compile(r'https?://\S+|\[link\]')


def weight(text):
    text = unicodedata.normalize('NFC', text)
    n = 23 * len(URL.findall(text))
    for ch in URL.sub('', text):
        cp = ord(ch)
        n += 1 if any(a <= cp <= b for a, b in ONE) else 2
    return n


def posts(md):
    block, out = [], []
    for line in md.splitlines() + ['']:
        if line.startswith('>'):
            block.append(line[1:].removeprefix(' '))
        elif block:
            out.append('\n'.join(block).strip())
            block = []
    return out


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')  # Windows consoles default to cp1252, which lacks U+2212
    worst = 0
    for i, p in enumerate(posts(Path(sys.argv[1]).read_text(encoding='utf-8')), 1):
        w = weight(p)
        worst = max(worst, w)
        flag = 'OVER' if w > LIMIT else 'ok'
        print(f'{i:2d} [{w:3d}] {flag}  {p[:70]!r}')
    sys.exit(1 if worst > LIMIT else 0)
