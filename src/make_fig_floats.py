# -*- coding: utf-8 -*-
"""Split manuscript/figures.tex into one file per figure under floats/.

Why - the body does \\input{floats/fig_<key>} where it cites a figure. Those
files used to be written by hand, so they were a second copy of figures.tex;
renumbering a figure changed one side only and the body pointed at an old file
name (2026-10-25). figures.tex is now the single source and this script
derives the rest. src/make_tables.py does the same for the tables.
"""

import io
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAN = os.path.join(ROOT, "manuscript")
SRC = os.path.join(MAN, "figures.tex")
OUT = os.path.join(MAN, "floats")


def main():
    raw = io.open(SRC, encoding="utf-8").read()
    blocks = re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", raw, re.S)
    assert blocks, "no figure environment found in figures.tex"
    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    keys = []
    for b in blocks:
        m = re.search(r"\\label\{fig:([^}]+)\}", b)
        assert m, "a figure has no label"
        key = m.group(1)
        assert key not in keys, "duplicate label: %s" % key
        keys.append(key)
        g = re.search(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", b)
        assert g, "a figure has no includegraphics: %s" % key
        pdf = os.path.join(ROOT, "figures", g.group(1))
        if not os.path.exists(pdf):
            print("  note: the figure file does not exist yet - %s" % g.group(1))
        p = os.path.join(OUT, "fig_%s.tex" % key)
        io.open(p, "w", encoding="utf-8").write(b.strip() + "\n")
    # stops a stale derived file from leaving the body pointing at an old figure
    for f in sorted(os.listdir(OUT)):
        if f.startswith("fig_") and f[4:-4] not in keys:
            os.remove(os.path.join(OUT, f))
            print("  removed: floats/%s (not in figures.tex)" % f)
    print("saved to %s: %d figures" % (os.path.relpath(OUT, ROOT), len(keys)))
    for i, k in enumerate(keys, 1):
        print("  Figure %d  fig:%s" % (i, k))


if __name__ == "__main__":
    main()
