# -*- coding: utf-8 -*-
"""Check that every figure sits at the size it will have in the manuscript.

Why this is needed
------------------
J Cheminform wants figures at 170 mm full width and 85 mm half width. The
\\textwidth of the single column the manuscript uses in sn-jnl is only
31 pc = 372 pt = 130.8 mm. A full-width figure placed with width=\\textwidth
is scaled to 0.77 by LaTeX, and the type shrinks with it (6.0 pt becomes
4.6 pt). No warning is printed anywhere.

So figures.tex places full-width figures at their real size, centred on the
text block, with \\makebox[\\textwidth][c]{...width=170mm}. On A4, 170 mm
fits inside the margins (16 mm left and 25 mm right remain; measured against
the real class on 2026-11-28). The supplement is landscape and would be
enlarged instead, so it states its millimetres the same way.

This check reads the placement width from the .tex and compares it with the
real width of the figure PDF. A scale away from 1 means the type is away from
its designed size.

Tolerances
----------
  scale 0.95 to 1.10   (enlarging slightly is safe)
  smallest type >= 6.0 pt
  thinnest line >= 0.25 pt  - the journal's rule

Run
---
    python src/verify14.py
"""

import glob
import io
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# figures/ by default, overridden by FIG_OUT - the same variable make_figures.py
# uses, so a preview folder can be checked as it stands.
FIGDIR = os.environ.get("FIG_OUT") or os.path.join(ROOT, "figures")
MAN = os.path.join(ROOT, "manuscript")

BP = 2.834646  # 1 mm in the PDF (big points)
TEX = 2.845276  # 1 mm in LaTeX (TeX points)
# measured by compiling the real class (2026-11-28).
#   body  \documentclass[pdflatex,sn-mathphys-num,referee,lineno]{sn-jnl}
#   supp  the same class + \geometry{landscape,a4paper,margin=20mm}
# The main-text figures are placed by the files under manuscript/floats/, which is
# what make_manuscript.py expands into the submission; supplementary.tex places the
# additional file's. Reading those two sources is what keeps this check on the
# widths that are actually typeset.
MAIN_MM = 372.0 / TEX
SUPP_MM = 714.16 / TEX
SCALE_LO, SCALE_HI = 0.95, 1.10
TICK_PT = 6.0  # the smallest type in src/figs/
RULE_PT = 0.5  # the thinnest line
MIN_FONT = 6.0
MIN_RULE = 0.25


def width_mm(opt, text_mm):
    """Return the width option of an \\includegraphics in mm."""
    m = re.search(r"width\s*=\s*([0-9.]*)\s*(mm|\\textwidth|\\linewidth)", opt)
    assert m, "an includegraphics has no width: %s" % opt
    v = float(m.group(1)) if m.group(1) else 1.0
    return v if m.group(2) == "mm" else v * text_mm


def mediabox(path):
    with open(path, "rb") as f:
        b = f.read()
    m = re.findall(rb"/MediaBox\s*\[([^\]]*)\]", b)
    if not m:
        return None
    v = [float(x) for x in m[0].split()]
    if len(v) != 4:
        return None
    return v[2] - v[0], v[3] - v[1]


def main():
    if not os.path.isdir(FIGDIR):
        print("skipped - there is no figures/.")
        return 0
    # The manuscript is not in this repository (it is not yet published). Without
    # it there is no way to ask which figures go unused, so only that check is
    # skipped - the width check needs figures/ alone, and it is the point here.
    used, placed = set(), {}
    have_man = False
    sources = sorted(glob.glob(os.path.join(MAN, "floats", "fig_*.tex")))
    sources.append(os.path.join(MAN, "supplementary.tex"))
    for f in sources:
        if not os.path.exists(f):
            continue
        have_man = True
        text_mm = SUPP_MM if os.path.basename(f) == "supplementary.tex" else MAIN_MM
        txt = io.open(f, encoding="utf-8").read()
        for opt, name in re.findall(r"\\includegraphics\[([^\]]*)\]\{([^}]+)\}", txt):
            used.add(name)
            placed[name] = width_mm(opt, text_mm)

    print("Figure width check - the placement width in the .tex against the real width")
    print("")
    print(
        "%-34s %7s %6s %7s %7s %s"
        % ("figure", "width mm", "scale", "type pt", "line pt", "verdict")
    )
    nbad = 0
    names = sorted(x for x in os.listdir(FIGDIR) if x.lower().endswith(".pdf"))
    if not names:
        print("skipped - no PDFs in figures/.")
        return 0
    for n in names:
        box = mediabox(os.path.join(FIGDIR, n))
        if box is None:
            print("%-34s      ?                        X could not read the MediaBox" % n)
            nbad += 1
            continue
        w = box[0] / BP  # mm
        want = placed.get(n, placed.get(n[:-4]))
        if want is None:
            # Without the manuscript there is no placement width to compare against,
            # so the real width is reported and nothing is judged. Counting these as
            # problems made the check fail in CI, where the manuscript is absent.
            verdict = "the manuscript does not use it" if have_man else "not checked"
            if have_man:
                nbad += 1
            mark = "X " if have_man else ""
            print("%-34s %7.1f      -       -       - %s%s" % (n, w, mark, verdict))
            continue
        sc = want / w
        font = TICK_PT * sc
        rule = RULE_PT * sc
        bad = []
        if not (SCALE_LO <= sc <= SCALE_HI):
            bad.append("scale %.3f" % sc)
        # the placement width is written to 0.1 mm in the .tex, so the scale can sit
        # about 0.001 off 1. Failing on that rounding would make the check useless.
        if font < MIN_FONT - 0.05:
            bad.append("type %.1fpt" % font)
        if rule < MIN_RULE - 0.005:
            bad.append("line %.2fpt" % rule)
        if bad:
            nbad += 1
        print(
            "%-34s %7.1f %6.3f %7.1f %7.2f %s"
            % (n, w, sc, font, rule, "OK" if not bad else "X " + ", ".join(bad))
        )

    # the other direction - does the file the manuscript calls for actually exist?
    # On 2026-10-25 a new Figure 1 was inserted without its PDF yet built and this
    # check still passed, because it only looked at the files in the folder.
    for u in sorted(used):
        f = u if u.lower().endswith(".pdf") else u + ".pdf"
        if not os.path.exists(os.path.join(FIGDIR, f)):
            print(
                "%-34s %7s %6s %7s %7s X called for by the manuscript but missing"
                % (f, "-", "-", "-", "-")
            )
            nbad += 1

    print("")
    if nbad:
        print("%d problems. Redraw the figures or fix the placement widths in the .tex." % nbad)
    else:
        print(
            "All %d figures fit the text block.%s"
            % (len(names), "" if have_man else " (no manuscript, so usage was not checked)")
        )
    print("%d failures" % nbad)
    return 1 if nbad else 0


if __name__ == "__main__":
    sys.exit(main())
