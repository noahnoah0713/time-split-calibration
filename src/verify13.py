# -*- coding: utf-8 -*-
"""Measure with pdflatex whether each table fits the journal's text block.

Why this is needed
------------------
The single column of sn-jnl is 31 pc x 194.25 mm on A4 (210x297 mm) - the
geometry of sn-jnl.cls v3.1 is paperwidth=210mm, paperheight=297mm,
text={31pc,194.25mm}, and 31 pc = 372 pt. On 2026-10-24 this was first set
to 339 pt from an **older** cls written as 155x235mm / 119mm, a version that
has neither the Numbered nor the NameDate option. The v3.1 line the
manuscript uses (sn-mathphys-num, sn-vancouver-num, the one with Numbered)
is A4 and 31 pc. When a table overflows, Overleaf prints only an Overfull
hbox warning and silently pushes the type past the margin.

So the **natural width** of every tabular is measured and checked against the
type size and orientation that LAYOUT in make_tables.py assigns. No PDF has
to be inspected by eye, and a table that grows when edited stops the run here.

How it is measured
------------------
The tabular is placed as it stands into an \\sbox on very wide paper and
\\the\\wd is written to the log. That is the width the typesetter actually
computed, so no estimate of glyph widths enters. A p{} column has a fixed
width and enters the natural width directly.

Run
---
    python src/verify13.py
"""

import io
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAN = os.path.join(ROOT, "manuscript")
SRC = os.path.join(ROOT, "src")

MM = 2.84526  # the pt value of 1 mm
# The text block is not estimated. These are the values printed by compiling
# an empty document with the real class files and \the\textwidth and
#   body  \documentclass[pdflatex,sn-mathphys-num,referee,lineno]{sn-jnl}
#   supp  the same class + \geometry{landscape,a4paper,margin=20mm}
# The supplement's block used to be approximated as "297mm-40mm" = 484 pt,
# but geometry leaves sn-jnl's top, headheight and footskip alone, so the real
# value differed and a table overflowing by 0.2 pt passed.
TEXT_W = 372.0
TEXT_H = 552.69
SUPP_W = 714.16
SUPP_H = 483.69
# A float also carries the caption's spacing (\abovecaptionskip and the rest)
# and its separation from the text (\textfloatsep), and the legend is set
# separately by manyfoot. The minipage model below counts none of that, so it
# is subtracted from the height limit in advance. At 20 pt the verdict agrees
# with LaTeX's own "Float too large" warning (checked against three tables on 2026-10-25).
# 2026-11-29: the manuscript uses the referee option, so it is double spaced.
# The model measured at single spacing and passed tab:interval, which is 44 pt taller than the block.
SAFETY = 20.0
SIZES = ["normalsize", "small", "footnotesize", "scriptsize", "tiny"]

PRE = r"""\documentclass[10pt]{article}
\usepackage[paperwidth=400cm,paperheight=400cm,margin=1cm]{geometry}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{array}
\usepackage{setspace}
\doublespacing
\newcolumntype{P}[1]{>{\raggedright\arraybackslash}p{#1}}
\providecommand{\botrule}{}
\newsavebox{\snbox}
\begin{document}
"""


def floats(path):
    """A list of (label, type size, upright, caption, tabular, legend).

    Measuring the height needs the caption and the legend as well. Measuring
    the table alone misses what happened on 2026-10-24, where the caption and
    header row of a rotated table were cut off outside the block.
    """
    if not os.path.exists(path):
        return []
    t = io.open(path, encoding="utf-8").read()
    out = []
    pat = (
        r"\\begin\{(table|sidewaystable)\}.*?"
        r"\\caption\{(.*?)\}\\label\{(tab:[^}]+)\}\s*"
        r"(?:\\(normalsize|small|footnotesize|scriptsize|tiny)\s*)?"
        r"(\\begin\{tabular\}.*?\\end\{tabular\})\s*"
        r"(?:\\footnotetext\{(.*?)\}\s*)?"
        r"\\end\{\1\}"
    )
    for m in re.finditer(pat, t, re.S):
        out.append(
            (
                m.group(3),
                m.group(4) or "normalsize",
                m.group(1) == "sidewaystable",
                m.group(2),
                m.group(5),
                m.group(6) or "",
            )
        )
    return out


def tables(path):
    """A list of (label, type size, upright, the tabular source)."""
    if not os.path.exists(path):
        return []
    t = io.open(path, encoding="utf-8").read()
    out = []
    pat = (
        r"\\begin\{(table|sidewaystable)\}.*?"
        r"\\label\{(tab:[^}]+)\}\s*"
        r"(?:\\(normalsize|small|footnotesize|scriptsize|tiny)\s*)?"
        r"(\\begin\{tabular\}.*?\\end\{tabular\})"
    )
    for m in re.finditer(pat, t, re.S):
        out.append(
            (m.group(2), m.group(3) or "normalsize", m.group(1) == "sidewaystable", m.group(4))
        )
    return out


def measure(items):
    """Return {size: width in pt} for each label."""
    doc = [PRE]
    for lab, _, _, tab in items:
        for s in SIZES:
            doc.append("\\begin{lrbox}{\\snbox}\\%s" % s)
            doc.append(tab)
            doc.append("\\end{lrbox}")
            doc.append("\\typeout{SNWIDTH %s %s \\the\\wd\\snbox}" % (lab, s))
    doc.append("\\end{document}")
    d = tempfile.mkdtemp(prefix="snwidth")
    f = os.path.join(d, "w.tex")
    io.open(f, "w", encoding="utf-8").write("\n".join(doc))
    try:
        subprocess.call(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "w.tex"],
            cwd=d,
            stdout=open(os.devnull, "w"),
            stderr=subprocess.STDOUT,
        )
    except OSError:
        print("  skipped - there is no pdflatex.")
        return None
    log = os.path.join(d, "w.log")
    if not os.path.exists(log):
        print("  skipped - pdflatex left no log.")
        return None
    w = {}
    for m in re.finditer(
        r"SNWIDTH (tab:[A-Za-z0-9:_-]+) (\w+) ([0-9.]+)pt",
        io.open(log, encoding="utf-8", errors="replace").read(),
    ):
        w.setdefault(m.group(1), {})[m.group(2)] = float(m.group(3))
    return w


def measure_height(items):
    """Return the total height in pt of (caption + table + legend) for each label.

    An upright table sits in a column of width TEXT_W, so its height must not
    exceed TEXT_H; a rotated one sits in a column of width TEXT_H, so its
    height must not exceed TEXT_W. Overflowing makes LaTeX print "Float too
    large" (upright) or silently crop it (rotated).
    """
    doc = [PRE]
    for lab, size, sideways, cap, tab, leg in items:
        w = TEXT_H if sideways else TEXT_W
        doc.append("\\begin{lrbox}{\\snbox}%")
        doc.append("\\begin{minipage}{%.2fpt}%%" % w)
        doc.append("\\textbf{Table~1}~%s\\par\\vskip 4pt" % cap)
        # the caption and legend are set double spaced; the inside of the table is not
        doc.append("{\\singlespacing\\%s" % size)
        doc.append(tab)
        doc.append("}")
        doc.append("\\par\\vskip 4pt{\\singlespacing\\footnotesize %s\\par}" % leg)
        doc.append("\\end{minipage}%")
        doc.append("\\end{lrbox}")
        doc.append("\\dimen0=\\ht\\snbox \\advance\\dimen0 by \\dp\\snbox")
        doc.append("\\typeout{SNHEIGHT %s \\the\\dimen0}" % lab)
    doc.append("\\end{document}")
    d = tempfile.mkdtemp(prefix="snheight")
    f = os.path.join(d, "h.tex")
    io.open(f, "w", encoding="utf-8").write("\n".join(doc))
    try:
        subprocess.call(
            ["pdflatex", "-interaction=nonstopmode", "h.tex"],
            cwd=d,
            stdout=open(os.devnull, "w"),
            stderr=subprocess.STDOUT,
        )
    except OSError:
        return None
    log = os.path.join(d, "h.log")
    if not os.path.exists(log):
        return None
    h = {}
    for m in re.finditer(
        r"SNHEIGHT (tab:[A-Za-z0-9:_-]+) ([0-9.]+)pt",
        io.open(log, encoding="utf-8", errors="replace").read(),
    ):
        h[m.group(1)] = float(m.group(2))
    return h


def latex_warnings():
    """Compile the real manuscript and read LaTeX's own "Float too large".

    Why - the model above only imitates caption, table and legend with a
    minipage and knows nothing of what the class does. On 2026-11-29 it
    missed the double spacing of the referee option and passed a table 44 pt
    taller than the block. The model stays for the width check and for a
    quick warning; the final verdict is asked of LaTeX itself.
    """
    cls = os.path.join(MAN, "overleaf", "_class_files_if_needed")
    out = []
    for name in ("submission.tex", "additional_file_1.tex"):
        src = os.path.join(MAN, name)
        if not os.path.exists(src):
            continue
        d = tempfile.mkdtemp(prefix="snfloat")
        env = dict(os.environ)
        env["TEXINPUTS"] = "%s:%s:%s:" % (MAN, cls, os.path.join(ROOT, "figures"))
        try:
            subprocess.call(
                ["pdflatex", "-interaction=nonstopmode", "-draftmode", src],
                cwd=d,
                env=env,
                stdout=open(os.devnull, "w"),
                stderr=subprocess.STDOUT,
            )
        except OSError:
            return None
        log = os.path.join(d, name.replace(".tex", ".log"))
        if not os.path.exists(log):
            return None
        txt = io.open(log, encoding="utf-8", errors="replace").read()
        for m in re.finditer(
            r"Float too large for page by ([0-9.]+)pt" r" on input line (\d+)", txt
        ):
            out.append((name, int(m.group(2)), float(m.group(1))))
    return out


def main():
    print("Table fit check - width and height measured with pdflatex")
    print(
        "  body  A4 portrait, block %.0f x %.0f pt (sn-jnl text={31pc,194.25mm})" % (TEXT_W, TEXT_H)
    )
    print("  supp  A4 landscape, block %.0f x %.0f pt (20 mm margins)" % (SUPP_W, SUPP_H))
    print("")
    jobs = []
    for f, lim in (("tables_main.tex", (TEXT_W, TEXT_H)), ("tables_supp.tex", (SUPP_W, SUPP_H))):
        for it in floats(os.path.join(MAN, f)):
            jobs.append((f, it, lim))
    if not jobs:
        print("skipped - no tables in manuscript/ (the manuscript is not in this repository).")
        return 0

    items = [it for _, it, _ in jobs]
    w = measure([(a, b, c, e) for a, b, c, _d, e, _g in items])
    h = measure_height(items)
    if w is None or h is None:
        print("skipped - there is no pdflatex.")
        return 0

    nbad = 0
    print(
        "%-18s %-6s %-12s %9s %9s %s"
        % ("table", "orientation", "size", "width/limit", "height/limit", "verdict")
    )
    for f, it, (W, H) in jobs:
        lab, size, sw, _c, _t, _l = it
        lw, lh = (H, W) if sw else (W, H)
        lh -= SAFETY
        gw = w.get(lab, {}).get(size)
        gh = h.get(lab)
        if gw is None or gh is None:
            print("%-18s %s" % (lab.replace("tab:", ""), "X could not be measured"))
            nbad += 1
            continue
        # LaTeX crops the width silently, so it has to be caught here.
        # The height is asked of LaTeX below - this model knows nothing of what the
        # class does and raises false alarms over a few pt. It is left as a warning only.
        over, warn = [], []
        if gw > lw + 0.5:
            over.append("width over by %.0fpt" % (gw - lw))
        if gh > lh + 0.5:
            warn.append("height %.0fpt (model estimate, warning)" % (gh - lh))
        if over:
            nbad += 1
        over = over + warn
        print(
            "%-18s %-6s %-12s %4.0f/%4.0f %4.0f/%4.0f %s"
            % (
                lab.replace("tab:", ""),
                "rotated" if sw else "upright",
                size,
                gw,
                lw,
                gh,
                lh,
                "OK" if not over else "X " + ", ".join(over),
            )
        )

    print("")
    print("LaTeX's own verdict")
    lw = latex_warnings()
    if lw is None:
        print("     skipped - no pdflatex or no class files.")
    elif lw:
        nbad += len(lw)
        for name, line, over in lw:
            print(
                "     X %s: the float at line %d is %.0fpt larger than the block"
                % (name, line, over)
            )
    else:
        print("     neither document has a float larger than the block")

    print("")
    if nbad:
        print(
            "%d tables overflow the block. Fix LAYOUT or the column formats in make_tables.py,"
            % nbad
        )
        print(
            "or split the table, or move it to an additional file (.csv), if it has too many rows."
        )
    else:
        print("All %d tables fit the block, in width and in height." % len(jobs))
    print("%d failures" % nbad)
    return 1 if nbad else 0


if __name__ == "__main__":
    sys.exit(main())
