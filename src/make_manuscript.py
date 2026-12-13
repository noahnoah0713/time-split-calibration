"""Assemble the submission manuscript into one file by expanding \\input.

Why this is needed
------------------
A working manuscript is safer split into parts: the tables come from a
generator (`make_tables.py`), Results, Discussion and Methods each have their
own file, and editing one does not disturb another. The Springer Nature
template, though, says not to use `\\input` in the submitted file (the header
comment of sn-article.tex).

So the working copy is `manuscript/main.tex`, which keeps its \\input, and the
submission copy is `manuscript/submission.tex`, which this script expands. Do
not edit submission.tex by hand; the next assembly overwrites it.

The order comes from main.tex. This script does not know it.

Usage
-----
    python src/make_manuscript.py
    python src/make_manuscript.py --check    # assemble without writing

Output
------
    manuscript/submission.tex
"""

import io
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAN = os.path.join(ROOT, "manuscript")
SRC = os.path.join(MAN, "main.tex")
OUT = os.path.join(MAN, "submission.tex")
# The supplement is expanded too. The journal asks for the LaTeX manuscript
# as one .tex document, and supplementary.tex was \input-ing tables_supp.tex.
# Uploaded as it was, the submission system cannot find tables_supp.tex and
# stops (on 2026-10-24 it stopped with "File `tables_supp.tex' not found").
SRC2 = os.path.join(MAN, "supplementary.tex")
OUT2 = os.path.join(MAN, "additional_file_1.tex")

if not os.path.exists(SRC):
    # 2026-10-22: the manuscript is not in the public repository (it has nothing
    # to do with reproduction and is not yet published). With no manuscript there
    # is nothing to assemble, so this is a skip rather than a failure: run() in
    # rerun_all.sh aborts on a non-zero exit code and would stop a clone here.
    print("skipped - %s does not exist (the manuscript is not part of this repository)." % SRC)
    raise SystemExit(0)


def expand(path, seen, depth=0):
    if depth > 8:
        raise SystemExit("\\input nested too deeply: %s" % path)
    if not os.path.exists(path):
        raise SystemExit("\\input of a file that does not exist: %s" % path)
    real = os.path.realpath(path)
    if real in seen:
        raise SystemExit("\\input cycle: %s" % path)
    seen = seen | {real}
    out = []
    for ln in io.open(path, encoding="utf-8").read().split("\n"):
        m = re.match(r"\s*\\input\{([^}]+)\}\s*$", ln)
        if m and not ln.strip().startswith("%"):
            sub = m.group(1)
            if not sub.endswith(".tex"):
                sub += ".tex"
            out.append("%% ---- %s begins (expanded by make_manuscript.py) ----" % sub)
            out.append(expand(os.path.join(MAN, sub), seen, depth + 1))
            out.append("%% ---- %s ends ----" % sub)
            continue
        out.append(ln)
    return "\n".join(out)


def main():
    txt = expand(SRC, set())
    # An \input left in the expanded text means the assembly is incomplete.
    left = [
        ln
        for ln in txt.split("\n")
        if re.match(r"\s*\\input\{", ln) and not ln.strip().startswith("%")
    ]
    if left:
        raise SystemExit("an \\input was left unexpanded: %s" % left[:3])
    head = (
        "%% Single file for submission - assembled by src/make_manuscript.py "
        "from manuscript/main.tex.\n"
        "%% **Do not edit by hand.** Edit the part files and assemble again.\n"
    )
    txt = head + txt
    n_sec = len(re.findall(r"^\\section\{", txt, re.M))
    n_sub = len(re.findall(r"^\\subsection\{", txt, re.M))
    n_tab = len(re.findall(r"\\begin\{table\}", txt))
    n_fig = len(re.findall(r"\\begin\{figure\}", txt))
    n_todo = len(re.findall(r"\[TODO", txt)) + txt.count("[name]")
    print(
        "assembled: %d sections / %d subsections / %d tables / %d figures / %d lines"
        % (n_sec, n_sub, n_tab, n_fig, txt.count("\n") + 1)
    )
    print("%d [TODO] markers and placeholders left" % n_todo)
    for pat, lab in (
        (r"\\begin\{document\}", "begin{document}"),
        (r"\\end\{document\}", "end{document}"),
        (r"\\maketitle", "maketitle"),
        (r"\\backmatter", "backmatter"),
        (r"\\bibliography\{", "bibliography"),
    ):
        c = len(re.findall(pat, txt))
        if c != 1:
            print("  [note] %s appears %d times (it should appear once)" % (lab, c))
    if "--check" in sys.argv:
        print("(--check: nothing written)")
        return 0
    io.open(OUT, "w", encoding="utf-8").write(txt)
    print("saved: %s" % OUT)

    # The supplement is expanded into one file as well.
    if os.path.exists(SRC2):
        t2 = expand(SRC2, set())
        left2 = [
            ln
            for ln in t2.split("\n")
            if re.match(r"\s*\\input\{", ln) and not ln.strip().startswith("%")
        ]
        if left2:
            raise SystemExit("an \\input was left unexpanded in the supplement: %s" % left2[:3])
        t2 = head + t2 if not t2.startswith("%%") else t2
        io.open(OUT2, "w", encoding="utf-8").write(t2)
        print("saved: %s" % OUT2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
