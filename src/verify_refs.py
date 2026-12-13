"""Check the manuscript's citations against the .bib - by key, not by number.

Why this is needed
------------------
On 2026-10-23 all forty citations in Methods pointed at the wrong works. The
`[n]` numbers were from an older list of 72 while the final list holds 88, and
the 16 that had been inserted in between pushed the offset anywhere from +3 to
+16. Renumbering by hand would only break again the next time the list
changes, so the citations became `\\cite{key}` and this script guards the keys.

What it looks at
----------------
1. Keys the manuscript uses that the .bib does not have - LaTeX prints [?].
   A failure.
2. Keys in the .bib that the manuscript never uses. Nothing is printed for
   them, so this is not an error, but each one is either a reference that was
   half added or one whose place has not been written yet. They have to be
   judged one by one before submission, so they are printed prominently. The
   exit code is not affected: a red light throughout the writing teaches you
   to ignore failures, which is the reasoning behind verify12's figure
   citations as well.
3. Bare numeric citations such as `[12]` still in the body. Any that remain
   are old numbers pointing at the wrong work. A failure.
4. .bib entries with neither doi nor note - the web address or DOI the journal
   asks for is missing. Printed as a warning only.

Usage
-----
    python src/verify_refs.py
"""

import io
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAN = os.path.join(ROOT, "manuscript")
BIB = os.path.join(MAN, "sn-bibliography.bib")

# The body files. submission.tex is the assembled copy and is not counted,
# or every citation would be counted twice. main.tex is read for the abstract and title.
DOCS = [
    "main.tex",
    "introduction.tex",
    "results_body_v2.tex",
    "discussion_body_v1.tex",
    "methods_body.tex",
    "declarations.tex",
    "figures.tex",
    "tables_main.tex",
    "tables_supp.tex",
    # Additional file 1 - a separate document, but it uses the same .bib.
    "supplementary.tex",
]

# Brackets in the body that are not citations. Add to this when needed.
NOT_A_CITATION = re.compile(
    r"\[(?:"
    r"TODO|REPOSITORY[^\]]*|Aim[^\]]*|Sentence \d[^\]]*|Internet|"
    r"\d+(?:\.\d+)?(?:--|-)\d+(?:\.\d+)?%?"  # intervals such as [0.1-0.3)
    r")\]"
)


def strip_comments(t):
    """Strip LaTeX comments, so an old number noted in a comment is not caught."""
    out = []
    for line in t.split("\n"):
        i = 0
        while True:
            i = line.find("%", i)
            if i < 0:
                break
            if i == 0 or line[i - 1] != "\\":
                line = line[:i]
                break
            i += 1
        out.append(line)
    return "\n".join(out)


def main():
    if not os.path.exists(BIB):
        # The manuscript is kept out of the public repository by .gitignore ("the
        # manuscript has nothing to do with reproduction - added after publication").
        # failure would leave CI permanently red. Skip, and say why.
        print("no manuscript, skipping (manuscript/ is in .gitignore).")
        return 0

    bib = io.open(BIB, encoding="utf-8").read()
    keys = re.findall(r"^@\w+\{([^,]+),", bib, re.M)
    dup = sorted({k for k in keys if keys.count(k) > 1})
    have = set(keys)

    used = {}
    numeric = []
    for d in DOCS:
        p = os.path.join(MAN, d)
        if not os.path.exists(p):
            continue
        t = strip_comments(io.open(p, encoding="utf-8").read())
        for m in re.finditer(r"\\cite[a-zA-Z]*\{([^}]*)\}", t):
            for k in m.group(1).split(","):
                k = k.strip()
                if k:
                    used.setdefault(k, []).append(d)
        # Bare numeric citations - [12] or [12, 13] or [12--14].
        # Only those preceded by a space or a ~. Brackets that are an optional
        # argument to a command, as in `\author*[1]` or
        # `\includegraphics[width=...]`, are not citations (the affiliation marker
        # [1] in main.tex was caught that way three times).
        for m in re.finditer(r"\[\s*\d+(?:\s*(?:,|--|-)\s*\d+)*\s*\]", t):
            i = m.start()
            if i and t[i - 1] not in " \t\n~":
                continue
            if not NOT_A_CITATION.fullmatch(m.group(0).replace(" ", "")):
                numeric.append((d, m.group(0)))

    print("citation check (.bib <-> manuscript)")
    print("")
    print("  %d .bib entries / %d keys used by the manuscript" % (len(keys), len(used)))

    fails = 0

    if dup:
        fails += len(dup)
        print("")
        print("  X a key appears twice in the .bib - BibTeX discards the later one")
        for k in dup:
            print("       %s" % k)

    missing = sorted(k for k in used if k not in have)
    if missing:
        fails += len(missing)
        print("")
        print("  X key used by the manuscript but absent from the .bib - LaTeX prints [?]")
        for k in missing:
            print("       %-32s (%s)" % (k, ", ".join(sorted(set(used[k])))))

    if numeric:
        fails += len(numeric)
        print("")
        print("  X bare numeric citations remain - old list numbers pointing at the wrong works")
        for d, s in numeric[:40]:
            print("       %-24s %s" % (d, s))
        if len(numeric) > 40:
            print("       ... and %d more" % (len(numeric) - 40))

    unused = sorted(k for k in have if k not in used)
    if unused:
        print("")
        print(
            "  ! %d keys in the .bib that the manuscript never uses - nothing is printed for them"
            % len(unused)
        )
        for k in unused:
            print("       %s" % k)

    thin = []
    for m in re.finditer(r"@\w+\{([^,]+),(.*?)\n\}", bib, re.S):
        if (
            "doi" not in m.group(2)
            and "note" not in m.group(2)
            and "howpublished" not in m.group(2)
        ):
            thin.append(m.group(1))
    if thin:
        print("")
        print(
            "  ! %d entries with no DOI or address (normal for older journals, proceedings and books)"
            % len(thin)
        )
        for k in thin:
            print("       %s" % k)

    print("")
    print("%d failures" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
