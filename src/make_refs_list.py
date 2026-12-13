"""Build a human-readable reference list from sn-bibliography.bib.

Why this is needed
------------------
Two copies of a reference list always drift apart. On 2026-10-23 the plain
list `refs_final_1to88.txt` and the `[n]` numbers in the manuscript had done
exactly that, and all forty citations in Methods pointed at the wrong works.
The one real list is now `manuscript/sn-bibliography.bib`. When a list to read
through is wanted, it is produced by this script rather than written by hand.

The `%%--- N. title ---%%` comments in the `.bib` are read as section markers
and the output follows that order. The numbers below are positions in this
list only; the numbers printed in the paper are assigned by LaTeX in order of
first citation.

Usage
-----
    python src/make_refs_list.py
"""

import io
import os
import re
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAN = os.path.join(ROOT, "manuscript")
BIB = os.path.join(MAN, "sn-bibliography.bib")
OUT = os.path.join(MAN, "references.md")

# turn accents written as {\'e} back into Unicode: BibTeX wants that form,
# but a list meant for reading is easier to check when it shows e.
COMBINING = {"'": "́", "`": "̀", '"': "̈", "~": "̃", "^": "̂"}


def raw(body, name):
    """Read a field value by counting brace depth; values contain {} of their own."""
    m = re.search(r"\n\s*%s\s*=\s*\{" % name, body)
    if not m:
        return ""
    i = m.end() - 1
    depth, j = 0, i
    while j < len(body):
        if body[j] == "{":
            depth += 1
        elif body[j] == "}":
            depth -= 1
            if depth == 0:
                break
        j += 1
    return re.sub(r"\s+", " ", body[i + 1 : j]).strip()


def unaccent(v):
    v = re.sub(r"\{\\v ?(\w)\}", lambda m: m.group(1) + "̌", v)
    v = re.sub(r"\{\\\. ?(\w)\}", lambda m: m.group(1) + "̇", v)
    for mark, comb in COMBINING.items():
        v = re.sub(
            r"\{\\%s ?(\w)\}" % re.escape(mark),
            lambda m, c=comb: m.group(1) + c,
            v,
        )
    return unicodedata.normalize("NFC", v)


def plain(v):
    v = unaccent(v).replace("\\&", "&").replace("\\url", "")
    return v.replace("{", "").replace("}", "").replace("--", "–").strip()


def authors(v):
    """A corporate author is wrapped in {..} as a whole, so it is not split on ' and '."""
    v = unaccent(v)
    if v.startswith("{") and v.endswith("}") and v.count("{") == 1:
        return v[1:-1]
    out = []
    for n in v.split(" and "):
        n = n.strip()
        out.append("et al." if n == "others" else plain(n))
    return ", ".join(out)


def entry(n, key, body):
    seg = []
    for value in (authors(raw(body, "author")), plain(raw(body, "title"))):
        if value:
            seg.append(value.rstrip("."))
    venue = plain(raw(body, "journal") or raw(body, "booktitle") or raw(body, "howpublished"))
    if venue:
        seg.append("*%s*" % venue.rstrip("."))
    publisher = plain(raw(body, "publisher"))
    if publisher:
        seg.append(publisher)

    year = raw(body, "year")
    vol, num = plain(raw(body, "volume")), plain(raw(body, "number"))
    pages = plain(raw(body, "pages"))
    loc = year
    if vol:
        loc += ";%s" % vol + ("(%s)" % num if num else "")
        if pages:
            loc += ":%s" % pages
    elif pages:
        loc += ":%s" % pages
    seg.append(loc)

    line = "%d. **`%s`** — %s." % (n, key, ". ".join(seg))
    doi = raw(body, "doi")
    if doi:
        line += " doi:%s" % doi
    note = plain(raw(body, "note"))
    if note:
        line += "  \n   *%s*" % note
    return line


def main():
    if not os.path.exists(BIB):
        print("no manuscript, skipping (manuscript/ is in .gitignore).")
        return 0

    bib = io.open(BIB, encoding="utf-8").read()
    parts = re.split(r"%%-{10,}%%\n%% (.+?)\s*%%\n%%-{10,}%%", bib)

    out = [
        "# References - sn-bibliography.bib",
        "",
        "Generated from `manuscript/sn-bibliography.bib`.",
        "Do not edit by hand - edit the `.bib` and re-run `python src/make_refs_list.py`.",
        "",
        "The numbers below are positions in this list only. The numbers printed in",
        "the paper are assigned by LaTeX in order of first citation. What the",
        "manuscript points at is the key inside the backticks.",
        "",
    ]
    total = 0
    for i in range(1, len(parts), 2):
        name, body = parts[i].strip(), parts[i + 1]
        ents = re.findall(r"@\w+\{([^,]+),(.*?)\n\}", body, re.S)
        if not ents:
            continue
        out += ["## %s" % name, ""]
        for key, b in ents:
            total += 1
            out.append(entry(total, key, b))
        out.append("")
    out += ["---", "", "**%d in total.**" % total]

    io.open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")
    declared = len(re.findall(r"^@", bib, re.M))
    print("%d entries -> %s" % (total, OUT))
    if total != declared:
        print(
            "  X the .bib holds %d @entries but only %d were written - some sit outside a section comment"
            % (declared, total)
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
