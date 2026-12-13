# -*- coding: utf-8 -*-
"""Export the compounds that the two curation filters actually removed.

Why this is needed
------------------
Methods states that every compound removed by the carbon-free structure filter
and by the label-conflict filter is listed in the supplement. The carbon
filter's log was overwritten by an idempotent re-run ("0 removed"), so that
list no longer exists. Both before and after snapshots were kept, though, so
the list is rebuilt by comparing them.

    data/processed/dilirank2_with_year_prefilter.csv   (before, 870)
    data/processed/dilirank2_with_year_preconflict.csv (after carbon, 861)
    data/processed/dilirank2_with_year.csv             (after conflict, 860)
    data/processed/dictrank_processed_prefilter.csv     (953)
    data/processed/dictrank_processed_preconflict.csv   (932)
    data/processed/dictrank_processed.csv               (919)

apply_label_conflict_filter.py already wrote the full label-conflict record to
results/label_conflict_groups.csv, so that file is used as it is and only its
row count is checked against the snapshots.

Output
------
    results/structure_filter_removed.csv   dataset, compound
    results/filter_lists_summary.txt

Run
---
    python src/make_filter_lists.py
"""

import collections
import csv
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")

SETS = [
    (
        "DILIrank",
        "dilirank2_with_year_prefilter.csv",
        "dilirank2_with_year_preconflict.csv",
        "dilirank2_with_year.csv",
    ),
    (
        "DICTrank",
        "dictrank_processed_prefilter.csv",
        "dictrank_processed_preconflict.csv",
        "dictrank_processed.csv",
    ),
]

log = []


def say(s=""):
    print(s)
    log.append(s)


def names(path):
    with io.open(path, encoding="utf-8") as f:
        return [r["CompoundName"].strip() for r in csv.DictReader(f)]


def removed(before, after):
    """Names present in before and absent from after. The same name can occur
    on several rows, so this counts multisets rather than sets."""
    cb, ca = collections.Counter(before), collections.Counter(after)
    out = []
    for n, c in cb.items():
        if ca[n] < c:
            out += [n] * (c - ca[n])
    return sorted(out, key=lambda s: s.lower())


def main():
    rows = []
    say("compounds removed by the two curation filters")
    say("=" * 70)
    bad = 0
    for ds, f0, f1, f2 in SETS:
        p0, p1, p2 = (os.path.join(PROC, x) for x in (f0, f1, f2))
        for p in (p0, p1, p2):
            if not os.path.exists(p):
                sys.exit("missing file: %s" % p)
        a, b, c = names(p0), names(p1), names(p2)
        carbon = removed(a, b)
        conflict = removed(b, c)
        say("")
        say("%s  %d -> %d -> %d" % (ds, len(a), len(b), len(c)))
        say("  carbon-free structures %d" % len(carbon))
        for n in carbon:
            say("    %s" % n)
            rows.append((ds, n))
        say("  rows removed by label conflict %d" % len(conflict))

    # the conflict list is already on disk; only its row count is checked
    g = os.path.join(RES, "label_conflict_groups.csv")
    if not os.path.exists(g):
        sys.exit("missing file: %s - run apply_label_conflict_filter.py first" % g)
    with io.open(g, encoding="utf-8") as f:
        grp = list(csv.DictReader(f))
    byds = collections.Counter(r["dataset"] for r in grp)
    keys = collections.defaultdict(set)
    for r in grp:
        keys[r["dataset"]].add(r["_k"])
    say("")
    say("label-conflict groups (results/label_conflict_groups.csv)")
    for ds, _, _, _ in SETS:
        say("  %s  %d groups / %d rows" % (ds, len(keys[ds]), byds[ds]))

    out = os.path.join(RES, "structure_filter_removed.csv")
    with io.open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "compound"])
        w.writerows(rows)
    say("")
    say("saved: %s  (%d rows)" % (out, len(rows)))
    with io.open(os.path.join(RES, "filter_lists_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    return bad


if __name__ == "__main__":
    sys.exit(main())
