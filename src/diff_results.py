"""Compare result files cell by cell across a re-run (2026-10-21).

Why this is needed
------------------
verify9 and verify10 ask whether the document agrees with the result files.
Nobody asks whether a value changed since yesterday. When a re-run rebuilds
the results, what has to be known is which values moved, at which decimal, and
whether a value that moved is written into the text. Only cells that move at
the fourth decimal affect a reported number.

Usage
-----
    python src/diff_results.py _backup/precision_20261020
    python src/diff_results.py <backup dir> --save   # write a CSV to _backup
"""

import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def isnum(c):
    return pd.api.types.is_numeric_dtype(c)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(2)
    old_dir = os.path.join(ROOT, sys.argv[1])
    save = "--save" in sys.argv
    if not os.path.isdir(old_dir):
        print("no such directory: %s" % old_dir)
        raise SystemExit(2)

    rows = []
    only_new, only_old, shape_diff, unreadable = [], [], [], []
    news = {f for f in os.listdir(RES) if f.endswith(".csv")}
    olds = {f for f in os.listdir(old_dir) if f.endswith(".csv")}
    only_new = sorted(news - olds)
    only_old = sorted(olds - news)

    for f in sorted(news & olds):
        try:
            a = pd.read_csv(os.path.join(old_dir, f))
            b = pd.read_csv(os.path.join(RES, f))
        except Exception as e:
            unreadable.append((f, str(e)[:60]))
            continue
        if list(a.columns) != list(b.columns) or len(a) != len(b):
            shape_diff.append((f, a.shape, b.shape))
            continue
        key = [c for c in a.columns if not isnum(a[c])]
        for c in a.columns:
            if not isnum(a[c]):
                continue
            for i in range(len(a)):
                x, y = a[c][i], b[c][i]
                if pd.isna(x) and pd.isna(y):
                    continue
                if pd.isna(x) or pd.isna(y) or x != y:
                    xf = float(x) if not pd.isna(x) else float("nan")
                    yf = float(y) if not pd.isna(y) else float("nan")
                    rows.append(
                        {
                            "file": f,
                            "row": i,
                            "key": " / ".join(str(a[q][i]) for q in key)[:60],
                            "column": c,
                            "before": xf,
                            "after": yf,
                            "abs_diff": abs(yf - xf),
                            "changes_4dp": ("%.4f" % xf) != ("%.4f" % yf),
                        }
                    )

    d = pd.DataFrame(rows)
    print("=" * 78)
    print("result files before and after   baseline: %s" % sys.argv[1])
    print("=" * 78)
    print("%d CSVs in common / %d new / %d gone" % (len(news & olds), len(only_new), len(only_old)))
    if only_new:
        print("  new:", ", ".join(only_new))
    if only_old:
        print("  gone:", ", ".join(only_old))
    if shape_diff:
        print("  %d changed shape:" % len(shape_diff))
        for f, s1, s2 in shape_diff:
            print("    %-44s %s -> %s" % (f, s1, s2))
    if unreadable:
        print("  could not be read:", unreadable)
    if d.empty:
        print("\nno cell changed - every common file is identical bit for bit.")
        return
    n4 = int(d.changes_4dp.sum())
    print("\n%d cells changed   %d of them at the fourth decimal" % (len(d), n4))
    print("\nby file (those with fourth-decimal movement first)")
    g = (
        d.groupby("file")
        .agg(changed=("column", "size"), at4dp=("changes_4dp", "sum"), maxdiff=("abs_diff", "max"))
        .sort_values(["at4dp", "maxdiff"], ascending=False)
    )
    for f, r in g.iterrows():
        print(
            "  %-44s changed %4d  4th dp %4d  max diff %.2e"
            % (f, int(r.changed), int(r.at4dp), r.maxdiff)
        )
    if n4:
        print("\ncells that moved at the fourth decimal (largest 40)")
        for _, r in d[d.changes_4dp].sort_values("abs_diff", ascending=False).head(40).iterrows():
            print("  %-34s %-46s %-14s %.6f -> %.6f" % (r.file, r.key, r.column, r.before, r.after))
    if save:
        out = os.path.join(ROOT, "_backup", "diff_%s.csv" % sys.argv[1].replace("/", "_"))
        d.to_csv(out, index=False)
        print("\nwritten: %s" % out)


if __name__ == "__main__":
    main()
