"""Record the before and after values of the 2026-10-20 precision fix.

Why this file exists
--------------------
Once the single-precision logit problem is fixed (see §10.5) the values from
before the fix survive in no result file. The report still has to say that
the slope came out as 0.8969 in one place and 0.8962 in another, because that
is the evidence for the fix. Typing those numbers into prose makes verify9
flag them as unsupported, and it is right to. So the before and after values
are kept as data for the report to read.

The comparison is between the pre-fix CSVs in `_backup/precision_20261020/`
and the current ones in `results/`. Deleting the backup stops this script
from running, so the backup is part of the reproduction material.

Usage
-----
    python src/record_precision_fix.py

Output
------
    results/precision_fix_20261020.csv
"""

import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BK = os.path.join(ROOT, "_backup", "precision_20261020")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "precision_fix_20261020.csv")

if not os.path.isdir(BK):
    # 2026-10-22: a missing backup is a skip, not a failure. run() in
    # rerun_all.sh aborts the whole pipeline on a non-zero exit code, so
    # anyone who clones the repository without this folder would be stopped
    # dead. results/precision_fix_20261020.csv ships with the repository and
    # the report reads that copy, so skipping does not affect the documents.
    print("skipped - %s does not exist." % BK)
    print("  This script compares the results from **before** the 2026-10-20")
    print("  precision fix with the current ones. Without the pre-fix snapshot")
    print(
        "  there is nothing to compare; the existing copy of results/precision_fix_20261020.csv is used."
    )
    raise SystemExit(0)


KEYS = {
    "recalibration_results.csv": ["dataset", "method"],
    "prevalence_control.csv": ["dataset", "setting"],
    "robustness_models.csv": None,
    "recalibration_sensitivity.csv": None,
    "tiebreak_sensitivity.csv": None,
    "grid_calibration.csv": None,
}


def main():
    if not os.path.isdir(BK):
        raise SystemExit("no backup: %s - this record needs one" % BK)
    rows = []
    for fn, keys in KEYS.items():
        pa, pb = os.path.join(BK, fn), os.path.join(RES, fn)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        a, b = pd.read_csv(pa), pd.read_csv(pb)
        if len(a) != len(b) or list(a.columns) != list(b.columns):
            rows.append(
                dict(
                    file=fn,
                    row="(structure)",
                    column="-",
                    before=float("nan"),
                    after=float("nan"),
                    abs_diff=float("nan"),
                    changes_4dp=True,
                    note="row or column counts differ, so no cell comparison was made",
                )
            )
            continue
        num = [c for c in a.columns if a[c].dtype.kind in "fi"]
        for i in range(len(a)):
            lab = " / ".join(str(a[k].iloc[i]) for k in keys) if keys else "row %d" % i
            for c in num:
                x, y = float(a[c].iloc[i]), float(b[c].iloc[i])
                if x == y or (x != x and y != y):
                    continue
                rows.append(
                    dict(
                        file=fn,
                        row=lab,
                        column=c,
                        before=x,
                        after=y,
                        abs_diff=abs(x - y),
                        changes_4dp=(("%.4f" % x) != ("%.4f" % y)),
                        note="",
                    )
                )
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False)
    n4 = int(d.changes_4dp.sum()) if len(d) else 0
    print("precision fix, before against after")
    print("  %d cells changed / %d of them at the fourth decimal" % (len(d), n4))
    if n4:
        print()
        print("%-30s %-34s %-12s %14s %14s" % ("file", "row", "column", "before", "after"))
        for _, r in d[d.changes_4dp].iterrows():
            print(
                "%-30s %-34s %-12s %14.8f %14.8f"
                % (r.file, str(r.row)[:34], r.column, r.before, r.after)
            )
    print()
    print("saved: %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
