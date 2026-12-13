"""Check from the result files that the grids of §9.1 (robustness.py) and
§9.5 (grid_calibration.py) really are the same grid.

Background (2026-09-30)
-----------------------
Both sections state "4 models x 4 representations = 16 combinations, 2
datasets = 32", but each script defined the same model name with different
hyperparameters (RandomForest min_samples_leaf, LightGBM num_leaves against
max_depth, LogisticRegression max_iter). So auroc_temporal and ece_temporal
disagreed between the two files for the same (dataset, representation, model)
cell. The definition now lives in one place, _shared.grid_models().

This script proves the fix worked from the result files rather than from the
document. It keys the two CSVs on their common columns (dataset, rep, model,
auroc_temporal, ece_temporal) and compares. Both scripts build the time-split
predictions the same way, so under one definition these values have to agree
bit for bit.

    python src/verify11.py

Exit code 0 = the grids agree, 1 = they do not.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
KEY = ["dataset", "rep", "model"]
VAL = ["auroc_temporal", "ece_temporal"]
TOL = 1e-12

fails = []


def main():
    a = RES / "robustness_models.csv"
    b = RES / "grid_calibration.csv"
    for p in (a, b):
        if not p.exists():
            sys.exit("%s does not exist. Run that script first." % p.name)
    ra = pd.read_csv(a)[KEY + VAL]
    rb = pd.read_csv(b)[KEY + VAL]

    print("grid agreement (§9.1 vs §9.5)")
    print("=" * 70)
    print("robustness_models.csv  %d rows" % len(ra))
    print("grid_calibration.csv   %d rows" % len(rb))

    # 0) are there 32 cells?
    # Why this matters - _shared.grid_models() quietly returns three models
    # when lightgbm is missing. Both files then shrink to 24 cells together and
    # the 'do they agree' check below passes, because both shrank. The reported
    # numbers come from 4 models x 4 representations x 2 datasets = 32 cells.
    for nm, r in (("robustness_models.csv", ra), ("grid_calibration.csv", rb)):
        if len(r) != 32:
            fails.append(
                "%s has %d cells rather than 32 (24 means lightgbm is not installed)" % (nm, len(r))
            )

    # 1) are the cell sets the same?
    ka = set(map(tuple, ra[KEY].values))
    kb = set(map(tuple, rb[KEY].values))
    only_a, only_b = sorted(ka - kb), sorted(kb - ka)
    print(
        "%d cells in common / %d only in robustness / %d only in grid"
        % (len(ka & kb), len(only_a), len(only_b))
    )
    for t in only_a:
        fails.append("cells only in robustness: %s" % (t,))
    for t in only_b:
        fails.append("cells only in grid: %s" % (t,))

    # 2) no duplicate cells (a duplicate makes the merge meaningless)
    for nm, r in (("robustness_models.csv", ra), ("grid_calibration.csv", rb)):
        d = r[r.duplicated(KEY, keep=False)]
        if len(d):
            fails.append("%s holds the same cell on %d rows" % (nm, len(d)))

    # 3) do the values agree?
    m = ra.merge(rb, on=KEY, suffixes=("_rb", "_gc"))
    print()
    print(
        "%-10s %-12s %-14s %12s %12s %10s"
        % ("dataset", "representation", "model", "dAUROC", "dECE", "verdict")
    )
    print("-" * 74)
    worst = {v: 0.0 for v in VAL}
    for _, r in m.sort_values(KEY).iterrows():
        d = {v: abs(r[v + "_rb"] - r[v + "_gc"]) for v in VAL}
        for v in VAL:
            worst[v] = max(worst[v], d[v])
        ok = all(d[v] <= TOL for v in VAL)
        print(
            "%-10s %-12s %-14s %12.3e %12.3e %10s"
            % (
                r["dataset"],
                r["rep"],
                r["model"],
                d["auroc_temporal"],
                d["ece_temporal"],
                "same" if ok else "*** differs ***",
            )
        )
        if not ok:
            fails.append(
                "%s / %s / %s differs between the two files "
                "(dAUROC %.3e, dECE %.3e)"
                % (r["dataset"], r["rep"], r["model"], d["auroc_temporal"], d["ece_temporal"])
            )
    print()
    print(
        "largest difference: AUROC %.3e, ECE %.3e"
        % (worst["auroc_temporal"], worst["ece_temporal"])
    )
    print()
    print("%d failures" % len(fails))
    for f in fails:
        print("  X", f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
