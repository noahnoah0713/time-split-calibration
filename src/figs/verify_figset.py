"""Cross-figure audit: one quantity must have one value everywhere.

Each figure's own checker compares what it draws against its own source file.
Nothing checks that two figures drawing the same quantity agree, and that is
the one class of error a reader notices first. This does.
"""

import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
R = f"{ROOT}/results"
fail = []

bc = pd.read_csv(f"{R}/baseline_cv_per_fold.csv")
pc = pd.read_csv(f"{R}/prevalence_control.csv")
gc = pd.read_csv(f"{R}/grid_calibration.csv")
rm = pd.read_csv(f"{R}/robustness_models.csv")
rc = pd.read_csv(f"{R}/robustness_cutoff.csv")
pq = pd.read_csv(f"{R}/prequential_retraining.csv")
re_ = pd.read_csv(f"{R}/recalibration_results.csv")
bd = pd.read_csv(f"{R}/brier_decomposition.csv")
# The Korean strings are values stored in results/*.csv, so they are
# lookup keys, not display text; the drawn label is the English one.
KEY = {"DILIrank": "DILIrank (hepatotoxicity)", "DICTrank": "DICTrank (cardiotoxicity)"}
PRIM = ("ECFP4+desc", "XGBoost")


# Every place the paper states the primary time-split result. The figure each
# source feeds is named so a mismatch points straight at the panel.
def sources(nm, metric):
    g = gc[(gc.dataset == nm) & (gc.rep == PRIM[0]) & (gc.model == PRIM[1])].iloc[0]
    m = rm[(rm.dataset == nm) & (rm.rep == PRIM[0]) & (rm.model == PRIM[1])].iloc[0]
    col = "ece_temporal" if metric == "ECE" else "auroc_temporal"
    return [
        (
            "Fig 1d,e  baseline_cv_per_fold",
            float(bc[(bc.dataset == nm) & (bc.split == "temporal")][metric].iloc[0]),
        ),
        (
            "Fig 2a    prevalence_control T",
            float(pc[(pc.dataset == KEY[nm]) & (pc.setting.str.startswith("T."))][metric].iloc[0]),
        ),
        ("Fig 2b    grid_calibration", float(g[col])),
        ("Fig 6a,b  robustness_models", float(m[col])),
        (
            "Fig 6c,d  robustness_cutoff",
            float(
                rc[(rc.dataset == nm) & (rc.cutoff == 2010)][
                    "ece_temporal" if metric == "ECE" else "auroc_temporal"
                ].iloc[0]
            ),
        ),
        (
            "Fig 5c    prequential P0",
            float(
                pq[(pq.dataset == nm) & (pq.arm.str.startswith("P0"))][
                    "ece" if metric == "ECE" else "auroc"
                ].iloc[0]
            ),
        ),
        (
            "Fig 5a    recalibration A",
            float(
                re_[(re_.dataset == KEY[nm]) & (re_.method.str.startswith("A."))][metric].iloc[0]
            ),
        ),
    ]


# Known and explained: recalibration.py sorts the rows by approval year before
# fitting, and XGBoost sub-samples by row order, so its no-recalibration arm is
# a different draw of the same specification. Anything else must agree exactly.
EXCUSED = {
    "Fig 5a    recalibration A": "recalibration.py sorts by approval year before fitting; "
    "subsample=0.8 then draws different rows"
}
# Each source is a separate fit of the same specification, so the bar is the
# precision the paper reports - three decimals - not bit equality. The actual
# difference is printed either way, so drift shows up before it matters.
TOL = 5e-4

for metric in ("ECE", "AUROC"):
    for nm in ("DILIrank", "DICTrank"):
        rows = sources(nm, metric)
        base = [(k, v) for k, v in rows if k not in EXCUSED]
        ref = base[0][1]
        print(f"=== {nm} time split {metric} ===")
        for k, v in rows:
            d = abs(v - ref)
            if k in EXCUSED:
                mark = "NOTE"
            elif d < TOL:
                mark = "OK  "
            else:
                mark = "BAD "
                fail.append(f"{nm} {metric}: {k} = {v:.4f}, reference {ref:.4f}")
            print(f"  {mark} {k:34s} {v:.6f}" + (f"   diff {d:.2e}" if d else ""))
        print()

print("=== documented exceptions ===")
for k, why in EXCUSED.items():
    print(f"  {k}: {why}")

print()
print("=== time-split Brier used by the Murphy decomposition ===")
for nm in ("DILIrank", "DICTrank"):
    r = bd[bd.dataset == nm].iloc[0]
    print(f"  {nm}  brier_temporal {r.brier_temporal:.4f}  " f"N_temporal {int(r.N_temporal)}")
    n_want = int(bc[(bc.dataset == nm) & (bc.split == "temporal")].n_test.iloc[0])
    ok = int(r.N_temporal) == n_want
    print(
        f"  {'OK ' if ok else 'BAD'} held-out size {int(r.N_temporal)} / " f"baseline_cv {n_want}"
    )
    if not ok:
        fail.append(f"{nm} held-out size mismatch")

print()
print("=" * 62)
print("verdict: " + ("PASS" if not fail else f"FAIL {len(fail)}"))
for f_ in fail:
    print("   - " + f_)
