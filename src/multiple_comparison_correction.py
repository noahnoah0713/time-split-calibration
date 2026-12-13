"""
Multiple comparison correction (Benjamini-Hochberg FDR).

Every statistical test in this work is placed in one of three families and
the FDR correction is applied within each family. Pooling tests of different
character would leave the pre-planned hypotheses at the mercy of how many
post-hoc comparisons were made.

  Family 1 (primary confirmatory) : the pre-planned hypothesis - the loss of
                                    performance under the time split itself.
  Family 2 (prevalence controls)  : one phenomenon (that the calibration
                                    collapse is not caused by the difference
                                    in prevalence) checked from several angles.
  Family 3 (exploratory subgroups): subgroups examined after the fact - ATC
                                    classes, structural strata, chemical-space
                                    similarity. This is where multiplicity is
                                    a real problem and the correction is
                                    indispensable.

Why this script changed
-----------------------
An earlier version had the p-values typed into the source. The values change
whenever the analysis is re-run, and forgetting to edit the table puts stale
numbers in the paper. Several p-values did move a long way after the
structure filter was applied (N>=6 went from 0.0530 to 0.0210). Every p is
now read from a result file, and the script stops if a file is missing or
older than the data.

Files read
----------
  Family 1 : results/permutation_test.csv      (src/permutation_test.py)
  Family 2 : results/prevalence_control.csv    (src/prevalence_control.py)
  Family 3 : results/atc_tests.csv             (src/atc_kegg.py)
             results/similarity_tests.csv      (src/stats_analysis.py)

Usage
-----
    python src/multiple_comparison_correction.py
    python src/multiple_comparison_correction.py --allow-stale   # warn only

Output
------
    results/multiple_comparison_correction.csv
    results/multiple_comparison_correction_summary.txt
"""

import sys
from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

ALPHA = 0.05
ALLOW_STALE = "--allow-stale" in sys.argv

SOURCES = {
    "permutation_test.csv": "src/permutation_test.py",
    "prevalence_control.csv": "src/prevalence_control.py",
    "atc_tests.csv": "src/atc_kegg.py",
    "similarity_tests.csv": "src/stats_analysis.py",
}

DATA_FILES = ["dilirank2_with_year.csv", "dictrank_processed.csv"]

log_lines = []


def log(m=""):
    print(m)
    log_lines.append(str(m))


def require(fname):
    """Read a result file. Stop if it is missing or older than the data."""
    path = RES / fname
    if not path.exists():
        raise SystemExit(
            f"[stop] {path} does not exist.\n" f"        Run python {SOURCES[fname]} first."
        )

    data_mtimes = [(PROC / d).stat().st_mtime for d in DATA_FILES if (PROC / d).exists()]
    if data_mtimes and path.stat().st_mtime < max(data_mtimes):
        msg = (
            f"[stale] {fname} was written before the processed data.\n"
            f"          Run python {SOURCES[fname]} again."
        )
        if ALLOW_STALE:
            log(f"  !! {msg.splitlines()[0]}")
        else:
            raise SystemExit(msg + "\n        (Add --allow-stale if this is intended.)")
    return pd.read_csv(path)


# ------------------------------------------------------------ family 1
def build_family1():
    pt = require("permutation_test.csv")
    need = {"dataset", "p_permutation", "n_perm_valid"}
    if not need <= set(pt.columns):
        raise SystemExit(
            f"[stop] permutation_test.csv has no {sorted(need - set(pt.columns))} "
            f"column. Run src/permutation_test.py again."
        )
    rows = []
    for r in pt.itertuples():
        rows.append(
            {
                "dataset": r.dataset,
                "test": f"time-split performance loss ({int(r.n_perm_valid)} permutations)",
                "p": float(r.p_permutation),
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------------ family 2
def build_family2():
    pv = require("prevalence_control.csv")
    pv = pv[pv["p_perm"].notna()].copy()

    if "n_ge_observed" in pv.columns and "n_rep_valid" in pv.columns:
        # recompute the bias-corrected p here, so the source version does not matter
        pv["p_use"] = (1 + pv["n_ge_observed"]) / (1 + pv["n_rep_valid"])
        note = "Phipson-Smyth (1+r)/(1+n)"
    else:
        pv["p_use"] = pv["p_perm"]
        note = (
            "plain proportion - prevalence_control.py is an older version. "
            "Re-running it uses the bias-corrected p."
        )
        log(f"  !! family 2 p estimator: {note}")

    rows = []
    for r in pv.itertuples():
        ds = "DILIrank" if str(r.dataset).startswith("DILIrank") else "DICTrank"
        rows.append(
            {
                "dataset": ds,
                "test": f"{str(r.setting).strip()} (ECE ratio {r.ece_ratio:.2f})",
                "p": float(r.p_use),
            }
        )
    return pd.DataFrame(rows), note


# ------------------------------------------------------------ family 3
def build_family3():
    atc = require("atc_tests.csv")
    sim = require("similarity_tests.csv")
    rows = []
    for d in (atc, sim):
        for r in d.itertuples():
            rows.append({"dataset": r.dataset, "test": r.test, "p": float(r.p)})
    return pd.DataFrame(rows)


def apply_fdr(df, alpha=ALPHA):
    if not len(df):
        return df.assign(q_BH=[], significant_after_FDR=[])
    rej, q, _, _ = multipletests(df["p"].values, alpha=alpha, method="fdr_bh")
    df = df.copy()
    df["q_BH"] = q
    df["significant_after_FDR"] = rej
    return df


def show(title, df):
    log("=" * 78)
    log(title)
    log("=" * 78)
    d = df.copy()
    d["p"] = d["p"].map(lambda v: f"{v:.4f}")
    d["q_BH"] = d["q_BH"].map(lambda v: f"{v:.4f}")
    log(d.to_string(index=False))
    log()


def main():
    log("Multiple comparison correction (Benjamini-Hochberg, alpha = %.2f)" % ALPHA)
    log("Every p is read from a result file. None is written into the source.")
    log()

    f1 = apply_fdr(build_family1())
    f2_raw, note2 = build_family2()
    f2 = apply_fdr(f2_raw)
    f3 = apply_fdr(build_family3())

    show(f"family 1: primary confirmatory (n={len(f1)})", f1)
    show(f"family 2: prevalence controls (n={len(f2)})  p estimator: {note2}", f2)
    show(f"family 3: exploratory subgroups (n={len(f3)})", f3)

    log("=" * 78)
    log("verdict")
    log("=" * 78)
    log(f"  family 1: {f1['significant_after_FDR'].sum()}/{len(f1)} still significant")
    log(f"  family 2: {f2['significant_after_FDR'].sum()}/{len(f2)} still significant")
    log(f"  family 3: {f3['significant_after_FDR'].sum()}/{len(f3)} still significant")
    log()

    if f1["significant_after_FDR"].all():
        log(
            "  -> the headline result (loss of performance under the time split) stays significant in both datasets after correction."
        )
    else:
        bad = f1[~f1.significant_after_FDR]["dataset"].tolist()
        log(
            f"  -> note: {bad} in family 1 is not significant after correction. State this in the text."
        )

    if f2["significant_after_FDR"].all():
        log(
            "  -> the conclusion that the calibration collapse is not caused by the difference in prevalence survives the correction."
        )
    else:
        bad = f2[~f2.significant_after_FDR]["test"].tolist()
        log(f"  -> note: {bad} in family 2 is not significant after correction.")

    n3 = int(f3["significant_after_FDR"].sum())
    if n3 == 0:
        log("  -> no exploratory subgroup analysis is significant after correction.")
        log("     No subgroup effect, the collapse among antineoplastics (L) included,")
        log("     can carry a headline claim. Treat them as hypothesis-generating only.")
    else:
        keep = f3[f3.significant_after_FDR][["dataset", "test", "q_BH"]]
        log(f"  -> {n3} subgroup effects survive the correction:")
        log(keep.to_string(index=False))
        log(
            "     Even so, these were examined after the fact; describe them as hypothesis-generating, not confirmatory."
        )

    out = pd.concat(
        [
            f1.assign(family="1_primary"),
            f2.assign(family="2_prevalence_control"),
            f3.assign(family="3_exploratory_subgroup"),
        ],
        ignore_index=True,
    )
    out.to_csv(RES / "multiple_comparison_correction.csv", index=False)
    (RES / "multiple_comparison_correction_summary.txt").write_text(
        "\n".join(log_lines), encoding="utf-8"
    )
    log(f"\nsaved: {RES/'multiple_comparison_correction.csv'}")
    log(f"      {RES/'multiple_comparison_correction_summary.txt'}")


if __name__ == "__main__":
    main()
