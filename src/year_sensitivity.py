"""
Sensitivity to errors in the assigned approval years.

Background
----------
The cut-off of the time split (2010) depends on the approval year, which was
attached by matching ingredient names against the Products and Submissions
records of Drugs@FDA. Classic drugs in use since before 1938 either have no
FDA new-drug approval record at all or have only a much later approval of a
reformulation. check_years.py audited this and found two kinds of problem.

  (A) An earlier Drugs@FDA record does exist but a later year was attached
      -> the 7 compounds in results/year_corrections.csv. The alternative
         year is documented, so it is substituted and the analysis re-run.

  (B) The late approval is correct in Drugs@FDA but the molecule itself is
      far older. Phenobarbital sodium, for instance, was in clinical use
      from 1912 while its earliest NDA record in Drugs@FDA is 2022. There is
      no documented alternative year, so rather than inventing one the
      compound is removed. Removal is the conservative test.

What is checked
---------------
  The time split is re-run under three scenarios and the paper's two
  headline numbers are checked:
      - the time-split ECE and its ratio against the random baseline
      - the calibration (reliability) share of the Brier decomposition

  The random baseline is the one from the main analysis in
  brier_decomposition.py: the mean of N_REPEATS random splits at the same
  held-out size as the time split. S1 changes only the years, so its set of
  compounds equals S0's and the random baseline is shared rather than
  recomputed (the same value would come out, and recomputing it would only
  add noise).

Usage
-----
    python src/year_sensitivity.py

Output
------
    results/year_sensitivity.csv
    results/year_sensitivity_summary.txt

Depends on
----------
    results/year_corrections.csv   (written by check_years.py)
    src/brier_decomposition.py     (the decomposition functions are imported)
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
from sklearn.metrics import brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

# the decomposition is imported from the main analysis script, not reimplemented
from brier_decomposition import (  # noqa: E402
    CUTOFF,
    N_REPEATS,
    SEED,
    bin_table,
    featurize,
    make_model,
    murphy_decomposition,
    shares,
)

PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

N_BINS = 10

DATASETS = [
    ("DILIrank", PROC / "dilirank2_with_year.csv"),
    ("DICTrank", PROC / "dictrank_processed.csv"),
]

# type (B): compounds removed because no documented alternative year exists
DROP_UNCERTAIN = {
    "DILIrank": [
        (
            "Phenobarbital sodium",
            "in clinical use from 1912; the earliest NDA record in Drugs@FDA is 2022",
        ),
    ],
    "DICTrank": [],
}

log_lines = []


def log(m=""):
    print(m, flush=True)
    log_lines.append(str(m))


def ece(y, p, n_bins=N_BINS):
    """Expected calibration error (10 equal-width bins). As in prevalence_control.py."""
    edges = np.linspace(0, 1, n_bins + 1)
    e, n = 0.0, len(y)
    for i in range(n_bins):
        hi = (p <= 1) if i == n_bins - 1 else (p < edges[i + 1])
        m = (p >= edges[i]) & hi
        if m.sum():
            e += m.sum() / n * abs(y[m].mean() - p[m].mean())
    return e


def load(path):
    df = pd.read_csv(path).dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    return df.reset_index(drop=True)


def temporal_fit(df):
    """Fit on the time split and return (y, p) for the held-out set."""
    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    tr = df["approval_year"].values < CUTOFF
    m = make_model().fit(X[tr], y[tr])
    return y[~tr], m.predict_proba(X[~tr])[:, 1], int(tr.sum()), int((~tr).sum())


def random_baseline(df, n_test):
    """Mean reliability, resolution and ECE over N_REPEATS random splits."""
    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    rng = np.random.default_rng(SEED)
    rel, res, ec = [], [], []
    for _ in range(N_REPEATS):
        idx = rng.permutation(len(y))
        te, tr = idx[:n_test], idx[n_test:]
        m = make_model().fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        d = murphy_decomposition(bin_table(y[te], p))
        rel.append(d["reliability"])
        res.append(d["resolution"])
        ec.append(ece(y[te], p))
    return (float(np.mean(rel)), float(np.mean(res)), float(np.mean(ec)), float(np.std(ec, ddof=1)))


def apply_corrections(df, corr, name):
    """Apply the suggested_year of year_corrections.csv. Stop if a compound is not found."""
    sub = corr[corr.dataset == name]
    df = df.copy()
    applied = []
    for r in sub.itertuples():
        m = df["CompoundName"].astype(str) == str(r.compound)
        if not m.any():
            raise SystemExit(
                f"[stop] {name}: '{r.compound}' was not found in CompoundName.\n"
                f"        year_corrections.csv and the processed CSV have drifted apart. "
                f"Run check_years.py again."
            )
        old = int(df.loc[m, "approval_year"].iloc[0])
        df.loc[m, "approval_year"] = int(r.suggested_year)
        applied.append((r.compound, old, int(r.suggested_year), int(m.sum())))
    return df, applied


def evaluate(df, base_rel, base_res, base_ece):
    y_t, p_t, n_tr, n_te = temporal_fit(df)
    d = murphy_decomposition(bin_table(y_t, p_t))
    pct_rel, pct_res, d_res, d_rel = shares(base_rel, base_res, d["reliability"], d["resolution"])
    e = ece(y_t, p_t)
    return {
        "n": len(df),
        "n_train": n_tr,
        "n_test": n_te,
        "pos_rate_test": float(y_t.mean()),
        "AUROC": float(roc_auc_score(y_t, p_t)),
        "Brier": float(brier_score_loss(y_t, p_t)),
        "ECE": float(e),
        "ECE_random_mean": base_ece,
        "ece_ratio": float(e / base_ece) if base_ece else np.nan,
        "reliability": d["reliability"],
        "resolution": d["resolution"],
        "uncertainty": d["uncertainty"],
        "reliability_random_mean": base_rel,
        "resolution_random_mean": base_res,
        "pct_from_reliability": pct_rel,
        "pct_from_resolution": pct_res,
    }


def main():
    cpath = RES / "year_corrections.csv"
    if not cpath.exists():
        raise SystemExit(f"[stop] {cpath} does not exist. Run " f"python src/check_years.py first.")
    corr = pd.read_csv(cpath)

    log("=" * 74)
    log("Sensitivity to the assigned approval years")
    log("=" * 74)
    log(f"cut-off {CUTOFF} | random baseline averaged over {N_REPEATS} | seed {SEED}")
    log(f"{len(corr)} correction candidates (results/year_corrections.csv)")
    log()

    rows = []
    for name, path in DATASETS:
        if not path.exists():
            log(f"[skipped] {name}: {path} missing")
            continue

        df0 = load(path)
        log("-" * 74)
        log(f"{name}  n={len(df0)}")
        log("-" * 74)

        # --- S1: years corrected (the set of compounds is unchanged)
        df1, applied = apply_corrections(df0, corr, name)
        if applied:
            log("  corrections applied:")
            for cmp_, old, new, k in applied:
                moved = "held-out -> train" if old >= CUTOFF > new else "split unchanged"
                log(f"    {cmp_:32s} {old} -> {new}   ({moved})")
        else:
            log("  no correction applies to this dataset")

        # --- S2: S1 plus the removal of the undocumented entries
        drops = DROP_UNCERTAIN.get(name, [])
        df2 = df1.copy()
        for cmp_, why in drops:
            m = df2["CompoundName"].astype(str) == cmp_
            if not m.any():
                log(f"    [note] '{cmp_}' is marked for removal but is not in the data (ignored)")
                continue
            log(f"    removed: {cmp_}  ({why})")
            df2 = df2[~m].reset_index(drop=True)

        # --- the random baseline is reused where the set of compounds is unchanged
        n_test0 = int((df0["approval_year"].values >= CUTOFF).sum())
        log(f"  computing the random baseline ({N_REPEATS} draws, held-out size {n_test0}) ...")
        base_full = random_baseline(df0, n_test0)

        scenarios = [("S0 reference", df0, base_full), ("S1 years corrected", df1, base_full)]
        if len(df2) != len(df0):
            n_test2 = int((df2["approval_year"].values >= CUTOFF).sum())
            log(f"  recomputing the random baseline (set of {len(df2)}, held-out {n_test2}) ...")
            scenarios.append(("S2 years corrected and removed", df2, random_baseline(df2, n_test2)))
        else:
            scenarios.append(("S2 years corrected and removed", df2, base_full))

        log()
        for label, d, base in scenarios:
            r = evaluate(d, base[0], base[1], base[2])
            r.update(dataset=name, scenario=label)
            rows.append(r)
            log(
                f"  {label:16s} n={r['n']:4d} held-out {r['n_test']:3d} "
                f"positive {r['pos_rate_test']:.1%}"
            )
            log(
                f"  {'':16s} AUROC {r['AUROC']:.4f} | "
                f"ECE {r['ECE']:.4f} (random {r['ECE_random_mean']:.4f}, "
                f"ratio {r['ece_ratio']:.2f})"
            )
            log(
                f"  {'':16s} calibration share {r['pct_from_reliability']:.1f}% "
                f"(discrimination {r['pct_from_resolution']:.1f}%)"
            )
            log()

    if not rows:
        raise SystemExit("[stop] no scenario was evaluated.")

    out = pd.DataFrame(rows)[
        [
            "dataset",
            "scenario",
            "n",
            "n_train",
            "n_test",
            "pos_rate_test",
            "AUROC",
            "Brier",
            "ECE",
            "ECE_random_mean",
            "ece_ratio",
            "reliability",
            "resolution",
            "uncertainty",
            "reliability_random_mean",
            "resolution_random_mean",
            "pct_from_reliability",
            "pct_from_resolution",
        ]
    ]
    out.to_csv(RES / "year_sensitivity.csv", index=False)

    log("=" * 74)
    log("verdict")
    log("=" * 74)
    for name in out.dataset.unique():
        g = out[out.dataset == name].set_index("scenario")
        b = g.loc["S0 reference"]
        log(f"\n  {name}")
        for sc in g.index:
            r = g.loc[sc]
            log(
                f"    {sc:16s} ECE ratio {r['ece_ratio']:5.2f} "
                f"({r['ece_ratio']-b['ece_ratio']:+.2f} against the reference)   "
                f"calibration share {r['pct_from_reliability']:5.1f}% "
                f"({r['pct_from_reliability']-b['pct_from_reliability']:+.1f} pp against the reference)"
            )
        worst_e = (g["ece_ratio"] - b["ece_ratio"]).abs().max()
        worst_s = (g["pct_from_reliability"] - b["pct_from_reliability"]).abs().max()
        log(
            f"    -> largest movement: ECE ratio {worst_e:.2f}, "
            f"calibration share {worst_s:.1f} pp"
        )
        if g["ece_ratio"].min() > 1.0 and g["pct_from_reliability"].min() > 50:
            log("    -> all three scenarios keep (ECE ratio > 1, calibration share > 50%)")
        else:
            log("    -> the conclusion does not hold in some scenario. State this in the text.")

    log()
    log("Note: this table covers sensitivity to the assigned years only. The figures in")
    log("      the paper are those of the S0 (reference) scenario; S1 and S2 exist to")
    log("      show that they do not hinge on year errors.")

    (RES / "year_sensitivity_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'year_sensitivity.csv'}")
    log(f"      {RES/'year_sensitivity_summary.txt'}")


if __name__ == "__main__":
    main()
