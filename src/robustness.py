"""
Robustness: consistency across models, representations and cut-off years.

Purpose: show that the loss of performance and the calibration collapse under
      the time split are not artefacts of one model (XGBoost) or one
      representation (ECFP4).

Axes:
  1) model           XGBoost, LightGBM, RandomForest, LogisticRegression
  2) representation  ECFP4+desc, ECFP4 alone, MACCS, RDKit descriptors alone
  3) cut-off year    2005, 2010, 2015

Usage:
    python src/robustness.py

Output:
    results/robustness_models.csv       by model x representation
    results/robustness_cutoff.csv       by cut-off year
    results/robustness_summary.txt
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
)

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

SEED = 42
N_RAND = 15
N_BINS = 10
EPS = 1e-6

log_lines = []


def log(m=""):
    print(m)
    log_lines.append(str(m))


# ------------------------------------------------------------- representations
# The same six descriptors as the main analysis (temporal_split.py, calibration.py).
# An earlier version carried four more (NumAromaticRings, FractionCSP3,
# HeavyAtomCount, RingCount), so AUROC disagreed with the main analysis under
DESC_FN = [
    Descriptors.MolWt,
    Descriptors.MolLogP,
    Descriptors.TPSA,
    Descriptors.NumHDonors,
    Descriptors.NumHAcceptors,
    Descriptors.NumRotatableBonds,
]


# The representations are defined only in _shared.grid_reps() (unified 2026-10-01).
# This file and grid_calibration.py used to define them separately: the values
# agreed but the dtypes did not (float32 here, int8+float64 there). The tree
# models gave the same results while LogisticRegression and LightGBM did not,
# so 12 of the 32 cells differed between §9.1 and §9.5. The dtype now follows the main analysis.
REPS = _shared.grid_reps()
rep_ecfp_desc = REPS["ECFP4+desc"]


# ------------------------------------------------------------- models
def models():
    """The models are defined only in _shared.grid_models() (unified 2026-09-30).
    This file and grid_calibration.py used to define them separately, and the
    same model name differed in RandomForest min_samples_leaf, LightGBM
    num_leaves and max_depth, and LogisticRegression max_iter. The '32
    combinations' of §9.1 and §9.5 were therefore different grids."""
    return _shared.grid_models()


# ------------------------------------------------------------- evaluation
def ece(y, p, n_bins=N_BINS):
    edges = np.linspace(0, 1, n_bins + 1)
    tot = 0.0
    for i in range(n_bins):
        hi = p <= 1 if i == n_bins - 1 else p < edges[i + 1]
        m = (p >= edges[i]) & hi
        if m.sum():
            tot += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
    return tot


def calib_slope(y, p):
    # 2026-10-20: XGBoost's predict_proba returns float32. Without a cast the
    # logit and the logistic fit run in single precision (see step 10 of
    # src/diff_ladder.py). Everything is promoted to float64.
    p = np.asarray(p, dtype=np.float64)
    lp = np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1 - EPS))
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(lp.reshape(-1, 1), y)
    return float(lr.coef_[0][0])


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    return {
        "AUROC": roc_auc_score(y, p),
        "ECE": ece(y, p),
        "slope": calib_slope(y, p),
        "Brier": brier_score_loss(y, p),
        "BalAcc": balanced_accuracy_score(y, pred),
        "MCC": matthews_corrcoef(y, pred),
    }


def rand_baseline(X, y, n_test, mk):
    rows = []
    for i in range(N_RAND):
        r = np.random.default_rng(SEED + i)
        idx = r.permutation(len(y))
        ti, ri = idx[:n_test], idx[n_test:]
        if len(np.unique(y[ti])) < 2:
            continue
        m = mk().fit(X[ri], y[ri])
        rows.append(metrics(y[ti], m.predict_proba(X[ti])[:, 1]))
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


# ------------------------------------------------------------- main
def load(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    return df.reset_index(drop=True)


def run_models(name, df, cutoff=2010):
    mols = [Chem.MolFromSmiles(s) for s in df["smiles"]]
    y = df["y"].values
    tr = df["approval_year"].values < cutoff
    te = ~tr

    log("=" * 74)
    log(f"{name} - by model x representation (cut-off {cutoff})")
    log("=" * 74)
    log(f"train {tr.sum()} / held-out {te.sum()}")
    log()
    log(
        f"{'representation':13s} {'model':13s} {'random':>8s} {'time split':>8s} "
        f"{'dAUROC':>8s} {'ECE random':>9s} {'ECE time':>8s} {'ECE ratio':>7s}"
    )
    log("-" * 82)

    rows = []
    for rname, rfn in REPS.items():
        X = rfn(mols)
        for mname, mk in models().items():
            try:
                m = mk().fit(X[tr], y[tr])
                p = m.predict_proba(X[te])[:, 1]
                t = metrics(y[te], p)
                r = rand_baseline(X, y, int(te.sum()), mk)
                ratio = t["ECE"] / r["ECE"] if r["ECE"] > 0 else np.nan
                rows.append(
                    {
                        "dataset": name,
                        "rep": rname,
                        "model": mname,
                        "auroc_random": r["AUROC"],
                        "auroc_temporal": t["AUROC"],
                        "d_auroc": r["AUROC"] - t["AUROC"],
                        "ece_random": r["ECE"],
                        "ece_temporal": t["ECE"],
                        "ece_ratio": ratio,
                        "slope_temporal": t["slope"],
                        "mcc_temporal": t["MCC"],
                    }
                )
                log(
                    f"{rname:13s} {mname:13s} {r['AUROC']:8.4f} {t['AUROC']:8.4f} "
                    f"{r['AUROC']-t['AUROC']:+8.4f} {r['ECE']:9.4f} "
                    f"{t['ECE']:8.4f} {ratio:7.2f}"
                )
            except Exception as e:
                log(f"{rname:13s} {mname:13s} failed: {str(e)[:40]}")
    log()
    return pd.DataFrame(rows)


def run_cutoffs(name, df):
    mols = [Chem.MolFromSmiles(s) for s in df["smiles"]]
    X = rep_ecfp_desc(mols)
    y = df["y"].values
    yr = df["approval_year"].values

    log("=" * 74)
    log(f"{name} - cut-off year sensitivity (ECFP4+desc, XGBoost)")
    log("=" * 74)
    log(
        f"{'cut-off':>6s} {'train n':>7s} {'held n':>7s} {'held pos':>8s} "
        f"{'random':>8s} {'time split':>8s} {'dAUROC':>8s} {'ECE ratio':>7s}"
    )
    log("-" * 70)

    rows = []
    mk = models()["XGBoost"]
    for cut in [2005, 2010, 2015]:
        tr = yr < cut
        te = ~tr
        if te.sum() < 40 or len(np.unique(y[te])) < 2 or tr.sum() < 100:
            log(f"{cut:6d} too few (train {tr.sum()}, held-out {te.sum()})")
            continue
        m = mk().fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        t = metrics(y[te], p)
        r = rand_baseline(X, y, int(te.sum()), mk)
        ratio = t["ECE"] / r["ECE"] if r["ECE"] > 0 else np.nan
        rows.append(
            {
                "dataset": name,
                "cutoff": cut,
                "n_train": int(tr.sum()),
                "n_test": int(te.sum()),
                "test_pos_rate": float(y[te].mean()),
                "auroc_random": r["AUROC"],
                "auroc_temporal": t["AUROC"],
                "d_auroc": r["AUROC"] - t["AUROC"],
                "ece_random": r["ECE"],
                "ece_temporal": t["ECE"],
                "ece_ratio": ratio,
                "slope": t["slope"],
            }
        )
        log(
            f"{cut:6d} {tr.sum():7d} {te.sum():7d} {y[te].mean():7.1%} "
            f"{r['AUROC']:8.4f} {t['AUROC']:8.4f} "
            f"{r['AUROC']-t['AUROC']:+8.4f} {ratio:7.2f}"
        )
    log()
    return pd.DataFrame(rows)


def main():
    mr, cr = [], []
    for nm, p in [
        ("DILIrank", PROC / "dilirank2_with_year.csv"),
        ("DICTrank", PROC / "dictrank_processed.csv"),
    ]:
        if not p.exists():
            continue
        df = load(p)
        mr.append(run_models(nm, df))
        cr.append(run_cutoffs(nm, df))

    if not mr:
        log("data file missing")
        return

    M = pd.concat(mr, ignore_index=True)
    C = pd.concat(cr, ignore_index=True)
    M.to_csv(RES / "robustness_models.csv", index=False)
    C.to_csv(RES / "robustness_cutoff.csv", index=False)

    log("=" * 74)
    log("consistency")
    log("=" * 74)
    for ds in M["dataset"].unique():
        s = M[M.dataset == ds]
        n_pos = (s.d_auroc > 0).sum()
        n_ece = (s.ece_ratio > 1).sum()
        log(f"\n{ds}  ({len(s)} combinations)")
        log(
            f"  combinations with dAUROC > 0: {n_pos}/{len(s)} "
            f"(median {s.d_auroc.median():+.4f}, "
            f"range {s.d_auroc.min():+.4f} to {s.d_auroc.max():+.4f})"
        )
        log(
            f"  combinations with worse ECE: {n_ece}/{len(s)} "
            f"(median {s.ece_ratio.median():.2f}x, "
            f"range {s.ece_ratio.min():.2f} to {s.ece_ratio.max():.2f})"
        )
        log(f"  median calibration slope: {s.slope_temporal.median():.3f} (1 is ideal)")
        # verdict
        if n_pos >= len(s) * 0.8 and n_ece >= len(s) * 0.8:
            log("  => consistent regardless of model or representation")
        elif n_pos >= len(s) * 0.6:
            log("  => broadly consistent, with exceptions in a few combinations")
        else:
            log("  => not consistent - the result may depend on particular combinations")

    if len(C):
        log("\ncut-off year sensitivity")
        for ds in C["dataset"].unique():
            s = C[C.dataset == ds]
            log(
                f"  {ds}: ΔAUROC "
                f"{', '.join(f'{r.cutoff} {r.d_auroc:+.3f}' for _, r in s.iterrows())}"
            )

    (RES / "robustness_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'robustness_models.csv'}")
    log(f"      {RES/'robustness_cutoff.csv'}")
    log(f"      {RES/'robustness_summary.txt'}")


if __name__ == "__main__":
    main()
