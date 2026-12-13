"""
Split conformal prediction - coverage under the time split.

Purpose:
    Check that the calibration collapse seen with Platt and isotonic
    recalibration is not peculiar to those methods, but shows up just as
    clearly in a modern distribution-free framework for quantifying
    uncertainty.

Principle:
    The coverage guarantee of split conformal prediction (marginal coverage
    >= 1 - alpha) rests on the calibration set and the test set being
    exchangeable. A random split satisfies that; a time split does not,
    because the held-out compounds are from a later period. So the nominal
    coverage is expected to break under the time split.

    Coverage is reported per class (positive and negative) as well as
    marginally. Seeing which class loses more coverage shows which way the
    model is biased, over- or under-prediction, without a separate test.

Method:
    1. Time split: inside the training set (approval year < CUTOFF) the most
       recent CALIB_FRAC becomes the calibration set and the rest the fitting
       set. Coverage is measured on the held-out set (year >= CUTOFF).
    2. Random control: the same fit/calibration/test size ratios drawn at
       random, N_REPEATS times, averaged - the baseline for the case where
       exchangeability does hold.

Usage:
    python src/conformal_prediction.py

Output:
    results/conformal_prediction.csv
    results/conformal_prediction_summary.txt
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

SEED, CUTOFF = 42, 2010
CALIB_FRAC = 0.25  # same fraction as recalibration.py: the most recent 25% calibrates
ALPHAS = [0.10, 0.20]  # target coverage 90% and 80%
N_REPEATS = 20

log_lines = []


def log(m=""):
    print(m)
    log_lines.append(str(m))


def featurize(smiles):
    fps, desc = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        fps.append(np.array(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048), dtype=np.float32))
        desc.append(
            [
                Descriptors.MolWt(m),
                Descriptors.MolLogP(m),
                Descriptors.TPSA(m),
                Descriptors.NumHDonors(m),
                Descriptors.NumHAcceptors(m),
                Descriptors.NumRotatableBonds(m),
            ]
        )
    return np.hstack([np.array(fps), np.array(desc)])


def make_model():
    return XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
    )


def load(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    return df.reset_index(drop=True)


def conformal_eval(p_calib, y_calib, p_test, y_test, alpha):
    """split conformal: nonconformity = 1 - p_hat(true class)."""
    s_calib = 1 - np.where(y_calib == 1, p_calib, 1 - p_calib)
    n = len(s_calib)
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    qhat = np.quantile(s_calib, q_level, method="higher")

    # prediction set: class c is in the set <=> 1 - p_hat(c) <= qhat
    p1 = p_test
    p0 = 1 - p_test
    in_set_1 = (1 - p1) <= qhat
    in_set_0 = (1 - p0) <= qhat
    set_size = in_set_1.astype(int) + in_set_0.astype(int)

    covered = np.where(y_test == 1, in_set_1, in_set_0)
    marginal_cov = covered.mean()
    pos_mask, neg_mask = (y_test == 1), (y_test == 0)
    cov_pos = covered[pos_mask].mean() if pos_mask.sum() > 0 else np.nan
    cov_neg = covered[neg_mask].mean() if neg_mask.sum() > 0 else np.nan

    return dict(
        qhat=qhat,
        marginal_coverage=marginal_cov,
        coverage_positive=cov_pos,
        coverage_negative=cov_neg,
        mean_set_size=set_size.mean(),
        empty_set_rate=(set_size == 0).mean(),
    )


def temporal_run(df):
    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values

    train_mask = yr < CUTOFF
    test_mask = ~train_mask

    train_idx = np.where(train_mask)[0]
    train_idx_sorted = train_idx[np.argsort(yr[train_idx])]
    n_calib = int(len(train_idx_sorted) * CALIB_FRAC)
    calib_idx = train_idx_sorted[-n_calib:]  # the most recent 25% of the training set
    fit_idx = train_idx_sorted[:-n_calib]

    m = make_model().fit(X[fit_idx], y[fit_idx])
    p_calib = m.predict_proba(X[calib_idx])[:, 1]
    p_test = m.predict_proba(X[test_mask])[:, 1]

    return y[calib_idx], p_calib, y[test_mask], p_test


def random_run(df, n_fit, n_calib, n_test, seed):
    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    fit_idx = idx[:n_fit]
    calib_idx = idx[n_fit : n_fit + n_calib]
    test_idx = idx[n_fit + n_calib : n_fit + n_calib + n_test]

    m = make_model().fit(X[fit_idx], y[fit_idx])
    p_calib = m.predict_proba(X[calib_idx])[:, 1]
    p_test = m.predict_proba(X[test_idx])[:, 1]
    return y[calib_idx], p_calib, y[test_idx], p_test


def run_dataset(name, path):
    if not path.exists():
        log(f"  {name} skipped: {path} missing")
        return []

    df = load(path)
    y_calib_t, p_calib_t, y_test_t, p_test_t = temporal_run(df)
    n_fit = int(len(df) * (1 - CALIB_FRAC)) - len(
        y_test_t
    )  # approximate; the real size is used below
    n_calib = len(y_calib_t)
    n_test = len(y_test_t)
    # the real fit size: all - calib - test
    n_fit = len(df) - n_calib - n_test

    rows = []
    log(f"\n{'='*72}\n{name}  (calib n={n_calib}, test n={n_test})\n{'='*72}")

    for alpha in ALPHAS:
        r_t = conformal_eval(p_calib_t, y_calib_t, p_test_t, y_test_t, alpha)

        # the random control, averaged over N_REPEATS
        accum = []
        for i in range(N_REPEATS):
            yc, pc, yt, pt = random_run(df, n_fit, n_calib, n_test, seed=SEED + i)
            accum.append(conformal_eval(pc, yc, pt, yt, alpha))
        r_r = {k: np.nanmean([a[k] for a in accum]) for k in r_t}

        target = 1 - alpha
        log(f"\n  target coverage {target:.0%} (alpha={alpha})")
        log(f"    {'':22s}{'random (mean)':>14s}{'time split':>12s}")
        for k, label in [
            ("marginal_coverage", "marginal coverage"),
            ("coverage_positive", "positive-class coverage"),
            ("coverage_negative", "negative-class coverage"),
            ("mean_set_size", "mean prediction set size"),
            ("empty_set_rate", "share of empty sets"),
        ]:
            log(f"    {label:22s}{r_r[k]:>14.3f}{r_t[k]:>12.3f}")

        gap_pos = target - r_t["coverage_positive"]
        gap_neg = target - r_t["coverage_negative"]
        direction = (
            "positive (toxic) under-covered"
            if gap_pos > gap_neg
            else "negative (safe) under-covered"
        )
        log(f"    -> larger coverage shortfall under the time split: {direction}")

        rows.append(
            {
                "dataset": name,
                "alpha": alpha,
                "target_coverage": target,
                "marginal_coverage_random": r_r["marginal_coverage"],
                "marginal_coverage_temporal": r_t["marginal_coverage"],
                "coverage_positive_random": r_r["coverage_positive"],
                "coverage_positive_temporal": r_t["coverage_positive"],
                "coverage_negative_random": r_r["coverage_negative"],
                "coverage_negative_temporal": r_t["coverage_negative"],
                "mean_set_size_random": r_r["mean_set_size"],
                "mean_set_size_temporal": r_t["mean_set_size"],
            }
        )

    return rows


def main():
    log(
        "Split conformal prediction: does the distribution-free guarantee break under the time split?"
    )

    all_rows = []
    all_rows += run_dataset("DILIrank", PROC / "dilirank2_with_year.csv")
    all_rows += run_dataset("DICTrank", PROC / "dictrank_processed.csv")

    if all_rows:
        pd.DataFrame(all_rows).to_csv(RES / "conformal_prediction.csv", index=False)
    (RES / "conformal_prediction_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'conformal_prediction.csv'}")
    log(f"      {RES/'conformal_prediction_summary.txt'}")


if __name__ == "__main__":
    main()
