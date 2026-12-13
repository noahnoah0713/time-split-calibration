"""
Recalibration against the calibration collapse of the time split.

The problem: under the time split ECE worsens by 2 to 3.4 times and the
     calibration slope collapses to 0.24-0.29.
The question: can recalibration recover it, and does the AUROC gap remain?

The arms (the point is that none of them uses the held-out labels):
  A. no recalibration            the baseline
  B. Platt inside training       the training set is split by time and the
                                 later part becomes the calibration set
  C. isotonic inside training    the same, with isotonic regression
  D. Platt on the prior only     assume the held-out prevalence is known and
                                 correct the intercept
  E. oracle (uses the held-out)  an upper bound; impossible in practice, but
                                 the ceiling on what could be recovered

The central point: AUROC is invariant to monotone transformations, so
     recalibration does not change it. If the discrimination gap therefore
     remains while calibration recovers, the conclusion is that the damage
     done by the time split is concentrated in calibration and is partly
     correctable.

Usage:
    python src/recalibration.py

Output:
    results/recalibration_results.csv
    results/recalibration_summary.txt
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

SEED, CUTOFF = 42, 2010
CALIB_FRAC = 0.25  # the most recent 25% of the training set becomes the calibration set
N_BINS = 10
EPS = 1e-6

log_lines = []


def log(m=""):
    print(m)
    log_lines.append(str(m))


def featurize(smiles):
    fps, desc = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        fps.append(np.array(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048), dtype=np.int8))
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


def ece(y, p, n_bins=N_BINS):
    edges = np.linspace(0, 1, n_bins + 1)
    tot = 0.0
    for i in range(n_bins):
        hi = p <= 1 if i == n_bins - 1 else p < edges[i + 1]
        m = (p >= edges[i]) & hi
        if m.sum():
            tot += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
    return tot


def calib_line(y, p):
    # 2026-10-20: XGBoost's predict_proba returns float32. Without a cast the
    # logit and the logistic fit after it run in single precision, so the same
    # measure carries a different precision depending on where it came from
    # (this is why the §10 Platt coefficients differed from §10.5 by 2.1e-04;
    # see step 10 of src/diff_ladder.py). Promoting to float64 unifies them.
    p = np.asarray(p, dtype=np.float64)
    lp = np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1 - EPS))
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(lp.reshape(-1, 1), y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def assess(y, p, tag):
    pred = (p >= 0.5).astype(int)
    slope, inter = calib_line(y, p)
    return {
        "method": tag,
        "AUROC": roc_auc_score(y, p),
        "Brier": brier_score_loss(y, p),
        "ECE": ece(y, p),
        "slope": slope,
        "intercept": inter,
        "mean_pred": float(p.mean()),
        "BalAcc": balanced_accuracy_score(y, pred),
        "MCC": matthews_corrcoef(y, pred),
    }


def to_logit(p):
    # 2026-10-20: XGBoost's predict_proba returns float32. Without a cast the
    # logit and the logistic fit after it run in single precision, so the same
    # measure carries a different precision depending on where it came from
    # (this is why the §10 Platt coefficients differed from §10.5 by 2.1e-04;
    # see step 10 of src/diff_ladder.py). Promoting to float64 unifies them.
    p = np.asarray(p, dtype=np.float64)
    return np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1 - EPS))


def platt(p_cal, y_cal, p_test):
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(to_logit(p_cal).reshape(-1, 1), y_cal)
    return lr.predict_proba(to_logit(p_test).reshape(-1, 1))[:, 1]


def isotonic(p_cal, y_cal, p_test):
    ir = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    ir.fit(p_cal, y_cal)
    return np.clip(ir.predict(p_test), EPS, 1 - EPS)


def prior_shift(p_test, prior_src, prior_tgt):
    """Intercept correction when only the prior is known (a simple form of Saerens et al.)."""
    odds = (prior_tgt / (1 - prior_tgt)) / (prior_src / (1 - prior_src))
    lo = to_logit(p_test) + np.log(odds)
    return 1 / (1 + np.exp(-lo))


def run(name, path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    df = df.sort_values("approval_year").reset_index(drop=True)

    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values

    tr_all = yr < CUTOFF
    te = ~tr_all

    # split the training set by time and calibrate on the later (recent) part
    tr_idx = np.where(tr_all)[0]  # already sorted by year
    n_cal = int(len(tr_idx) * CALIB_FRAC)
    fit_idx = tr_idx[:-n_cal]
    cal_idx = tr_idx[-n_cal:]

    log("=" * 68)
    log(f"{name}")
    log("=" * 68)
    log(f"  fit        n={len(fit_idx)} (approved to {yr[fit_idx].max()})")
    log(f"  calibrate  n={len(cal_idx)} (approved {yr[cal_idx].min()}-{yr[cal_idx].max()})")
    log(f"  held out   n={te.sum()} (approved {CUTOFF} on), positive {y[te].mean():.1%}")

    yte = y[te]

    # the reference model, fitted on the whole training set
    m_full = make_model().fit(X[tr_all], y[tr_all])
    p_base = m_full.predict_proba(X[te])[:, 1]

    # the model fitted without the calibration set (used for calibrating)
    m_fit = make_model().fit(X[fit_idx], y[fit_idx])
    p_cal = m_fit.predict_proba(X[cal_idx])[:, 1]
    p_te_fit = m_fit.predict_proba(X[te])[:, 1]

    rows = [assess(yte, p_base, "A. none (fit on all training data)")]
    rows.append(assess(yte, p_te_fit, "A'. none (calibration set held out of the fit)"))

    # B. Platt (calibration set inside the training data)
    rows.append(
        assess(yte, platt(p_cal, y[cal_idx], p_te_fit), "B. Platt (inside the training set)")
    )

    # C. Isotonic
    rows.append(
        assess(yte, isotonic(p_cal, y[cal_idx], p_te_fit), "C. isotonic (inside the training set)")
    )

    # D. prior-shift correction (assumes only the held-out prevalence is known)
    rows.append(
        assess(yte, prior_shift(p_base, y[tr_all].mean(), yte.mean()), "D. prior-shift correction")
    )

    # E. oracle (uses the held-out labels - an upper bound)
    rows.append(assess(yte, platt(p_base, yte, p_base), "E. oracle Platt (upper bound)"))

    out = pd.DataFrame(rows)

    log(
        f"\n{'method':32s} {'AUROC':>7s} {'ECE':>7s} {'slope':>8s} "
        f"{'intercept':>8s} {'MCC':>7s}"
    )
    log("-" * 76)
    for _, r in out.iterrows():
        log(
            f"{r['method']:32s} {r['AUROC']:7.4f} {r['ECE']:7.4f} "
            f"{r['slope']:8.4f} {r['intercept']:8.4f} {r['MCC']:7.4f}"
        )

    base = out.iloc[0]
    log(f"\n[recovery] against the uncorrected ECE {base['ECE']:.4f}")
    for _, r in out.iloc[2:].iterrows():
        red = (base["ECE"] - r["ECE"]) / base["ECE"] * 100
        log(f"  {r['method']:32s} ECE {r['ECE']:.4f}  ({red:+.0f}%)")

    log("\n[AUROC invariance]")
    log("  Platt and the prior-shift correction are monotone, so AUROC should hold")
    log("  isotonic can move it slightly through its handling of ties")

    log("\n[threshold performance]")
    for _, r in out.iterrows():
        log(f"  {r['method']:32s} BalAcc {r['BalAcc']:.4f}  MCC {r['MCC']:.4f}")

    out.insert(0, "dataset", name)
    log()
    return out


def main():
    res = []
    for nm, p in [
        ("DILIrank (hepatotoxicity)", PROC / "dilirank2_with_year.csv"),
        ("DICTrank (cardiotoxicity)", PROC / "dictrank_processed.csv"),
    ]:
        if p.exists():
            res.append(run(nm, p))

    if not res:
        log("data file not found.")
        return

    allr = pd.concat(res, ignore_index=True)
    allr.to_csv(RES / "recalibration_results.csv", index=False)

    log("=" * 68)
    log("overall verdict")
    log("=" * 68)
    for ds in allr["dataset"].unique():
        s = allr[allr.dataset == ds]
        b = s.iloc[0]
        best = s.iloc[2:5]  # the best of B, C and D
        bi = best.loc[best.ECE.idxmin()]
        orc = s.iloc[5]
        log(f"\n{ds}")
        log(f"  no recalibration  ECE {b['ECE']:.4f}, slope {b['slope']:.3f}")
        log(
            f"  best recalibration {bi['method']} -> ECE {bi['ECE']:.4f}, "
            f"slope {bi['slope']:.3f}"
        )
        log(f"  oracle bound      ECE {orc['ECE']:.4f}")
        rec = (b["ECE"] - bi["ECE"]) / (b["ECE"] - orc["ECE"] + 1e-9) * 100
        log(f"  -> {np.clip(rec, 0, 100):.0f}% of what was recoverable")
        log(
            f"  -> AUROC goes from {b['AUROC']:.4f} to {bi['AUROC']:.4f}, "
            f"{'unchanged' if abs(bi['AUROC']-b['AUROC']) < 0.01 else 'changed'} "
            f"(recalibration does not close the discrimination gap)"
        )

    (RES / "recalibration_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'recalibration_results.csv'}")
    log(f"      {RES/'recalibration_summary.txt'}")


if __name__ == "__main__":
    main()
