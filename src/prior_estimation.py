"""§10.2 - can the prior-shift correction be applied when the held-out
prevalence is unknown?

Why this is needed
------------------
Of the five recalibration methods in §10, D (prior-shift correction) works
best on DILIrank (ECE 0.4466 -> 0.2959, 37.8% recovered). But that
computation takes the held-out set's actual positive rate, `y_test.mean()`
(recalibration.py). The prevalence of a future set is unknown at deployment,
so D cannot be deployed as it stands, and D cannot support the conclusion of
§10 that recalibration inside the training set recovers only part of the loss.

This script fills that gap. It applies four ways of estimating the target
prevalence without labels to the same data, and reports how close each
estimate is to the true prevalence and how much ECE the same intercept
correction recovers when driven by that estimate.

Estimators
----------
  P0 train      the training positive rate as it is (the default that assumes
                no shift)
  P1 mean_pred  the mean predicted probability on the held-out set (the
                simplest substitution; heavily biased once calibration has
                broken, which is itself worth reporting)
  P2 EM         the EM of Saerens, Latinne and Decaestecker (2002), which
                estimates the target prior iteratively from the predicted
                probabilities alone.
  P3 BBSE       black box shift estimation (Lipton, Wang, Smola 2018). The
                confusion matrix comes from the internal calibration set (the
                same window as §10) and the held-out distribution of
                predicted labels is inverted. Labels are used on the training
                side only.
  P4 oracle     the held-out positive rate (= D in §10). An upper bound, not
                deployable.

Every estimate is fed to the prior_shift of recalibration.py unchanged, so
the only difference between methods is the estimated prior. A (no
recalibration) and E (oracle Platt) are computed here too, so recovery is
defined exactly as in §10.

Usage
-----
    python src/prior_estimation.py

Output
------
    results/prior_estimation.csv
    results/prior_estimation_summary.txt
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared as S
import recalibration as RC  # reuses featurize, make_model, assess and prior_shift

warnings.filterwarnings("ignore")

RES = RC.RES
PROC = RC.PROC
EM_MAX_ITER = 1000
EM_TOL = 1e-10
log = S.Log()


# ---------------------------------------------------------------- estimators
def prior_em(p, prior_src, max_iter=EM_MAX_ITER, tol=EM_TOL):
    """Saerens-Latinne-Decaestecker EM. Uses no labels.

    q_i = (r*p_i) / (r*p_i + s*(1-p_i)),  r = pi_t/pi_s, s = (1-pi_t)/(1-pi_s)
    pi_t <- mean(q)
    """
    p = np.clip(np.asarray(p, dtype=float), S.EPS, 1 - S.EPS)
    pi_s = float(np.clip(prior_src, S.EPS, 1 - S.EPS))
    pi_t = pi_s
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        r = pi_t / pi_s
        s = (1 - pi_t) / (1 - pi_s)
        q = (r * p) / (r * p + s * (1 - p))
        new = float(q.mean())
        if abs(new - pi_t) < tol:
            pi_t = new
            break
        pi_t = new
    return float(np.clip(pi_t, S.EPS, 1 - S.EPS)), n_iter


def prior_bbse(p_val, y_val, p_test, thr=0.5):
    """BBSE-hard. Inverts the held-out prior from the confusion matrix of the
    internal calibration set.

    C[j, k] = P(yhat = j, y = k)  (estimated on the calibration set)
    q[j]    = P(yhat = j)         (held-out; no labels needed)
    Solve C @ pi = q, clip to [0,1] and renormalise.
    """
    yh_v = (np.asarray(p_val) >= thr).astype(int)
    yv = np.asarray(y_val).astype(int)
    n = len(yv)
    C = np.zeros((2, 2))
    for j in (0, 1):
        for k in (0, 1):
            C[j, k] = np.sum((yh_v == j) & (yv == k)) / n
    yh_t = (np.asarray(p_test) >= thr).astype(int)
    q = np.array([np.mean(yh_t == 0), np.mean(yh_t == 1)])
    det = np.linalg.det(C)
    if abs(det) < 1e-12:
        return None, det  # not invertible - reported but not used
    pi = np.linalg.solve(C, q)
    pi = np.clip(pi, 0.0, 1.0)
    tot = pi.sum()
    if tot <= 0:
        return None, det
    return float(np.clip(pi[1] / tot, S.EPS, 1 - S.EPS)), det


# ---------------------------------------------------------------- run
def run(name, path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    df = df.sort_values("approval_year").reset_index(drop=True)

    X = RC.featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values
    tr_all = yr < RC.CUTOFF
    te = ~tr_all

    # the same split inside the training set as §10 (first 75% fit, last 25% calibrate)
    tr_idx = np.where(tr_all)[0]
    n_cal = int(round(len(tr_idx) * RC.CALIB_FRAC))
    fit_idx, cal_idx = tr_idx[:-n_cal], tr_idx[-n_cal:]

    # A. no recalibration (fit on all) - the same model as A in §10
    m_all = RC.make_model().fit(X[tr_all], y[tr_all])
    p_base = m_all.predict_proba(X[te])[:, 1]
    # A'. the model without the calibration set - BBSE's confusion matrix needs this one
    m_fit = RC.make_model().fit(X[fit_idx], y[fit_idx])
    p_cal = m_fit.predict_proba(X[cal_idx])[:, 1]
    p_te_fit = m_fit.predict_proba(X[te])[:, 1]

    yte = y[te]
    pi_src = float(y[tr_all].mean())
    pi_true = float(yte.mean())

    A = RC.assess(yte, p_base, "A. none (fit on all training data)")
    E = RC.assess(yte, RC.platt(p_base, yte, p_base), "E. oracle Platt (upper bound)")
    denom = A["ECE"] - E["ECE"]

    pi_em, em_iter = prior_em(p_base, pi_src)
    pi_bb, bb_det = prior_bbse(p_cal, y[cal_idx], p_te_fit)

    ests = [
        ("P0 train (assume no shift)", pi_src, "training labels only"),
        ("P1 mean_pred (mean predicted probability)", float(p_base.mean()), "no label"),
        ("P2 EM (Saerens 2002)", pi_em, "no label"),
        ("P3 BBSE (Lipton 2018)", pi_bb, "training labels only"),
        ("P4 oracle (D in §10)", pi_true, "**held-out labels**"),
    ]

    log("=" * 96)
    log(f"{name}   train {int(tr_all.sum())} / held-out {int(te.sum())}")
    log("=" * 96)
    log(
        f"training positive rate {pi_src:.4f} / true held-out rate {pi_true:.4f} "
        f"(shift {pi_true - pi_src:+.4f})"
    )
    log(f"EM converged in {em_iter} iterations / BBSE confusion matrix determinant {bb_det:.6f}")
    log("")
    log(
        f"{'estimator':30s} {'uses':14s} {'estimate':>10s} {'error':>8s} "
        f"{'AUROC':>7s} {'ECE':>8s} {'slope':>8s} {'recovery':>8s}"
    )
    log("-" * 96)

    rows = []
    for tag, pi_hat, info in ests:
        if pi_hat is None:
            log(f"{tag:30s} {info:14s}      estimate failed (confusion matrix not invertible)")
            rows.append(
                {
                    "dataset": name,
                    "estimator": tag,
                    "info_used": info,
                    "pi_hat": np.nan,
                    "pi_true": pi_true,
                    "pi_train": pi_src,
                    "pi_err": np.nan,
                    "AUROC": np.nan,
                    "ECE": np.nan,
                    "slope": np.nan,
                    "recovery": np.nan,
                    "em_iter": em_iter,
                    "bbse_det": bb_det,
                }
            )
            continue
        p_adj = RC.prior_shift(p_base, pi_src, pi_hat)
        a = RC.assess(yte, p_adj, tag)
        rec = (A["ECE"] - a["ECE"]) / denom * 100
        log(
            f"{tag:30s} {info:14s} {pi_hat:10.4f} {pi_hat - pi_true:+8.4f} "
            f"{a['AUROC']:7.4f} {a['ECE']:8.4f} {a['slope']:8.4f} {rec:7.1f}%"
        )
        rows.append(
            {
                "dataset": name,
                "estimator": tag,
                "info_used": info,
                "pi_hat": pi_hat,
                "pi_true": pi_true,
                "pi_train": pi_src,
                "pi_err": pi_hat - pi_true,
                "AUROC": a["AUROC"],
                "ECE": a["ECE"],
                "slope": a["slope"],
                "recovery": rec,
                "em_iter": em_iter,
                "bbse_det": bb_det,
            }
        )

    log("-" * 96)
    log(
        f"{'(ref) A. no recalibration':30s} {'-':14s} {'-':>10s} {'-':>8s} "
        f"{A['AUROC']:7.4f} {A['ECE']:8.4f} {A['slope']:8.4f} {0.0:7.1f}%"
    )
    log(
        f"{'(ref) E. oracle Platt':30s} {'all held-out labels':14s} {'-':>10s} {'-':>8s} "
        f"{E['AUROC']:7.4f} {E['ECE']:8.4f} {E['slope']:8.4f} {100.0:7.1f}%"
    )
    log("")
    for tag, meta in (
        ("A. none (fit on all training data)", A),
        ("E. oracle Platt (upper bound)", E),
    ):
        rows.append(
            {
                "dataset": name,
                "estimator": "(reference) " + tag,
                "info_used": "—" if tag.startswith("A") else "all held-out labels",
                "pi_hat": np.nan,
                "pi_true": pi_true,
                "pi_train": pi_src,
                "pi_err": np.nan,
                "AUROC": meta["AUROC"],
                "ECE": meta["ECE"],
                "slope": meta["slope"],
                "recovery": 0.0 if tag.startswith("A") else 100.0,
                "em_iter": em_iter,
                "bbse_det": bb_det,
            }
        )
    return rows


def main():
    log("Prior estimation - when the held-out prevalence is unknown (§10.2)")
    log("")
    rows = []
    for name, fn in S.DATASETS:
        rows += run(name, PROC / fn)
        log("")

    out = pd.DataFrame(rows)
    out.to_csv(RES / "prior_estimation.csv", index=False, encoding="utf-8")

    log("=" * 96)
    log("verdict")
    log("=" * 96)
    log("[how to read] If a label-free estimator (P1, P2) gets close to the oracle's")
    log("              recovery (P4), the prior-shift correction really is deployable.")
    log("              If not, D in §10 is an upper bound and only B and C count as")
    log("              deployable recalibration. P0 assumes no shift, so it corrects")
    log("              nothing and its recovery sits near zero.")
    log("")
    for d in out.dataset.unique():
        g = out[(out.dataset == d) & (out.estimator.str.startswith("P"))]
        o = g[g.estimator.str.startswith("P4")]
        best = g[~g.estimator.str.startswith("P4")].dropna(subset=["recovery"])
        if not len(o) or not len(best):
            continue
        b = best.loc[best.recovery.idxmax()]
        log(
            f"  {d}: oracle recovery {float(o.recovery.iloc[0]):.1f}% / "
            f"best label-free {b.estimator} {float(b.recovery):.1f}% "
            f"(prevalence error {float(b.pi_err):+.4f})"
        )
    log("")
    log(f"saved: {RES / 'prior_estimation.csv'}")
    log(f"      {RES / 'prior_estimation_summary.txt'}")
    log.save(RES / "prior_estimation_summary.txt")


if __name__ == "__main__":
    main()
