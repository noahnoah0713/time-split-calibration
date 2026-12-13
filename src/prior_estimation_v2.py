"""Estimating the prevalence without the held-out labels - nine estimators from the quantification literature.

Why this is needed (the untested conjecture of limitation 16)
--------------------------------------------------------------
§10.2 tried four estimators (P0 assume, P1 mean prediction, P2 EM, P3 BBSE)
and all of them put the prevalence too high. Limitation 16 recorded that:

    "Estimating the prevalence from broken calibration is circular, so a
     more sophisticated estimator is expected to meet the same wall - but
     that is a conjecture and was not tested."

It is the only untested conjecture written into the text. A referee will
reach for it first. And there is already a published candidate
counter-example: Alexandari, Kundaje & Shrikumar (2020) showed EM/MLLS works
well when the base classifier is calibrated first. The EM of §10.2 ran on
uncalibrated probabilities. So if 'circular' is the right diagnosis,
breaking the circle by calibrating first could revive EM.

This script tests the conjecture. If EM revives, the paper gains its first
deployable prescription. If it does not, the conjecture becomes a fact and
the 'was not tested' of limitation 16 disappears. Either way it closes.

The nine estimators
-------------------
The standard estimators of the quantification literature. TPR, FPR and the
score distributions are estimated inside the training set only - the
held-out labels are never used.

  Q1 CC    classify and count - the share above 0.5
  Q2 ACC   adjusted CC. (CC - FPR) / (TPR - FPR)
  Q3 PACC  probabilistic ACC - the same correction on the mean probability
  Q4 SLD   Saerens-Latinne-Decaestecker EM (= P2 of §10.2)
  Q5 SLD-c EM after Platt calibration - the prescription of Alexandari et al. 2020
  Q6 BBSE-hard  inverting the hard confusion matrix (= P3 of §10.2)
  Q7 BBSE-soft  inverting the soft (probabilistic) confusion matrix
  Q8 HDy   the mixing ratio of the positive and negative score distributions
           closest to the held-out distribution (minimising the Hellinger distance)
  Q9 MS    median sweep - the median of the ACC estimates over several thresholds

Each estimator also carries an interval from a held-out bootstrap
(predictions fixed, no refitting), so no verdict rests on a point estimate.

How it is judged
----------------
A good estimate means two things.
  (1) it is close to the true prevalence - the pi error
  (2) the prior-shift correction driven by it actually lowers ECE - the recovery
A good (1) with a negative (2) is not a prescription, so both are printed.

The design and the order (sorted by approval year) are those of §10.2, and
the overlapping estimators (Q1 with the P1 family, Q4 with P2, Q6 with P3)
are first checked against the existing results.

Usage
-----
    python src/prior_estimation_v2.py            # 2000 bootstrap draws
    python src/prior_estimation_v2.py --boot 200

Output
------
    results/prior_estimation_v2.csv
    results/prior_estimation_v2_summary.txt
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared as S

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
log = S.Log()

CALIB_FRAC = 0.25  # the calibration fraction of §10
EM_MAX = 1000
EM_TOL = 1e-8
N_BINS_HD = 10
TOL = 5e-3  # tolerance for reproducing §10.2 (including sorting and fitting noise)


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), S.EPS, 1 - S.EPS)
    return np.log(p / (1 - p))


def platt_fit(p_cal, y_cal):
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(logit(p_cal).reshape(-1, 1), np.asarray(y_cal))
    return lambda q: lr.predict_proba(logit(q).reshape(-1, 1))[:, 1]


def prior_shift(p, src, tgt):
    src = float(np.clip(src, S.EPS, 1 - S.EPS))
    tgt = float(np.clip(tgt, S.EPS, 1 - S.EPS))
    odds = (tgt / (1 - tgt)) / (src / (1 - src))
    return 1.0 / (1.0 + np.exp(-(logit(p) + np.log(odds))))


# ---------------------------------------------------------------- estimators
def q_cc(p_te, thr=0.5):
    return float((np.asarray(p_te) >= thr).mean())


def q_acc(p_te, tpr, fpr, thr=0.5):
    cc = q_cc(p_te, thr)
    den = tpr - fpr
    if abs(den) < 1e-6:
        return float("nan")
    return float(np.clip((cc - fpr) / den, 0.0, 1.0))


def q_pacc(p_te, e_pos, e_neg):
    """ACC on mean probabilities. e_pos/e_neg are the per-class mean probabilities measured on the training set."""
    den = e_pos - e_neg
    if abs(den) < 1e-6:
        return float("nan")
    return float(np.clip((float(np.mean(p_te)) - e_neg) / den, 0.0, 1.0))


def q_em(p_te, pi_src, max_iter=EM_MAX, tol=EM_TOL):
    """Saerens-Latinne-Decaestecker EM."""
    p = np.clip(np.asarray(p_te, dtype=float), S.EPS, 1 - S.EPS)
    pi_s = float(np.clip(pi_src, S.EPS, 1 - S.EPS))
    pi = pi_s
    for i in range(max_iter):
        w1 = (pi / pi_s) * p
        w0 = ((1 - pi) / (1 - pi_s)) * (1 - p)
        post = w1 / np.clip(w1 + w0, S.EPS, None)
        new = float(post.mean())
        if abs(new - pi) < tol:
            pi = new
            break
        pi = new
    return float(np.clip(pi, 0.0, 1.0)), i + 1


def q_bbse(p_te, p_cal, y_cal, soft=False, thr=0.5):
    """Inverting the confusion matrix. soft=True uses the probabilities as they are."""
    y_cal = np.asarray(y_cal)
    if soft:
        e_pos = float(np.mean(p_cal[y_cal == 1]))
        e_neg = float(np.mean(p_cal[y_cal == 0]))
        return q_pacc(p_te, e_pos, e_neg)
    tpr = float((np.asarray(p_cal)[y_cal == 1] >= thr).mean())
    fpr = float((np.asarray(p_cal)[y_cal == 0] >= thr).mean())
    return q_acc(p_te, tpr, fpr, thr)


def q_hdy(p_te, p_cal, y_cal, n_bins=N_BINS_HD):
    """The mixing ratio of the positive and negative score histograms closest to the held-out histogram."""
    y_cal = np.asarray(y_cal)
    edges = np.linspace(0, 1, n_bins + 1)

    def hist(v):
        h, _ = np.histogram(np.asarray(v), bins=edges)
        return h / max(h.sum(), 1)

    h_pos, h_neg = hist(p_cal[y_cal == 1]), hist(p_cal[y_cal == 0])
    h_te = hist(p_te)
    grid = np.linspace(0.0, 1.0, 101)
    best, best_pi = None, float("nan")
    for pi in grid:
        mix = pi * h_pos + (1 - pi) * h_neg
        # the Hellinger distance
        d = float(np.sqrt(np.sum((np.sqrt(mix) - np.sqrt(h_te)) ** 2)) / np.sqrt(2))
        if best is None or d < best:
            best, best_pi = d, float(pi)
    return best_pi


def q_ms(p_te, p_cal, y_cal, thrs=None):
    """Median sweep - the median of the ACC estimates over several thresholds."""
    y_cal = np.asarray(y_cal)
    if thrs is None:
        thrs = np.linspace(0.05, 0.95, 19)
    vals = []
    for t in thrs:
        tpr = float((np.asarray(p_cal)[y_cal == 1] >= t).mean())
        fpr = float((np.asarray(p_cal)[y_cal == 0] >= t).mean())
        if abs(tpr - fpr) < 0.05:  # a small denominator is discarded
            continue
        v = q_acc(p_te, tpr, fpr, t)
        if v == v:
            vals.append(v)
    return float(np.median(vals)) if vals else float("nan")


# ---------------------------------------------------------------- run
def run(name, fn, n_boot, ref):
    # the order of §10.2 (sorted by approval year)
    df = pd.read_csv(os.path.join(PROC, fn))
    df = df.dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    df = df.sort_values("approval_year").reset_index(drop=True)
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values
    tr_m = yr < S.CUTOFF
    tr, te = np.where(tr_m)[0], np.where(~tr_m)[0]
    n_cal = int(round(len(tr) * CALIB_FRAC))
    fit_i, cal_i = tr[:-n_cal], tr[-n_cal:]
    pi_tr, pi_te = float(y[tr].mean()), float(y[te].mean())

    m_all = S.make_model().fit(X[tr], y[tr])
    p_te = m_all.predict_proba(X[te])[:, 1]
    ece_A = S.ece(y[te], p_te)

    # the calibration set - inside the training set only
    m_fit = S.make_model().fit(X[fit_i], y[fit_i])
    p_cal = m_fit.predict_proba(X[cal_i])[:, 1]
    p_te_fit = m_fit.predict_proba(X[te])[:, 1]
    cal_fn = platt_fit(p_cal, y[cal_i])
    p_te_c = cal_fn(p_te_fit)

    log("=" * 122)
    log(
        "%s   train %d (fit %d / calibration set %d) / held out %d"
        % (name, len(tr), len(fit_i), len(cal_i), len(te))
    )
    log(
        "  training prevalence %.4f, true held-out value %.4f, uncorrected ECE %.4f"
        % (pi_tr, pi_te, ece_A)
    )
    if ref is not None:
        q = ref[(ref.dataset == name) & (ref.estimator.str.startswith("(reference) A"))]
        if len(q):
            d0 = abs(float(q.ECE.iloc[0]) - ece_A)
            log(
                "  difference from the row-A ECE of §10.2 %.2e -> %s"
                % (d0, "same" if d0 < TOL else "**differs - needs checking**")
            )
    log("=" * 122)

    # the auxiliary quantities measured on the training set
    tpr = float((p_cal[y[cal_i] == 1] >= 0.5).mean())
    fpr = float((p_cal[y[cal_i] == 0] >= 0.5).mean())
    e_pos = float(np.mean(p_cal[y[cal_i] == 1]))
    e_neg = float(np.mean(p_cal[y[cal_i] == 0]))
    log(
        "  training quantities: TPR %.4f / FPR %.4f / E[p|y=1] %.4f / E[p|y=0] %.4f"
        % (tpr, fpr, e_pos, e_neg)
    )
    log("")

    em_u, it_u = q_em(p_te, pi_tr)  # the whole-training model, uncalibrated (= P2 of §10.2)
    em_f, it_f = q_em(p_te_fit, pi_tr)  # the model without the calibration set, uncalibrated
    em_c, it_c = q_em(p_te_c, pi_tr)  # the model without the calibration set, Platt calibrated
    # Q4b and Q5 share a base model, which is what isolates the effect of the
    # Platt calibration. Q4 is left at the setting of P2 in §10.2 (whole training).
    EST = [
        ("Q1 CC (classify & count)", q_cc(p_te), "no label"),
        ("Q2 ACC (adjusted CC)", q_acc(p_te, tpr, fpr), "training labels only"),
        ("Q3 PACC (probabilistic ACC)", q_pacc(p_te, e_pos, e_neg), "training labels only"),
        ("Q4 SLD/EM fit on all training data (= §10.2 P2)", em_u, "no label"),
        ("Q4b SLD/EM calibration set held out (pair of Q5)", em_f, "no label"),
        ("Q5 SLD/EM + Platt (Alexandari 2020)", em_c, "training labels only"),
        (
            "Q6 ACC/BBSE-hard (inverting the conditional rates)",
            q_bbse(p_te, p_cal, y[cal_i], False),
            "training labels only",
        ),
        (
            "Q7 BBSE-soft (algebraically identical to Q3)",
            q_bbse(p_te, p_cal, y[cal_i], True),
            "training labels only",
        ),
        ("Q8 HDy (Hellinger minimisation)", q_hdy(p_te, p_cal, y[cal_i]), "training labels only"),
        ("Q9 MS (median sweep)", q_ms(p_te, p_cal, y[cal_i]), "training labels only"),
        ("Q0 true value (oracle / unattainable)", pi_te, "**held-out labels**"),
    ]

    # the oracle Platt bound - the denominator of the recovery
    oracle = prior_shift(p_te, pi_tr, pi_te)
    ece_oracle_ps = S.ece(y[te], oracle)
    cal_or = platt_fit(p_te, y[te])  # the bound that uses the held-out labels
    ece_E = S.ece(y[te], cal_or(p_te))

    log(
        "%-40s %-14s %9s %9s %9s %10s %-20s"
        % (
            "estimator",
            "uses",
            "pi estimate",
            "pi error",
            "corrected ECE",
            "recovery",
            "pi 95% interval",
        )
    )
    log("-" * 122)
    rows = []
    rb = np.random.default_rng(S.SEED + 21)
    for lab, pi_hat, info in EST:
        if pi_hat != pi_hat:
            log("%-40s %-14s %9s  cannot be estimated (denominator 0)" % (lab, info, "—"))
            rows.append(
                {"dataset": name, "estimator": lab, "info_used": info, "pi_hat": float("nan")}
            )
            continue
        p_corr = prior_shift(p_te, pi_tr, pi_hat)
        ece_c = S.ece(y[te], p_corr)
        recov = (ece_A - ece_c) / (ece_A - ece_E) * 100.0 if (ece_A - ece_E) != 0 else float("nan")
        # the interval on the pi estimate from a held-out bootstrap (predictions fixed)
        bs = []
        for _ in range(n_boot):
            i = rb.integers(0, len(te), len(te))
            try:
                if lab.startswith("Q1"):
                    v = q_cc(p_te[i])
                elif lab.startswith("Q2"):
                    v = q_acc(p_te[i], tpr, fpr)
                elif lab.startswith("Q3"):
                    v = q_pacc(p_te[i], e_pos, e_neg)
                elif lab.startswith("Q4b"):
                    v = q_em(p_te_fit[i], pi_tr)[0]
                elif lab.startswith("Q4"):
                    v = q_em(p_te[i], pi_tr)[0]
                elif lab.startswith("Q5"):
                    v = q_em(p_te_c[i], pi_tr)[0]
                elif lab.startswith("Q6"):
                    v = q_bbse(p_te[i], p_cal, y[cal_i], False)
                elif lab.startswith("Q7"):
                    v = q_bbse(p_te[i], p_cal, y[cal_i], True)
                elif lab.startswith("Q8"):
                    v = q_hdy(p_te[i], p_cal, y[cal_i])
                elif lab.startswith("Q9"):
                    v = q_ms(p_te[i], p_cal, y[cal_i])
                else:
                    v = float(y[te][i].mean())
            except Exception:
                v = float("nan")
            if v == v:
                bs.append(v)
        lo = float(np.percentile(bs, 2.5)) if bs else float("nan")
        hi = float(np.percentile(bs, 97.5)) if bs else float("nan")
        rows.append(
            {
                "dataset": name,
                "estimator": lab,
                "info_used": info,
                "pi_hat": pi_hat,
                "pi_true": pi_te,
                "pi_train": pi_tr,
                "pi_err": pi_hat - pi_te,
                "pi_lo": lo,
                "pi_hi": hi,
                "covers_true": bool(lo <= pi_te <= hi),
                "ece_base": ece_A,
                "ece_corrected": ece_c,
                "ece_oracle_platt": ece_E,
                "recovery": recov,
                "n_boot_ok": len(bs),
            }
        )
        log(
            "%-40s %-14s %9.4f %+9.4f %9.4f %9.1f%% [%.4f, %.4f]"
            % (lab, info, pi_hat, pi_hat - pi_te, ece_c, recov, lo, hi)
        )
    log("")
    _nc = [n for n, it in (("Q4", it_u), ("Q4b", it_f), ("Q5", it_c)) if it >= EM_MAX]
    log("  EM iterations: Q4 %d / Q4b %d / Q5 %d (limit %d)" % (it_u, it_f, it_c, EM_MAX))
    if _nc:
        log(
            "  **%s stopped at the iteration limit - it did not converge, so that estimate "
            "cannot be trusted.**" % ", ".join(_nc)
        )
    log(
        "  for reference: the oracle ECE of the prior-shift correction %.4f, the oracle Platt bound %.4f"
        % (ece_oracle_ps, ece_E)
    )

    # the estimators that overlap with §10.2 are compared
    if ref is not None:
        log("")
        log("  estimators overlapping with §10.2 (the sorting and calibration design match)")
        pairs = [
            ("Q4 SLD/EM fit on all training data (= §10.2 P2)", "P2 EM"),
            ("Q6 ACC/BBSE-hard (inverting the conditional rates)", "P3 BBSE"),
        ]
        for new_lab, old_pre in pairs:
            q = ref[(ref.dataset == name) & (ref.estimator.str.startswith(old_pre))]
            r2 = [r for r in rows if r["estimator"] == new_lab]
            if len(q) and r2 and r2[0]["pi_hat"] == r2[0]["pi_hat"]:
                d = r2[0]["pi_hat"] - float(q.pi_hat.iloc[0])
                _ok = abs(d) < TOL
                log(
                    "    %-28s §10.2 %.4f / here %.4f (difference %+.4f) -> %s"
                    % (
                        old_pre,
                        float(q.pi_hat.iloc[0]),
                        r2[0]["pi_hat"],
                        d,
                        "same" if _ok else "**a different implementation**",
                    )
                )
                if old_pre.startswith("P3") and not _ok:
                    log("      P3 of §10.2 solves the **joint confusion matrix** P(yhat, y), while")
                    log("      Q6 here uses the **conditional rates** (CC-FPR)/(TPR-FPR).")
                    log(
                        "      Both are called BBSE in the literature but they are not the same estimator."
                    )
                    log(
                        "      The determinant in §10.2 is %.4f, nearly singular, so that solution is unstable -"
                        % float(q.bbse_det.iloc[0])
                    )
                    log(
                        "      **that two defensible implementations differ by %.2f is itself"
                        % abs(d)
                    )
                    log("      evidence that prior estimation is unstable on this task.**")
    log("")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    log(
        "Estimating the prevalence without the held-out labels - nine estimators from the quantification literature"
    )
    log(
        'Testing the untested conjecture of limitation 16 ("a more sophisticated estimator meets the same wall").'
    )
    log(
        "The key comparison is Q4b (uncalibrated EM) against Q5 (EM after Platt) - they share a base"
    )
    log("model, so the effect of calibration is isolated. Q4 is at the setting of P2 in §10.2.")
    log("Alexandari et al. 2020 showed that calibration revives EM.")
    log("%d held-out bootstrap draws, seed %d" % (a.boot, S.SEED))
    log("")
    _p = os.path.join(RES, "prior_estimation.csv")
    ref = pd.read_csv(_p) if os.path.exists(_p) else None

    rows = []
    for name, fn in S.DATASETS:
        rows += run(name, fn, a.boot, ref)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "prior_estimation_v2.csv"), index=False, encoding="utf-8")

    log("=" * 122)
    log("verdict")
    log("=" * 122)
    log("[how to read] A small pi error is **not a prescription unless the recovery is positive.**")
    log("          Read them together, and read whether the interval covers the true value.")
    log("          Q3 PACC and Q7 BBSE-soft are algebraically the same estimator in a")
    log("          binary problem - equal values are a check, not an error.")
    log("          **A positive recovery still has to be separated into getting pi right")
    log("          and getting it too low** - §23 already showed that a prevalence set")
    log("          too low gives an ECE below the oracle's.")
    log("")
    d = out.dropna(subset=["pi_hat"])
    d = d[~d.estimator.str.startswith("Q0")]
    for ds, g in d.groupby("dataset", sort=False):
        best_pi = g.loc[g.pi_err.abs().idxmin()]
        best_rc = g.loc[g.recovery.idxmax()]
        _pos = g[g.recovery > 0]
        _cov = g[g.covers_true]
        log("  %s" % ds)
        log(
            "    smallest pi error: %s (error %+.4f, recovery %.1f%%)"
            % (best_pi.estimator, best_pi.pi_err, best_pi.recovery)
        )
        log(
            "    largest recovery: %s (%.1f%%, pi error %+.4f)"
            % (best_rc.estimator, best_rc.recovery, best_rc.pi_err)
        )
        log(
            "    estimators with a positive recovery %d/%d, intervals covering the true value %d/%d"
            % (len(_pos), len(g), len(_cov), len(g))
        )
        _up = int((g.pi_err > 0).sum())
        log("    estimators that put the prevalence **too high** %d/%d" % (_up, len(g)))
        q4 = g[g.estimator.str.startswith("Q4b")]
        q5 = g[g.estimator.str.startswith("Q5")]
        if len(q4) and len(q5):
            log(
                "    the key comparison (same base model) - Q4b uncalibrated EM error %+.4f / "
                "recovery %.1f%%  against" % (q4.pi_err.iloc[0], q4.recovery.iloc[0])
            )
            log(
                "                Q5 EM after calibration error %+.4f / recovery %.1f%%"
                % (q5.pi_err.iloc[0], q5.recovery.iloc[0])
            )
            if q5.recovery.iloc[0] > 0 and q5.recovery.iloc[0] > q4.recovery.iloc[0]:
                log("                -> **calibration revives EM. The conjecture is refuted.**")
            elif abs(q5.pi_err.iloc[0]) < abs(q4.pi_err.iloc[0]):
                log(
                    "                -> calibration improves the pi estimate but the recovery "
                    "is not positive."
                )
            else:
                log(
                    "                -> **it does not revive even with calibration. The conjecture is supported.**"
                )
        log("")
    _under = d[(d.recovery > 0) & (d.pi_err < 0)]
    _over = d[(d.recovery > 0) & (d.pi_err >= 0)]
    if len(_under):
        log(
            "  **%d of the estimators with a positive recovery put the prevalence too low.**"
            % len(_under)
        )
        for _, r in _under.iterrows():
            log(
                "      %-10s %-40s pi error %+.4f, recovery %.1f%%"
                % (r.dataset, r.estimator, r.pi_err, r.recovery)
            )
        log("  As §23 showed, too low lowers ECE (below the oracle's). So this recovery")
        log("  **may be a side effect of underestimating rather than a successful estimate.**")
        log("  %d estimators recovered while putting it too high." % len(_over))
        log("")
    _any = d[d.recovery > 0]
    if len(_any):
        log(
            "  **%d estimators have a positive recovery** - %s. The conjecture of limitation 16 "
            "has to be amended that far."
            % (
                len(_any),
                ", ".join(
                    "%s %s" % (r.dataset, str(r.estimator).split(" ")[0])
                    for _, r in _any.iterrows()
                ),
            )
        )
    else:
        log(
            "  **All nine estimators have a recovery of 0 or below. The conjecture of "
            "limitation 16 is confirmed** - a more sophisticated estimator meets the same wall."
        )
    log("")
    log("saved: %s" % os.path.join(RES, "prior_estimation_v2.csv"))
    log.save(Path(RES) / "prior_estimation_v2_summary.txt")


if __name__ == "__main__":
    main()
