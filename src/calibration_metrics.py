"""Binning-free calibration measures - removing the risk of resting on ECE alone.

Why this is needed (a methodological gap)
-----------------------------------------
Every headline in this paper is written in ECE (10 equal-width bins). A
referee who knows the calibration literature has two standard questions, and
the repository currently answers neither.

  (1) ECE depends on the number of bins. §9.4 shows equal-width and
      equal-mass binning at 5, 10, 15 and 20 bins, but that says 'the
      conclusion holds when the bins change', not 'it holds without bins'.

  (2) ECE is biased upward. Even a perfectly calibrated model gives an ECE
      above 0 in a finite sample, because each bin's observed rate misses
      its predicted mean by chance. With held-out sets of 156 and 267 that
      bias is not small, so how much of the 0.4384 is bias has to be shown.

What this script adds
---------------------
  ICI / E50 / E90 / Emax  No bins. A loess calibration curve f(p) is fitted
                          on the held-out set and the mean, median, 90th
                          percentile and maximum of |p - f(p)| are taken
                          (Austin & Steyerberg 2019).
  Spiegelhalter z         A formal test of calibration.
                          z = sum(y-p)(1-2p) / sqrt(sum(1-2p)^2 p(1-p)).
                          Neither bins nor a curve.
  debiased ECE            Predictions are held fixed and y* ~ Bernoulli(p) is
                          drawn repeatedly. Such a sample is perfectly
                          calibrated by construction, so the ECE distribution
                          it gives is the ECE of perfect calibration.
                          Subtracting its mean debiases the observed ECE, and
                          whether the observed value passes the 97.5th
                          percentile of that distribution is reported too.
  gross calibration error mean(p) - mean(y). A first-order measure of the
                          intercept shift alone.

The same four measures are computed on the controls of §8 (R1, R2, R3) and
the ratios recomputed. This table decides whether the central claim - that
the time split is still worse after control - is an artefact of ECE.

The existing results are left alone
-----------------------------------
The seeds and the control design of prevalence_control.py are reproduced
independently, the ECE point estimate is first checked against the existing
result (TOL) and only then are the new measures added.

Usage
-----
    python src/calibration_metrics.py                 # 200 control repeats (as in §8)
    python src/calibration_metrics.py --reps 20       # a quick check
    python src/calibration_metrics.py --nsim 2000     # null draws for the bias

Output
------
    results/calibration_metrics.csv
    results/calibration_metrics_ratio.csv
    results/calibration_metrics_summary.txt
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared as S

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
log = S.Log()

TOL = 5e-4  # tolerance against the existing ECE point estimate (at four reported decimals)
LOESS_FRAC = 0.75  # the default Austin & Steyerberg used


# ---------------------------------------------------------------- measures
def loess_curve(y, p):
    """The loess calibration curve f(p) fitted on the held-out set. No bins."""
    from statsmodels.nonparametric.smoothers_lowess import lowess

    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    f = lowess(endog=y, exog=p, frac=LOESS_FRAC, it=0, return_sorted=False)
    return np.clip(np.asarray(f, dtype=float), 0.0, 1.0)


def ici_family(y, p):
    """ICI, E50, E90 and Emax - all summaries of |p - f(p)|."""
    d = np.abs(loess_curve(y, p) - np.asarray(p, dtype=float))
    return (float(d.mean()), float(np.median(d)), float(np.percentile(d, 90)), float(d.max()))


def spiegelhalter(y, p):
    """A formal test of calibration. The null is that the predicted probabilities are true.

    The Brier score standardised by its expectation and variance under that
    null. No binning and no curve fitting, so no arbitrary choice enters.
    """
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), S.EPS, 1 - S.EPS)
    num = float(np.sum((y - p) * (1 - 2 * p)))
    den = float(np.sqrt(np.sum((1 - 2 * p) ** 2 * p * (1 - p))))
    if den == 0:
        return float("nan"), float("nan")
    z = num / den
    # two-sided p by normal approximation. In a small sample it is an approximation, so read it with z.
    from math import erfc, sqrt

    return float(z), float(erfc(abs(z) / sqrt(2.0)))


def ece_null(p, nsim, seed):
    """The null distribution of ECE from holding the predictions fixed and drawing y* ~ Bernoulli(p).

    Such a sample is perfectly calibrated by construction, so this
    distribution is the ECE a finite sample produces under perfect
    calibration - that is, the bias of ECE.
    """
    r = np.random.default_rng(seed)
    p = np.asarray(p, dtype=float)
    v = np.empty(nsim, dtype=float)
    for i in range(nsim):
        v[i] = S.ece((r.random(len(p)) < p).astype(int), p)
    return v


def all_metrics(y, p, nsim, seed, with_auroc=True):
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    e = S.ece(y, p)
    ici, e50, e90, emax = ici_family(y, p)
    z, zp = spiegelhalter(y, p)
    nul = ece_null(p, nsim, seed)
    out = {
        "n": int(len(y)),
        "pos_rate": float(y.mean()),
        "ece": e,
        "ece_null_mean": float(nul.mean()),
        "ece_null_p975": float(np.percentile(nul, 97.5)),
        "ece_debiased": float(e - nul.mean()),
        "ece_exceeds_null": bool(e > np.percentile(nul, 97.5)),
        "ici": ici,
        "e50": e50,
        "e90": e90,
        "emax": emax,
        "sh_z": z,
        "sh_p": zp,
        "cal_large": float(p.mean() - y.mean()),
        "slope": S.calib_slope(y, p),
    }
    out["auroc"] = float(roc_auc_score(y, p)) if with_auroc else float("nan")
    return out


# ---------------------------------------------------------------- run
def run(name, fn, reps, nsim, ref):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    tr_m, te_m = S.temporal_masks(df)
    tr, te = np.where(tr_m)[0], np.where(te_m)[0]
    rate_te, rate_tr = float(y[te].mean()), float(y[tr].mean())

    m = S.make_model().fit(X[tr], y[tr])
    p_t = m.predict_proba(X[te])[:, 1]

    log("=" * 118)
    log(
        "%s   train %d / held-out %d   %d control repeats, %d null draws for the bias"
        % (name, len(tr), len(te), reps, nsim)
    )
    log("=" * 118)

    T = all_metrics(y[te], p_t, nsim, S.SEED + 1)
    if ref is not None:
        r0 = ref[(ref.dataset.str.startswith(name)) & (ref.setting.str.startswith("T"))]
        if len(r0):
            d0 = abs(float(r0.ECE.iloc[0]) - T["ece"])
            log(
                "  difference from the §8 time-split ECE %.2e -> %s"
                % (d0, "same" if d0 < TOL else "**differs - stopping**")
            )
            assert d0 < TOL, "failed to reproduce §8: %.6f against %.6f" % (
                float(r0.ECE.iloc[0]),
                T["ece"],
            )

    rows = [
        dict(T, dataset=name, arm="T. time split", n_rep=1, sh_p_frac_sig=float(T["sh_p"] < 0.05))
    ]

    for tag, mt, mr in (
        ("R1. random (standard)", False, False),
        ("R2. random + held-out rate matched", True, False),
        ("R3. random + train and held-out rates matched", True, True),
    ):
        acc = []
        for i in range(reps):
            r = np.random.default_rng(S.SEED + i)
            idx = r.permutation(len(y))
            ti, ri = idx[: len(te)], idx[len(te) :]
            if mt:
                ti = S.subsample_to_rate(y, ti, rate_te, r)
            if mr:
                ri = S.subsample_to_rate(y, ri, rate_tr, r)
            if len(np.unique(y[ti])) < 2 or len(np.unique(y[ri])) < 2:
                continue
            if len(ti) < 30 or len(ri) < 100:
                continue
            mm = S.make_model().fit(X[ri], y[ri])
            pp = mm.predict_proba(X[ti])[:, 1]
            # Running the full null set on every control repeat is expensive. The bias is
            # set by n and the prediction distribution, so fewer draws per repeat are averaged over repeats.
            acc.append(all_metrics(y[ti], pp, max(20, nsim // 20), S.SEED + 10000 + i))
        if not acc:
            log("%-34s no valid repeats - skipped" % tag)
            continue
        A = pd.DataFrame(acc)
        mean = {c: float(A[c].mean()) for c in A.columns if A[c].dtype.kind in "fi"}
        mean["ece_exceeds_null"] = float(A.ece_exceeds_null.mean())
        # Averaging p-values is meaningless; for the control arms the share of significant repeats is used.
        mean["sh_p"] = float("nan")
        mean["sh_p_frac_sig"] = float((A.sh_p < 0.05).mean())
        rows.append(dict(mean, dataset=name, arm=tag, n_rep=len(A)))

    out = pd.DataFrame(rows)
    log("")
    log(
        "%-34s %7s %9s %9s %8s %8s %8s %8s %8s"
        % ("split", "n", "ECE", "debiased", "ICI", "E50", "E90", "SH z", "AUROC")
    )
    log("-" * 118)
    for _, r in out.iterrows():
        log(
            "%-34s %7.0f %9.4f %9.4f %8.4f %8.4f %8.4f %8.2f %8.4f"
            % (r.arm, r.n, r.ece, r.ece_debiased, r.ici, r.e50, r.e90, r.sh_z, r.auroc)
        )
    log("")
    log(
        "  the ECE bias of the time split (the ECE expected under perfect calibration) = %.4f "
        "-> %.1f%% of the observed %.4f"
        % (T["ece_null_mean"], T["ece"], 100.0 * T["ece_null_mean"] / max(T["ece"], S.EPS))
    )
    log(
        "  does the observed ECE exceed the 97.5th null percentile (%.4f): %s"
        % (T["ece_null_p975"], "yes" if T["ece_exceeds_null"] else "no")
    )
    log(
        "  Spiegelhalter z = %.2f (two-sided p = %.3g) - %s"
        % (T["sh_z"], T["sh_p"], "calibration rejected" if T["sh_p"] < 0.05 else "not rejected")
    )
    log("")

    # ---- the ratios recomputed on all four measures ----
    rat = []
    base = out[out.arm.str.startswith("T")].iloc[0]
    for _, r in out[~out.arm.str.startswith("T")].iterrows():
        row = {"dataset": name, "control": r.arm, "n_rep": int(r.n_rep)}
        for k in ("ece", "ece_debiased", "ici", "e90"):
            row["%s_temporal" % k] = float(base[k])
            row["%s_control" % k] = float(r[k])
            row["%s_ratio" % k] = float(base[k]) / float(r[k]) if float(r[k]) > 0 else float("nan")
        rat.append(row)
    R = pd.DataFrame(rat)
    log(
        "%-34s %9s %9s %9s %9s"
        % ("control design", "ECE ratio", "debiased ratio", "ICI ratio", "E90 ratio")
    )
    log("-" * 118)
    for _, r in R.iterrows():
        log(
            "%-34s %9.2f %9.2f %9.2f %9.2f"
            % (r.control, r.ece_ratio, r.ece_debiased_ratio, r.ici_ratio, r.e90_ratio)
        )
    log("")
    return rows, rat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--nsim", type=int, default=1000)
    a = ap.parse_args()

    log("Binning-free calibration measures - removing the risk of resting on ECE alone")
    log("ICI/E50/E90/Emax (loess, frac=%.2f) / Spiegelhalter z / debiased ECE" % LOESS_FRAC)
    log("%d control repeats, %d null draws, seed %d" % (a.reps, a.nsim, S.SEED))
    log("")

    ref = None
    _p = os.path.join(RES, "prevalence_control.csv")
    if os.path.exists(_p):
        ref = pd.read_csv(_p)

    rows, rat = [], []
    for name, fn in S.DATASETS:
        x, z = run(name, fn, a.reps, a.nsim, ref)
        rows += x
        rat += z

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "calibration_metrics.csv"), index=False, encoding="utf-8")
    R = pd.DataFrame(rat)
    R.to_csv(os.path.join(RES, "calibration_metrics_ratio.csv"), index=False, encoding="utf-8")

    log("=" * 118)
    log("verdict")
    log("=" * 118)
    log("[how to read] Four ratios pointing the same way mean the conclusion is not")
    log("              an artefact of ECE. Any one of them falling below 1 means the")
    log("              claim does not hold on that measure, and the text has to say so.")
    log("")
    bad = []
    for _, r in R.iterrows():
        ks = [
            ("ECE", r.ece_ratio),
            ("debiased", r.ece_debiased_ratio),
            ("ICI", r.ici_ratio),
            ("E90", r.e90_ratio),
        ]
        lo = [k for k, v in ks if not (v > 1.0)]
        log(
            "  %-10s %-34s %s"
            % (
                r.dataset,
                r.control,
                "all four above 1" if not lo else "**measures at or below 1: %s**" % ", ".join(lo),
            )
        )
        if lo:
            bad.append((r.dataset, r.control, lo))
    log("")
    if bad:
        log(
            "  **some measures fail to exceed 1 in %d settings. State this in the text.**"
            % len(bad)
        )
    else:
        log("  All four measures exceed 1 in every setting - the conclusion does not")
        log("  depend on the choice of measure.")
    log("")
    for name, _ in S.DATASETS:
        t = out[(out.dataset == name) & (out.arm.str.startswith("T"))].iloc[0]
        log(
            "  %s time split: %.1f%% of the ECE is bias, %.4f after debiasing, ICI %.4f"
            % (name, 100.0 * t.ece_null_mean / max(t.ece, S.EPS), t.ece_debiased, t.ici)
        )
    log("")
    log("saved: %s" % os.path.join(RES, "calibration_metrics.csv"))
    log("      %s" % os.path.join(RES, "calibration_metrics_ratio.csv"))
    from pathlib import Path

    log.save(Path(RES) / "calibration_metrics_summary.txt")


if __name__ == "__main__":
    main()
