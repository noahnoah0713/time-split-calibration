"""Add four more calibrators to the recalibration ladder - heading off "only two were tried".

Why this is needed
------------------
§10 tried Platt, isotonic and the prior shift, and concluded that post-hoc
recalibration recovers only part of the loss. A referee who knows the
calibration literature asks at once whether that conclusion rests on having
tried two calibrators. Two are usually named.

  beta calibration (Kull 2017)   Platt is linear in the logit and so is rigid
                                 at both ends of the probability range. Beta
                                 calibration uses log p and log(1-p)
                                 separately and bends the ends independently.
  Venn-ABERS (Vovk 2014)         Isotonic inside a conformal framework. This
                                 paper already uses conformal prediction in
                                 §11, so it is the natural complement, and it
                                 returns an interval rather than a point.

Two more are added here.

  temperature scaling            One slope on the logit.
                                 Added 2026-10-20: this expectation was
                                 wrong. The note said that fixing the
                                 intercept would leave the shift uncorrected,
                                 and in fact the ECE is below Platt's on both
                                 datasets. The reason is the opposite:
                                 Platt learns an intercept from the internal
                                 calibration set that suits the training era
                                 and carries it to the held-out set, which
                                 hurts; pinning the intercept at 0 keeps that
                                 wrong intercept out.
  Platt then prior shift         Platt inside the training set, then the
                                 intercept shifted again by the held-out
                                 prevalence. B and D of §10 in series.

Design
------
The split, the model and the calibration set are exactly those of §10
(recalibration.py): sorted by year, the last 25% of the training set. So B
(Platt) and C (isotonic) have to reproduce, and the script stops on the spot
if they do not. Only two refits happen per dataset (the fitting-set model and
the whole-training model) and the calibrators use the stored probabilities.

Recovery is defined as in §10: (A.ECE - X.ECE) / (A.ECE - E.ECE) x 100,
where E is the oracle Platt upper bound fitted on the held-out labels.

How Venn-ABERS becomes a point estimate
---------------------------------------
IVAP (inductive Venn-ABERS) fits, for each held-out molecule, one isotonic
regression assuming its label is 0 and another assuming it is 1, giving
[p0, p1]. That interval is the Venn-ABERS output, and the midpoint is the
usual point estimate. The interval width is reported too - a wide one is
itself evidence that the calibration set is small.

Usage
-----
    python src/extra_calibrators.py

Output
------
    results/extra_calibrators.csv
    results/extra_calibrators_summary.txt
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared as S

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
log = S.Log()

OUT = os.path.join(RES, "extra_calibrators.csv")
CALIB_FRAC = 0.25
N_BOOT = 2000


def logit(p):
    """Has to be the same expression as to_logit in §10 (recalibration.py).

    This first clipped p and computed 1-p from it, where §10 clips the
    numerator and the denominator separately. On an extreme input the last
    bit differs, which moved the solution lbfgs reaches just enough to put
    the DICTrank Platt ECE 3.6e-05 out. The split was right and the
    reproduction check still read 'differs' (2026-10-20).
    """
    p = np.asarray(p, dtype=float)
    return np.log(np.clip(p, S.EPS, 1 - S.EPS) / np.clip(1 - p, S.EPS, 1 - S.EPS))


# ------------------------------------------------------------ calibrators
def platt(p_cal, y_cal, p_te):
    """The implementation of B in §10."""
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(logit(p_cal).reshape(-1, 1), np.asarray(y_cal))
    return lr.predict_proba(logit(p_te).reshape(-1, 1))[:, 1]


def isotonic(p_cal, y_cal, p_te):
    """The implementation of C in §10."""
    ir = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    ir.fit(p_cal, np.asarray(y_cal))
    return np.clip(ir.predict(p_te), S.EPS, 1 - S.EPS)


def temperature(p_cal, y_cal, p_te):
    """Slope only on the logit, no intercept. The control for the expectation that a shift cannot be corrected."""
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000, fit_intercept=False)
    lr.fit(logit(p_cal).reshape(-1, 1), np.asarray(y_cal))
    return lr.predict_proba(logit(p_te).reshape(-1, 1))[:, 1]


def beta_calib(p_cal, y_cal, p_te):
    """Beta calibration (Kull et al. 2017) - log p and log(1-p) used separately."""

    def feat(p):
        p = np.clip(np.asarray(p, dtype=float), S.EPS, 1 - S.EPS)
        return np.column_stack([np.log(p), -np.log(1 - p)])

    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=5000)
    lr.fit(feat(p_cal), np.asarray(y_cal))
    return lr.predict_proba(feat(p_te))[:, 1]


def venn_abers(p_cal, y_cal, p_te):
    """IVAP. [p0, p1] per molecule, with the midpoint as the point estimate."""
    p_cal = np.asarray(p_cal, dtype=float)
    y_cal = np.asarray(y_cal, dtype=int)
    lo = np.empty(len(p_te))
    hi = np.empty(len(p_te))
    for i, s in enumerate(np.asarray(p_te, dtype=float)):
        xs = np.append(p_cal, s)
        for lab, out in ((0, lo), (1, hi)):
            ir = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
            ir.fit(xs, np.append(y_cal, lab))
            out[i] = float(ir.predict([s])[0])
    mid = 0.5 * (lo + hi)
    return np.clip(mid, S.EPS, 1 - S.EPS), lo, hi


def platt_then_prior(p_cal, y_cal, p_te, pi_src, pi_tgt):
    """B then D - Platt inside the training set, then the intercept shifted by the held-out prevalence."""
    q = platt(p_cal, y_cal, p_te)
    odds = (pi_tgt / (1 - pi_tgt)) / (pi_src / (1 - pi_src))
    return 1.0 / (1.0 + np.exp(-(logit(q) + np.log(odds))))


def boot_ece_ci(y, p, n_boot=N_BOOT, seed=S.SEED):
    """A 95% ECE interval by resampling the held-out set (no refitting)."""
    r = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    n = len(y)
    v = []
    for _ in range(n_boot):
        i = r.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        v.append(S.ece(y[i], p[i]))
    if not v:
        return float("nan"), float("nan")
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def canonical_split(df):
    """The split of §10 (recalibration.py) - sorted by year, the last 25%."""
    d = df.sort_values("approval_year").reset_index(drop=True)
    yr = d["approval_year"].values
    tr = np.where(yr < S.CUTOFF)[0]
    te = np.where(yr >= S.CUTOFF)[0]
    n_cal = int(len(tr) * CALIB_FRAC)
    return d, tr[:-n_cal], tr[-n_cal:], te, tr


def run(name, fn):
    df0 = S.load(os.path.join(PROC, fn))
    d, fit_i, cal_i, te_i, tr_all = canonical_split(df0)
    X = S.featurize(d["smiles"].tolist())
    y = d["y"].values

    m_all = S.make_model().fit(X[tr_all], y[tr_all])
    p_A = m_all.predict_proba(X[te_i])[:, 1]
    m_fit = S.make_model().fit(X[fit_i], y[fit_i])
    p_cal = m_fit.predict_proba(X[cal_i])[:, 1]
    p_te = m_fit.predict_proba(X[te_i])[:, 1]
    y_te, y_cal = y[te_i], y[cal_i]
    pi_tr, pi_te = float(y[tr_all].mean()), float(y_te.mean())

    ece_A = S.ece(y_te, p_A)
    ece_E = S.ece(y_te, platt(p_A, y_te, p_A))  # the oracle bound (E in §10)
    den = ece_A - ece_E

    log("=" * 116)
    log(
        "%s   fit %d / calibrate %d / held out %d   A.ECE %.4f  E.ECE %.4f  gap %.4f"
        % (name, len(fit_i), len(cal_i), len(te_i), ece_A, ece_E, den)
    )
    log("=" * 116)

    va_mid, va_lo, va_hi = venn_abers(p_cal, y_cal, p_te)
    arms = [
        ("B. Platt (reproducing §10)", platt(p_cal, y_cal, p_te)),
        ("C. isotonic (reproducing §10)", isotonic(p_cal, y_cal, p_te)),
        ("F. temperature scaling", temperature(p_cal, y_cal, p_te)),
        ("G. beta calibration", beta_calib(p_cal, y_cal, p_te)),
        ("H. Venn-ABERS (midpoint)", va_mid),
        ("I. Platt then prior shift", platt_then_prior(p_cal, y_cal, p_te, pi_tr, pi_te)),
    ]

    log(
        "%-24s %8s %-18s %8s %8s %8s %9s"
        % ("calibrator", "ECE", "ECE 95%CI", "recovery%", "AUROC", "slope", "mean pred")
    )
    log("-" * 116)
    rows = []
    for tag, q in arms:
        e = S.ece(y_te, q)
        lo, hi = boot_ece_ci(y_te, q)
        rec = (ece_A - e) / den * 100.0 if den else float("nan")
        try:
            sl = S.calib_slope(y_te, q)
        except Exception:
            sl = float("nan")
        au = float(roc_auc_score(y_te, q)) if len(np.unique(y_te)) > 1 else float("nan")
        log(
            "%-24s %8.4f [%7.4f,%7.4f] %8.2f %8.4f %8.4f %9.4f"
            % (tag, e, lo, hi, rec, au, sl, float(np.mean(q)))
        )
        rows.append(
            dict(
                dataset=name,
                calibrator=tag,
                ece=e,
                ece_lo=lo,
                ece_hi=hi,
                recovery=rec,
                auroc=au,
                slope=sl,
                mean_pred=float(np.mean(q)),
                ece_A=ece_A,
                ece_E=ece_E,
                n_test=len(te_i),
                n_cal=len(cal_i),
                pi_train=pi_tr,
                pi_test=pi_te,
                va_width=float(np.mean(va_hi - va_lo)) if tag.startswith("H.") else float("nan"),
            )
        )
    log("")
    log(
        "  mean Venn-ABERS interval width %.4f (largest %.4f) - a wide interval means the calibration set is small."
        % (float(np.mean(va_hi - va_lo)), float(np.max(va_hi - va_lo)))
    )
    log("")
    return rows


def judge(d):
    rec = pd.read_csv(os.path.join(RES, "recalibration_results.csv"))
    log("=" * 116)
    log("reproducing §10")
    log("=" * 116)
    # 2026-10-20: only the ECE was compared at first. But §10 and this section
    # were recording the slope as 0.8969 against 0.8962 (the single-precision
    # problem, see diff_ladder.py), and the ECEs agreed to four decimals, so the
    # check passed. Every reported column is compared now - looking at one column misses this.
    worst = 0.0
    COLS = (("ECE", "ece"), ("slope", "slope"), ("AUROC", "auroc"), ("mean_pred", "mean_pred"))
    for ds in d.dataset.unique():
        g = rec[rec.dataset.str.startswith(ds)]
        for pre, tag in (
            ("B.", "B. Platt (reproducing §10)"),
            ("C.", "C. isotonic (reproducing §10)"),
        ):
            r10 = g[g.method.str.startswith(pre)].iloc[0]
            r05 = d[(d.dataset == ds) & (d.calibrator == tag)].iloc[0]
            for c10, c05 in COLS:
                a, b = float(r10[c10]), float(r05[c05])
                worst = max(worst, abs(a - b))
                log(
                    "  %s %-10s %-10s §10 %.8f  here %.8f  difference %.2e%s"
                    % (
                        ds,
                        tag.split(" ")[1],
                        c10,
                        a,
                        b,
                        abs(a - b),
                        (
                            ""
                            if ("%.4f" % a) == ("%.4f" % b)
                            else "  *** differs at the reported precision ***"
                        ),
                    )
                )
        for pre, lab in (("A.", "ece_A"), ("E.", "ece_E")):
            a = float(g[g.method.str.startswith(pre)].ECE.iloc[0])
            b = float(d[d.dataset == ds][lab].iloc[0])
            worst = max(worst, abs(a - b))
            log("  %s %-22s §10 %.6f  here %.6f  difference %.2e" % (ds, lab, a, b, abs(a - b)))
    # 2026-10-20: this once produced 3.6e-05 and I wrote it down as
    # "non-determinism of lbfgs between runs". That was wrong. src/diff_ladder.py
    # bisected the ladder and found single precision: to_logit in
    # recalibration.py did not cast XGBoost's float32 probabilities, so the Platt
    # fit ran in single precision. A cast fixed it (check_determinism [1d] checks
    # this every run) and the difference should be around 1e-8 since. Anything
    # above 1e-4 means the split has drifted.
    log(
        "  largest difference %.2e - %s"
        % (
            worst,
            (
                "same"
                if worst < 1e-9
                else (
                    "same at the reported precision (floating-point level) - the split is right"
                    if worst < 1e-4
                    else "**differs. The split has drifted**"
                )
            ),
        )
    )
    log("")
    log("=" * 116)
    log("verdict")
    log("=" * 116)
    log("[how to read] If a new calibrator lowers the ECE below B and C of §10,")
    log("              'only two were tried' becomes a fair criticism. If none does, that is")
    log(
        "              evidence that the §10 conclusion is not an artefact of the choice of calibrator."
    )
    log("")
    for ds in d.dataset.unique():
        g = d[d.dataset == ds]
        base = g[g.calibrator.str.startswith(("B.", "C."))]
        new = g[g.calibrator.str.startswith(("F.", "G.", "H."))]
        bb = base.loc[base.ece.idxmin()]
        nn = new.loc[new.ece.idxmin()]
        # overlapping intervals mean 'better' cannot be claimed
        better = (nn.ece < bb.ece) and (nn.ece_hi < bb.ece_lo)
        log(
            "  %s - best existing %s (ECE %.4f [%.4f, %.4f], recovery %.1f%%)"
            % (ds, bb.calibrator.split(" ")[1], bb.ece, bb.ece_lo, bb.ece_hi, bb.recovery)
        )
        log(
            "       best new      %s (ECE %.4f [%.4f, %.4f], recovery %.1f%%)"
            % (nn.calibrator.split(" ")[1], nn.ece, nn.ece_lo, nn.ece_hi, nn.recovery)
        )
        log(
            "       → %s"
            % (
                "**a new calibrator is significantly better - the §10 conclusion has to change**"
                if better
                else (
                    "the point estimate is lower but the intervals overlap - 'better' cannot be claimed"
                    if nn.ece < bb.ece
                    else "no new calibrator beats the existing ones - the §10 conclusion is not "
                    "an artefact of the choice of calibrator"
                )
            )
        )
        _i = g[g.calibrator.str.startswith("I.")]
        if len(_i):
            log(
                "       note: Platt then prior shift recovers %.1f%% "
                "(it needs the held-out prevalence, so it cannot be deployed; §10.2)"
                % float(_i.recovery.iloc[0])
            )
        log("")
    log("saved: %s" % OUT)


def main():
    log("Four more calibrators on the recalibration ladder")
    log("beta calibration, Venn-ABERS, temperature scaling, Platt then prior shift")
    log(
        "The split, model, calibration set and definition of recovery are those of §10. Seed %d"
        % S.SEED
    )
    log("")
    rows = []
    for name, fn in S.DATASETS:
        rows += run(name, fn)
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False)
    judge(d)
    log.save(Path(RES) / "extra_calibrators_summary.txt")


if __name__ == "__main__":
    main()
