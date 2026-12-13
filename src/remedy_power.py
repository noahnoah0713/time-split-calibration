"""Attach power to the claim that a prescription failed - the minimum detectable improvement.

Why this is needed (the weak point of a negative result)
--------------------------------------------------------
Much of what this paper concludes is negative.

  §20  recency weighting does not work
  §21  the applicability filter does not work
  §23  class weighting during training is no better than correcting afterwards
  §10  recalibration inside the training set recovers only part of the loss

Claiming a negative result means answering whether an effect would have been
visible had there been one. With held-out sets of 156 and 267, a small
improvement cannot be detected at all, and the repository holds not one
number recording that limit. Submitted as it stands, a referee sums it up in
one line: you did not distinguish no effect from no detection.

What this script does
---------------------
Each prescription is bootstrapped paired with no recalibration on the same
held-out set. The predictions are fixed and only the held-out set is
resampled, so the correlation between the two arms is preserved (a paired
design has lower variance than an independent comparison, hence more power).

  observed dECE        prescription ECE minus uncorrected ECE. Negative is an improvement.
  95% interval on dECE the paired bootstrap percentile.
  SE(dECE)             the bootstrap standard deviation.
  minimum detectable   MDE80 = 2.80 x SE (two-sided alpha 0.05, power 0.80).
                       An improvement at least this large would have been caught.
  the gap to close     uncorrected ECE minus the random-split control ECE (R1 of §8).
                       'Useful' means closing a good part of that gap.
  MDE / gap            the smallest improvement this study could detect, as a share of the gap.

The verdict is written as one of three.
  (a) the improvement is significant   the interval lies below 0
  (b) no useful improvement was shown  the interval includes 0 and is narrower than the gap
  (c) not detected (no verdict)        the interval includes 0 and is as wide as the gap

Important - every arm is recomputed in the original row order of §6 and §8.
§10 sorts by approval year before fitting, to split off the calibration set,
so its numbers differ slightly (see the comment in §10). A paired comparison
only means something on one fit, so nothing is sorted here and the
difference from the §10 values is printed alongside.

Usage
-----
    python src/remedy_power.py                 # 4000 bootstrap draws
    python src/remedy_power.py --boot 500      # a quick check

Output
------
    results/remedy_power.csv
    results/remedy_power_ad.csv
    results/remedy_power_summary.txt
"""

import argparse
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

CALIB_FRAC = 0.25  # the calibration fraction of §10
Z80 = 1.959963985 + 0.841621234  # two-sided 0.05 + power 0.80 = 2.8016
TOL = 5e-4


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), S.EPS, 1 - S.EPS)
    return np.log(p / (1 - p))


def platt(p_cal, y_cal, p_te):
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(logit(p_cal).reshape(-1, 1), y_cal)
    return lr.predict_proba(logit(p_te).reshape(-1, 1))[:, 1]


def isotonic(p_cal, y_cal, p_te):
    ir = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    ir.fit(p_cal, y_cal)
    return np.clip(ir.predict(p_te), S.EPS, 1 - S.EPS)


def prior_shift(p_te, src, tgt):
    odds = (tgt / (1 - tgt)) / (src / (1 - src))
    return 1.0 / (1.0 + np.exp(-(logit(p_te) + np.log(odds))))


def spw(y_tr, pi_target):
    npos = int((y_tr == 1).sum())
    nneg = int((y_tr == 0).sum())
    if npos == 0 or nneg == 0 or not (0 < pi_target < 1):
        return 1.0
    return (pi_target / (1.0 - pi_target)) / (npos / float(nneg))


def paired_boot(y, p0, p1, n_boot, seed):
    """Resample the same held-out set to build the dECE distribution. The predictions are fixed."""
    r = np.random.default_rng(seed)
    y = np.asarray(y)
    p0 = np.asarray(p0)
    p1 = np.asarray(p1)
    n = len(y)
    d = []
    for _ in range(n_boot):
        i = r.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        d.append(S.ece(y[i], p1[i]) - S.ece(y[i], p0[i]))
    d = np.asarray(d)
    return (
        float(np.percentile(d, 2.5)),
        float(np.percentile(d, 97.5)),
        float(d.std(ddof=1)),
        len(d),
    )


def tanimoto_max(fp_te, fp_tr):
    """Nearest-neighbour Tanimoto to the training set per held-out molecule (ECFP4 2048-bit blocks)."""
    A = (fp_te > 0).astype(np.float32)
    B = (fp_tr > 0).astype(np.float32)
    inter = A @ B.T
    a = A.sum(1)[:, None]
    b = B.sum(1)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = inter / (a + b - inter)
    t = np.nan_to_num(t, nan=0.0)
    return t.max(1)


# the prior criterion for 'useful': at least this share of the gap has to be closed.
# Comparing the interval width with the gap is wrong (fixed 2026-10-19). Even a
# narrow interval cannot support 'no improvement' when the largest improvement it
# allows is large. So the most favourable end of the interval (lo) is compared with the criterion.
USEFUL = 0.25


def verdict(lo, hi, gap):
    if hi < 0:
        return "(a) the improvement is significant"
    if lo > 0:
        return "(a') significantly worse instead"
    if gap != gap or gap <= 0:
        return "(c) not detected; no verdict"
    # When the largest improvement the interval allows (= -lo) falls short of a
    # useful size, 'no useful improvement' has actually been shown.
    if -lo < USEFUL * gap:
        return "(b) no useful improvement was shown"
    return "(c) not detected; no verdict"


def run(name, fn, n_boot, ref_pc, ref_rec, ref_rw, ref_cw):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values
    tr_m, te_m = S.temporal_masks(df)
    tr, te = np.where(tr_m)[0], np.where(te_m)[0]
    rate_tr, rate_te = float(y[tr].mean()), float(y[te].mean())

    # the reference arm - fitted exactly as in §6 and §8 (nothing is sorted)
    p_A = S.make_model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    ece_A = S.ece(y[te], p_A)

    log("=" * 126)
    log(
        "%s   train %d / held out %d   uncorrected ECE %.4f   %d bootstrap draws"
        % (name, len(tr), len(te), ece_A, n_boot)
    )
    r0 = ref_pc[(ref_pc.dataset.str.startswith(name)) & (ref_pc.setting.str.startswith("T"))]
    gap = float("nan")
    if len(r0):
        d0 = abs(float(r0.ECE.iloc[0]) - ece_A)
        log(
            "  difference from the §8 time-split ECE %.2e -> %s"
            % (d0, "same" if d0 < TOL else "**differs - stopping**")
        )
        assert d0 < TOL, "failed to reproduce §8"
    r1 = ref_pc[(ref_pc.dataset.str.startswith(name)) & (ref_pc.setting.str.startswith("R1"))]
    if len(r1):
        gap = ece_A - float(r1.ECE.iloc[0])
        log(
            "  the gap to close = uncorrected %.4f - random control %.4f = %.4f"
            % (ece_A, float(r1.ECE.iloc[0]), gap)
        )
    log("=" * 126)

    # the calibration set - the most recent 25% of the training set (chosen by year rank, rows not reordered)
    rank = np.argsort(np.argsort(yr[tr], kind="stable"))
    n_cal = int(len(tr) * CALIB_FRAC)
    cal = tr[rank >= len(tr) - n_cal]
    fit = tr[rank < len(tr) - n_cal]
    m_fit = S.make_model().fit(X[fit], y[fit])
    p_cal = m_fit.predict_proba(X[cal])[:, 1]
    p_te_fit = m_fit.predict_proba(X[te])[:, 1]

    arms = [
        ("A'. none (calibration set held out of the fit)", p_te_fit, "reference"),
        ("B. Platt (inside the training set)", platt(p_cal, y[cal], p_te_fit), "deployable"),
        ("C. isotonic (inside the training set)", isotonic(p_cal, y[cal], p_te_fit), "deployable"),
        (
            "D. prior-shift correction",
            prior_shift(p_A, rate_tr, rate_te),
            "assumed held-out positive rate",
        ),
    ]

    # recency weighting - tau* is taken from the internal selection of §20
    tau_star, tau_lab = None, "none"
    if ref_rw is not None:
        g = ref_rw[(ref_rw.dataset == name) & (ref_rw.kind == "inner")]
        if len(g):
            b = g.loc[g.ece.idxmin()]
            tau_star = None if pd.isna(b.tau) else float(b.tau)
            tau_lab = str(b.tag)
    if tau_star is not None:
        w = 0.5 ** ((S.CUTOFF - yr[tr]) / tau_star)
        p_R = S.make_model().fit(X[tr], y[tr], sample_weight=w).predict_proba(X[te])[:, 1]
        arms.append(
            ("R. recency weighting tau*=%g (internally chosen)" % tau_star, p_R, "deployable")
        )
    else:
        log(
            "  the internal selection of §20 chose 'no weighting' (%s) - the recency arm "
            "equals no recalibration and is not included." % tau_lab
        )

    # class weighting oracle - W1 of §23
    # §23 applies the same weight through a sample_weight on the positives rather
    # than scale_pos_weight (class_weighting.fit_w). The two are equivalent in the
    # objective, but XGBoost applies them at different points and the last digits
    # differ (about 0.005 in practice). A paired comparison means something only on one fit, so the §23 path is used as it is.
    w1 = spw(y[tr], rate_te)
    _sw = np.where(y[tr] == 1, float(w1), 1.0)
    p_W = S.make_model().fit(X[tr], y[tr], sample_weight=_sw).predict_proba(X[te])[:, 1]
    arms.append(("W1. class weight oracle (spw=%.4f)" % w1, p_W, "assumed held-out positive rate"))

    log(
        "%-36s %9s %9s %-20s %8s %9s %9s"
        % ("prescription", "ECE", "ΔECE", "d 95% interval", "SE", "MDE80", "MDE/gap")
    )
    log("-" * 126)
    rows = []
    for lab, p1, kind in arms:
        e1 = S.ece(y[te], p1)
        lo, hi, se, nb = paired_boot(y[te], p_A, p1, n_boot, S.SEED + 7)
        mde = Z80 * se
        rows.append(
            {
                "dataset": name,
                "remedy": lab,
                "deployable": kind,
                "ece_base": ece_A,
                "ece_remedy": e1,
                "delta": e1 - ece_A,
                "delta_lo": lo,
                "delta_hi": hi,
                "se": se,
                "mde80": mde,
                "gap_to_control": gap,
                "mde_over_gap": mde / gap if gap == gap and gap > 0 else float("nan"),
                "auroc_remedy": float(roc_auc_score(y[te], p1)),
                "n_boot_ok": nb,
                "verdict": verdict(lo, hi, gap),
            }
        )
        log(
            "%-36s %9.4f %+9.4f [%+.4f, %+.4f] %8.4f %9.4f %8.1f%%"
            % (
                lab,
                e1,
                e1 - ece_A,
                lo,
                hi,
                se,
                mde,
                100.0 * mde / gap if gap == gap and gap > 0 else float("nan"),
            )
        )
    log("")
    for r in rows:
        log("  %-36s %s" % (r["remedy"], r["verdict"]))
    log("")

    # the difference from §10 is declared openly
    if ref_rec is not None:
        g = ref_rec[ref_rec.dataset.str.startswith(name)]
        log("  ECE difference from §10 (fitted after sorting by approval year) - nothing")
        log("  was sorted here, for the paired comparison:")
        for pref, lab in (("B.", "Platt"), ("C.", "Isotonic"), ("D.", "prior-shift")):
            q = g[g.method.str.startswith(pref)]
            w2 = [r for r in rows if r["remedy"].startswith(pref)]
            if len(q) and w2:
                log(
                    "    %-14s §10 %.4f / here %.4f (difference %+.4f)"
                    % (
                        lab,
                        float(q.ECE.iloc[0]),
                        w2[0]["ece_remedy"],
                        w2[0]["ece_remedy"] - float(q.ECE.iloc[0]),
                    )
                )
    if ref_cw is not None:
        q = ref_cw[(ref_cw.dataset == name) & (ref_cw.arm.str.startswith("W1"))]
        w2 = [r for r in rows if r["remedy"].startswith("W1")]
        if len(q) and w2:
            d = w2[0]["ece_remedy"] - float(q.ece.iloc[0])
            log(
                "  difference from W1 of §23 %+.4f -> %s"
                % (d, "same" if abs(d) < TOL else "**needs checking**")
            )
    if ref_rw is not None and tau_star is not None:
        q = ref_rw[(ref_rw.dataset == name) & (ref_rw.kind == "weight") & (ref_rw.tau == tau_star)]
        w2 = [r for r in rows if r["remedy"].startswith("R.")]
        if len(q) and w2:
            d = w2[0]["ece_remedy"] - float(q.ece.iloc[0])
            log(
                "  difference from tau*=%g of §20 %+.4f -> %s"
                % (tau_star, d, "same" if abs(d) < TOL else "**needs checking**")
            )
    log("")

    # ---- the applicability filter changes n, so it is handled separately ----
    fp = X[:, :2048]
    sim = tanimoto_max(fp[te], fp[tr])
    ad_rows = []
    log("  the applicability filter - discarding the least similar first, bootstrapped")
    log("  paired with a control that discards the same number at random (the design of §21).")
    log(
        "%-10s %8s %10s %10s %+10s %-20s %8s"
        % ("discarded", "n left", "filter ECE", "random ECE", "Δ", "d 95% interval", "MDE80")
    )
    log("-" * 126)
    for f in (0.1, 0.2, 0.3, 0.4, 0.5):
        n_keep = int(round(len(te) * (1 - f)))
        keep = np.argsort(-sim)[:n_keep]
        e_ad = S.ece(y[te][keep], p_A[keep])
        r = np.random.default_rng(S.SEED + 11)
        e_rd = float(
            np.mean(
                [
                    S.ece(y[te][k], p_A[k])
                    for k in (r.choice(len(te), n_keep, replace=False) for _ in range(200))
                    if len(np.unique(y[te][k])) > 1
                ]
            )
        )
        # paired bootstrap: both designs are rebuilt inside each resample
        rb = np.random.default_rng(S.SEED + 12)
        d = []
        for _ in range(n_boot):
            i = rb.integers(0, len(te), len(te))
            yy, pp, ss = y[te][i], p_A[i], sim[i]
            if len(np.unique(yy)) < 2:
                continue
            k1 = np.argsort(-ss)[:n_keep]
            k2 = rb.choice(len(i), n_keep, replace=False)
            if len(np.unique(yy[k1])) < 2 or len(np.unique(yy[k2])) < 2:
                continue
            d.append(S.ece(yy[k1], pp[k1]) - S.ece(yy[k2], pp[k2]))
        d = np.asarray(d)
        lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
        se = float(d.std(ddof=1))
        mde = Z80 * se
        ad_rows.append(
            {
                "dataset": name,
                "drop_frac": f,
                "n_keep": n_keep,
                "ece_ad": e_ad,
                "ece_random_drop": e_rd,
                "delta": e_ad - e_rd,
                "delta_lo": lo,
                "delta_hi": hi,
                "se": se,
                "mde80": mde,
                "n_boot_ok": len(d),
                "verdict": verdict(lo, hi, gap),
            }
        )
        log(
            "%-10.1f %8d %10.4f %10.4f %+10.4f [%+.4f, %+.4f] %8.4f"
            % (f, n_keep, e_ad, e_rd, e_ad - e_rd, lo, hi, mde)
        )
    log("")
    return rows, ad_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()
    log(
        "Attaching power to the claim that a prescription failed - the minimum detectable improvement"
    )
    log(
        "%d paired bootstrap draws (predictions fixed, only the held-out set resampled), seed %d"
        % (a.boot, S.SEED)
    )
    log("MDE80 = %.4f x SE  (two-sided alpha 0.05, power 0.80)" % Z80)
    log(
        "the criterion for a 'useful improvement': at least %.0f%% of the gap to close"
        % (USEFUL * 100)
    )
    log("")

    def rd(n):
        p = os.path.join(RES, n)
        return pd.read_csv(p) if os.path.exists(p) else None

    pc = rd("prevalence_control.csv")
    rec = rd("recalibration_results.csv")
    rw = rd("recency_weighting.csv")
    cw = rd("class_weighting.csv")
    assert pc is not None, "prevalence_control.csv is missing - run §8 first"

    rows, ad = [], []
    for name, fn in S.DATASETS:
        x, z = run(name, fn, a.boot, pc, rec, rw, cw)
        rows += x
        ad += z

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(RES, "remedy_power.csv"), index=False, encoding="utf-8")
    A = pd.DataFrame(ad)
    A.to_csv(os.path.join(RES, "remedy_power_ad.csv"), index=False, encoding="utf-8")

    log("=" * 126)
    log("verdict")
    log("=" * 126)
    log("[how to read] This table separates 'no effect' from 'not detected'.")
    log(
        "          (b) = even the largest improvement the interval allows falls short of %.0f%% of the gap."
        % (USEFUL * 100)
    )
    log("          (c) = the interval cannot yet rule out a useful improvement. The text")
    log("          must not say 'no improvement' but 'the interval allows up to X'.")
    log("")
    for v, g in R.groupby("verdict"):
        log("  %s - %d" % (v, len(g)))
        for _, r in g.iterrows():
            log("      %-10s %s" % (r.dataset, r.remedy))
    log("")
    _hold = R[R.verdict.str.startswith("(c)")]
    if len(_hold):
        log("  the largest improvement the undecided arms allow:")
        for _, r in _hold.iterrows():
            log(
                "      %-10s %-36s up to %.4f (%.0f%% of the gap)"
                % (r.dataset, r.remedy, -r.delta_lo, 100.0 * (-r.delta_lo) / r.gap_to_control)
            )
        log("")
    dep = R[R.deployable == "deployable"]
    if len(dep):
        log(
            "  of the %d deployable prescriptions, %d improve significantly"
            % (len(dep), int(dep.verdict.str.startswith("(a)").sum()))
        )
    log("")
    for name, _ in S.DATASETS:
        g = R[R.dataset == name]
        if not len(g):
            continue
        log(
            "  %s - gap %.4f, smallest detectable improvement %.4f-%.4f "
            "(%.0f-%.0f%% of the gap)"
            % (
                name,
                g.gap_to_control.iloc[0],
                g.mde80.min(),
                g.mde80.max(),
                100 * g.mde_over_gap.min(),
                100 * g.mde_over_gap.max(),
            )
        )
    log("")
    log("saved: %s" % os.path.join(RES, "remedy_power.csv"))
    log("      %s" % os.path.join(RES, "remedy_power_ad.csv"))
    log.save(Path(RES) / "remedy_power_summary.txt")


if __name__ == "__main__":
    main()
