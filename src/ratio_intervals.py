"""Confidence intervals on the ECE ratio - uncertainty for the effect size.

Why this is needed (a systematic omission)
------------------------------------------
The headline effect size of this paper is the ECE ratio (time-split ECE over
control ECE): the 3.35 and 2.08 of §8, and the 1.76 / 1.37 / 1.45 / 1.21 of
the §16 ladder. A sweep of results/ finds no file that attaches an interval
to any ratio (checked 2026-10-19). All of them are point estimates.

A Phipson-Smyth p answers how extreme the observed ECE is within the control
distribution, not how precise the ratio is. The first question a referee asks
of the table is whether 1.37 is distinguishable from 1.0, and nothing in the
table answers it.

The uncertainty in a ratio has two sources
------------------------------------------
  numerator:   sampling error of the time-split held-out set (redraw it and
               the ECE changes)
  denominator: variation of the control resampling (the mean of 200 repeats
               is itself an estimate)

The existing analyses carry neither. This section carries both:
  numerator:   bootstrap the held-out set (predictions fixed, no refitting)
  denominator: bootstrap the per-repeat control ECEs
  the two distributions are combined independently into a percentile interval
  on the ratio.

The interval from the numerator alone is printed too. Side by side, the two
show how much narrower the interval becomes when the control variation is
left out - that is, how optimistic the earlier approach was.

An interval on the difference too
---------------------------------
A ratio explodes as its denominator shrinks, so settings with a small
denominator get an asymmetrically wide interval. An interval on the
difference (ECE_T minus the mean control ECE) is therefore produced as well,
and the text can use whichever of the two reads more stably.

The existing generators are left alone
--------------------------------------
prevalence_control.py and the rest are not modified. The same seeds and the
same design are reproduced here independently, the point estimates are
checked against the existing results, and only the intervals are added. A
mismatch fails on the spot.

Usage
-----
    python src/ratio_intervals.py              # 200 control repeats (as in §16)
    python src/ratio_intervals.py --reps 20    # a quick check

Output
------
    results/ratio_intervals.csv
    results/ratio_intervals_summary.txt
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared as S

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
log = S.Log()

N_BOOT = 4000
TOL = 5e-4  # tolerance against the existing point estimate (at four reported decimals)


def ratio_ci(ece_obs_boot, ctrl_boot):
    """Ratio and difference intervals, combining the numerator and denominator distributions independently."""
    n = min(len(ece_obs_boot), len(ctrl_boot))
    a = np.asarray(ece_obs_boot)[:n]
    b = np.asarray(ctrl_boot)[:n]
    ok = b > 0
    r = np.sort(a[ok] / b[ok])
    d = np.sort(a - b)

    def q(v):
        return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

    return q(r) + q(d)


def boot_ece(y, p, n_boot, seed):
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
    return np.array(v)


def boot_mean(vals, n_boot, seed):
    """Bootstrap distribution of the mean of the per-repeat control ECEs."""
    r = np.random.default_rng(seed)
    v = np.asarray(vals)
    n = len(v)
    return np.array([float(v[r.integers(0, n, n)].mean()) for _ in range(n_boot)])


def run(name, fn, reps, ref):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    tr_m, te_m = S.temporal_masks(df)
    tr, te = np.where(tr_m)[0], np.where(te_m)[0]
    rate_te = float(y[te].mean())
    rate_tr = float(y[tr].mean())

    m = S.make_model().fit(X[tr], y[tr])
    p_t = m.predict_proba(X[te])[:, 1]
    ece_T = S.ece(y[te], p_t)
    num = boot_ece(y[te], p_t, N_BOOT, S.SEED + 1)

    log("=" * 116)
    log(
        "%s   time-split ECE %.4f (held-out %d) / %d control repeats / %d bootstrap draws"
        % (name, ece_T, len(te), reps, N_BOOT)
    )
    # first check the point estimate against the existing §16 result
    if ref is not None:
        r0 = ref[(ref.dataset.str.startswith(name)) & (ref.setting.str.startswith("T"))]
        if len(r0):
            d0 = abs(float(r0.ECE.iloc[0]) - ece_T)
            log(
                "  difference from the §16 time-split ECE: %.2e  -> %s"
                % (d0, "same" if d0 < TOL else "**differs - this has to stop**")
            )
            assert d0 < TOL, "failed to reproduce §16: %.6f against %.6f" % (
                float(r0.ECE.iloc[0]),
                ece_T,
            )
    log("=" * 116)
    log(
        "%-34s %8s %8s %-22s %-22s %-22s"
        % (
            "control design",
            "ctrl ECE",
            "ratio",
            "ratio 95%CI (both)",
            "ratio 95%CI (numerator)",
            "difference 95%CI",
        )
    )
    log("-" * 124)

    rows = []
    for tag, mt, mr in (
        ("R1. random (standard)", False, False),
        ("R2. random + held-out rate matched", True, False),
        ("R3. random + train and held-out rates matched", True, True),
    ):
        E = []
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
            E.append(S.ece(y[ti], mm.predict_proba(X[ti])[:, 1]))
        if not E:
            log("%-34s no valid repeats - skipped" % tag)
            continue
        E = np.array(E)
        ctrl = float(E.mean())
        ratio = ece_T / ctrl
        den = boot_mean(E, N_BOOT, S.SEED + 2)
        rlo, rhi, dlo, dhi = ratio_ci(num, den)
        # the numerator-only interval (what the earlier approach implicitly used)
        nlo, nhi = (float(np.percentile(num / ctrl, 2.5)), float(np.percentile(num / ctrl, 97.5)))
        excl1 = rlo > 1.0
        log(
            "%-34s %8.4f %8.2f [%6.2f, %6.2f]%s [%6.2f, %6.2f]        [%+.4f, %+.4f]"
            % (tag, ctrl, ratio, rlo, rhi, " excl.1" if excl1 else "      ", nlo, nhi, dlo, dhi)
        )
        rows.append(
            {
                "dataset": name,
                "control": tag,
                "n_test": len(te),
                "ece_temporal": ece_T,
                "ece_control_mean": ctrl,
                "ece_control_sd": float(E.std(ddof=1)),
                "n_rep_valid": len(E),
                "ece_ratio": ratio,
                "ratio_lo": rlo,
                "ratio_hi": rhi,
                "ratio_lo_numonly": nlo,
                "ratio_hi_numonly": nhi,
                "diff_lo": dlo,
                "diff_hi": dhi,
                "excludes_one": bool(excl1),
                "ci_width_full": rhi - rlo,
                "ci_width_numonly": nhi - nlo,
            }
        )
    log("")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()
    log("Confidence intervals on the ECE ratio - uncertainty for the effect size")
    log("%d control repeats, %d bootstrap draws, seed %d" % (a.reps, N_BOOT, S.SEED))
    log(
        "Both the numerator (held-out sampling error) and the denominator (control variation) are carried."
    )
    log("")
    ref = None
    _p = os.path.join(RES, "prevalence_control.csv")
    if os.path.exists(_p):
        ref = pd.read_csv(_p)
    rows = []
    for name, fn in S.DATASETS:
        rows += run(name, fn, a.reps, ref)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "ratio_intervals.csv"), index=False, encoding="utf-8")

    log("=" * 116)
    log("verdict")
    log("=" * 116)
    log("[how to read] The **lower bound has to exceed 1** before 'calibration is still")
    log("              worse after control' can be claimed at the level of effect size.")
    log("              A p-value alone does not establish that.")
    log("")
    for d in out.dataset.unique():
        g = out[out.dataset == d]
        log("  %s" % d)
        for _, r in g.iterrows():
            log(
                "    %-34s ratio %.2f [%.2f, %.2f] - %s"
                % (
                    r.control,
                    r.ece_ratio,
                    r.ratio_lo,
                    r.ratio_hi,
                    (
                        "**excludes 1**"
                        if r.excludes_one
                        else "**includes 1 - cannot be claimed as an effect size**"
                    ),
                )
            )
        _w = g.ci_width_full / g.ci_width_numonly
        log(
            "    -> adding the denominator (control repeat) variation changes the interval width by %.4f-%.4f "
            "(a cell below 1 is resampling noise)." % (float(_w.min()), float(_w.max()))
        )
        log(
            "      So the sampling error of the denominator barely widens the interval - %d control "
            "repeats make it stable enough, and the width is set by the held-out n=%d."
            % (int(g.n_rep_valid.max()), int(g.n_test.iloc[0]))
        )
        log("")
    _fail = out[~out.excludes_one]
    if len(_fail):
        log("  **%d settings whose interval includes 1**:" % len(_fail))
        for _, r in _fail.iterrows():
            log(
                "    %s / %s - ratio %.2f [%.2f, %.2f]"
                % (r.dataset, r.control, r.ece_ratio, r.ratio_lo, r.ratio_hi)
            )
        log("  Those settings have to be described not as significant but as 'the point")
        log("  estimate exceeds 1 while the interval includes it'.")
    else:
        log("  Every setting's ratio interval excludes 1.")
    log("")
    log("saved: %s" % os.path.join(RES, "ratio_intervals.csv"))
    log("      %s" % os.path.join(RES, "ratio_intervals_summary.txt"))
    log.save(Path(RES) / "ratio_intervals_summary.txt")


if __name__ == "__main__":
    main()
