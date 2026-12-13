"""Sweep the training prevalence - is the calibration error a function of the
gap between training and held-out prevalence?

Why this is needed
------------------
The prevalence ladder of §16 shows three points only (R1, R2, R3). The
A->D->C->B three-way decomposition in concept_shift.py pointed to 82.0%
(DILIrank) and 98.1% (DICTrank) of the excess ECE belonging to the training
prevalence. The next question is one: is that a functional relation, or did
three points happen to land that way?

Here time is removed entirely (only random splits are used) and the training
positive rate alone is varied over several levels to draw an ECE curve. If
the curve bottoms out at a gap of 0 and rises monotonically on both sides,
the calibration error is a systematic function of the label component of the
distribution shift. Marking where the time split's real gap falls on the
curve then explains the value in §8.

Design (the held-out set is fixed; only the training positive rate moves)
-------------------------------------------------------------------------
  held out : drawn at random at the same size and positive rate as the time
             split (DILIrank n=156 rate 0.3077 / DICTrank n=267 0.6142)
  training : a fixed size drawn from the remaining pool, with the positive
             rate varied level by level
  levels   : seven equal steps from 0.20 to 0.80, plus the held-out rate and
             the real pre-2010 rate (the two real values are on the axis, so
             they compare directly with §8)

The training size is set automatically to the largest the data allows: 95%
of what the pool can support at the tightest level (a rate of 0.20, which
needs many negatives). It differs by dataset, so it is written to the log.

How to read it
  - does the minimum ECE fall near a gap of 0 -> evidence that the label
    shift is the cause
  - the slope against |gap| -> one quotable sentence, 'ECE per 0.10 of
    prevalence gap'
  - the height of the curve at the time split's real gap against its height
    at a gap of 0 -> the part of the §8 ECE explained by the label shift alone

Limits
  - the training size is fixed, so no size effect is included (by design).
  - matching the rate resamples without replacement, so chemical-space
    representativeness shifts a little between levels.
  - these are random splits, so there is no covariate or concept shift. The
    curve shows the label shift's effect on its own, not an upper bound on it.

Usage
-----
    python src/prevalence_sweep.py                 # 100 repeats per level
    python src/prevalence_sweep.py --reps 10       # a quick check

Output
------
    results/prevalence_sweep.csv        by level
    results/prevalence_sweep_reps.csv   per repeat (for the error bars)
    results/prevalence_sweep_summary.txt
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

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
PROGRESS = os.path.join(RES, "prevalence_sweep_progress.txt")


def prog(msg):
    """Append to the file as each level finishes, so progress is readable while it runs."""
    import datetime

    with open(PROGRESS, "a", encoding="utf-8") as f:
        f.write("%s  %s\n" % (datetime.datetime.now().strftime("%H:%M:%S"), msg))


BASE_LEVELS = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
SAFETY = 0.95  # headroom so the pool is not exhausted
N_BOOT = 2000


def metrics(y, p):
    d = S.decompose(y, p)
    return {
        "auroc": float(roc_auc_score(y, p)),
        "ece": S.ece(y, p),
        "slope": S.calib_slope(y, p),
        "rel": d["reliability"],
        "res": d["resolution"],
    }


def feasible_train_n(n_pool_pos, n_pool_neg, levels):
    """The largest training size every level can be drawn at."""
    caps = []
    for L in levels:
        cap_by_pos = n_pool_pos / L if L > 0 else np.inf
        cap_by_neg = n_pool_neg / (1 - L) if L < 1 else np.inf
        caps.append(min(cap_by_pos, cap_by_neg))
    return int(np.floor(min(caps) * SAFETY))


def ols(x, y):
    """Ordinary least squares with an intercept. Returns (slope, intercept)."""
    A = np.c_[np.ones(len(x)), np.asarray(x, dtype=float)]
    b, *_ = np.linalg.lstsq(A, np.asarray(y, dtype=float), rcond=None)
    return float(b[1]), float(b[0])


def run(name, fn, reps):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    tr_mask, te_mask = S.temporal_masks(df)

    n_test = int(te_mask.sum())
    rate_test = float(y[te_mask].mean())  # the time split's held-out positive rate
    rate_pre = float(y[tr_mask].mean())  # the time split's training positive rate
    gap_obs = rate_pre - rate_test  # the real gap of §8

    # the held-out set is fixed, so the pool is determined too
    n_te_pos = int(round(n_test * rate_test))
    n_te_neg = n_test - n_te_pos
    all_pos = np.where(y == 1)[0]
    all_neg = np.where(y == 0)[0]
    pool_pos = len(all_pos) - n_te_pos
    pool_neg = len(all_neg) - n_te_neg

    levels = sorted(set([round(v, 4) for v in BASE_LEVELS + [rate_test, rate_pre]]))
    n_train = feasible_train_n(pool_pos, pool_neg, levels)

    log("=" * 104)
    log("%s   %d in total (%d positive / %d negative)" % (name, len(y), len(all_pos), len(all_neg)))
    log(
        "  held-out fixed: n=%d, positive rate %.4f (%d positive / %d negative) - as in the time split"
        % (n_test, rate_test, n_te_pos, n_te_neg)
    )
    log(
        "  training pool: %d positive / %d negative  ->  fixed training size %d"
        % (pool_pos, pool_neg, n_train)
    )
    log("  %d levels: %s" % (len(levels), ", ".join("%.4f" % v for v in levels)))
    log(
        "  the real gap of §8: training %.4f - held out %.4f = %+.4f"
        % (rate_pre, rate_test, gap_obs)
    )
    prog(
        "%s starting - %d levels x %d repeats = %d fits (training n %d)"
        % (name, len(levels), reps, len(levels) * reps, n_train)
    )
    log("=" * 104)
    log(
        "%-9s %7s %8s %7s %8s %8s %8s %8s %6s"
        % (
            "train rate",
            "gap",
            "train n",
            "AUROC",
            "ECE",
            "ECE sd",
            "slope",
            "reliability",
            "valid",
        )
    )
    log("-" * 104)

    agg, per_rep = [], []
    for li, L in enumerate(levels):
        n_pos = int(round(n_train * L))
        n_neg = n_train - n_pos
        if n_pos > pool_pos or n_neg > pool_neg or n_pos < 2 or n_neg < 2:
            log(
                "%-9.4f  cannot be drawn (%d positive / %d negative needed) - skipped"
                % (L, n_pos, n_neg)
            )
            continue
        acc = {k: [] for k in ("auroc", "ece", "slope", "rel", "res", "train_rate")}
        for i in range(reps):
            r = np.random.default_rng(S.SEED + 20000 + li * 1000 + i)
            te = np.concatenate(
                [
                    r.choice(all_pos, n_te_pos, replace=False),
                    r.choice(all_neg, n_te_neg, replace=False),
                ]
            )
            te_set = set(te.tolist())
            p_pos = np.array([v for v in all_pos if v not in te_set])
            p_neg = np.array([v for v in all_neg if v not in te_set])
            tr = np.concatenate(
                [r.choice(p_pos, n_pos, replace=False), r.choice(p_neg, n_neg, replace=False)]
            )
            m = S.make_model().fit(X[tr], y[tr])
            p = m.predict_proba(X[te])[:, 1]
            mm = metrics(y[te], p)
            for k, v in mm.items():
                acc[k].append(v)
            acc["train_rate"].append(float(y[tr].mean()))
            per_rep.append({"dataset": name, "level": L, "rep": i, "gap": L - rate_test, **mm})
        if not acc["ece"]:
            continue
        E = np.array(acc["ece"])
        log(
            "%-9.4f %+7.4f %8d %7.4f %8.4f %8.4f %8.4f %8.4f %6d"
            % (
                L,
                L - rate_test,
                n_train,
                float(np.mean(acc["auroc"])),
                float(E.mean()),
                float(E.std(ddof=1)) if len(E) > 1 else 0.0,
                float(np.mean(acc["slope"])),
                float(np.mean(acc["rel"])),
                len(E),
            )
        )
        prog(
            "  %s level %d/%d  train rate %.4f  ECE %.4f  (%d repeats done)"
            % (name, li + 1, len(levels), L, float(E.mean()), len(E))
        )
        agg.append(
            {
                "dataset": name,
                "level": L,
                "gap": L - rate_test,
                "train_n": n_train,
                "n_test": n_test,
                "test_rate": rate_test,
                "train_rate_actual": float(np.mean(acc["train_rate"])),
                "auroc": float(np.mean(acc["auroc"])),
                "ece": float(E.mean()),
                "ece_sd": float(E.std(ddof=1)) if len(E) > 1 else 0.0,
                "ece_se": (float(E.std(ddof=1)) / np.sqrt(len(E)) if len(E) > 1 else 0.0),
                "slope": float(np.mean(acc["slope"])),
                "rel": float(np.mean(acc["rel"])),
                "res": float(np.mean(acc["res"])),
                "n_rep": len(E),
                "is_test_rate": abs(L - round(rate_test, 4)) < 1e-9,
                "is_pre2010_rate": abs(L - round(rate_pre, 4)) < 1e-9,
            }
        )
    log("")
    return (
        agg,
        per_rep,
        dict(rate_test=rate_test, rate_pre=rate_pre, gap_obs=gap_obs, n_train=n_train),
    )


def judge(name, A, R, meta):
    """Three readings of whether the curve really is a function of the gap."""
    a = pd.DataFrame(A)
    r = pd.DataFrame(R)
    log("  %s" % name)

    # (1) where is the minimum
    i = int(a.ece.values.argmin())
    log(
        "    the lowest ECE %.4f is at a training rate of %.4f (gap %+.4f) - "
        "%.4f away from a gap of 0"
        % (a.ece.iloc[i], a.level.iloc[i], a.gap.iloc[i], abs(a.gap.iloc[i]))
    )

    # (2) the slope against |gap| (regressed on the per-repeat rows, bootstrap CI by repeat)
    g = np.abs(r.gap.values)
    e = r.ece.values
    b, a0 = ols(g, e)
    rng = np.random.default_rng(S.SEED)
    bs = []
    for _ in range(N_BOOT):
        k = rng.integers(0, len(g), len(g))
        if np.std(g[k]) == 0:
            continue
        bs.append(ols(g[k], e[k])[0])
    bs = np.sort(np.array(bs))
    lo, hi = (
        (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
        if len(bs)
        else (np.nan, np.nan)
    )
    log(
        "    slope against |gap|: ECE %+.4f per 0.10 of gap "
        "[%+.4f, %+.4f]  (intercept %.4f, %d repeats)"
        % (b * 0.10, lo * 0.10, hi * 0.10, a0, len(g))
    )

    # (2b) the two one-sided slopes, which assume no symmetry. Folding them into
    #      one |gap| slope hides a curve that leans to one side.
    sides = {}
    for lab, sel in (
        ("train rate < held-out rate (gap negative)", r.gap.values < 0),
        ("train rate > held-out rate (gap positive)", r.gap.values > 0),
    ):
        gg, ee = r.gap.values[sel], r.ece.values[sel]
        if len(gg) < 10 or np.std(gg) == 0:
            log("    %s: too few points for a slope (%d)" % (lab, len(gg)))
            sides[lab] = float("nan")
            continue
        bb = ols(np.abs(gg), ee)[0]
        log("    %s: ECE %+.4f per 0.10 of gap (%d repeats)" % (lab, bb * 0.10, len(gg)))
        sides[lab] = bb * 0.10
    vals = [v for v in sides.values() if v == v]
    if len(vals) == 2:
        log(
            "      -> the two slopes differ by %+.4f. A large difference means the curve is"
            % (vals[1] - vals[0])
        )
        log("        asymmetric and the single |gap| slope reads only as an average.")

    # (3) the height at the real gap against the height at a gap of 0
    e_at = float(np.interp(meta["gap_obs"], a.gap.values, a.ece.values))
    e_zero = float(np.interp(0.0, a.gap.values, a.ece.values))
    log(
        "    interpolated: gap 0 -> ECE %.4f / the real §8 gap %+.4f -> ECE %.4f "
        "(difference %+.4f, ratio %.2f)"
        % (e_zero, meta["gap_obs"], e_at, e_at - e_zero, e_at / e_zero if e_zero else float("nan"))
    )
    log("      [reading] Under a random split, moving the training prevalence off by")
    log("                as much as §8 does raises ECE to %.4f on its own. Comparing" % e_at)
    log("                that with the real time-split ECE of §8 gives the share")
    log(
        "                explained by the label shift (the §8 value is the temporal row of calibration_results.csv)."
    )
    log("")
    sl = list(sides.values()) if len(sides) == 2 else [float("nan")] * 2
    return {
        "dataset": name,
        "min_level": float(a.level.iloc[i]),
        "min_gap": float(a.gap.iloc[i]),
        "min_ece": float(a.ece.iloc[i]),
        "slope_per_0.10": b * 0.10,
        "slope_lo": lo * 0.10,
        "slope_hi": hi * 0.10,
        "intercept": a0,
        "slope_neg_side_per_0.10": sl[0],
        "slope_pos_side_per_0.10": sl[1],
        "ece_at_gap0": e_zero,
        "ece_at_obs_gap": e_at,
        "gap_obs": meta["gap_obs"],
        "n_rep_total": int(len(g)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100, help="repeats per level (default 100)")
    a = ap.parse_args()

    if os.path.exists(PROGRESS):
        os.remove(PROGRESS)
    prog("starting (%d repeats)" % a.reps)
    log("Training prevalence sweep - is the calibration error a function of the gap?")
    log("%d repeats per level, seed %d, %d bootstrap draws" % (a.reps, S.SEED, N_BOOT))
    log("Time is not used - every split is random.")
    log("")

    AGG, REP, JUD = [], [], []
    for name, fn in S.DATASETS:
        A, R, meta = run(name, fn, a.reps)
        AGG += A
        REP += R
        if A:
            JUD.append((name, A, R, meta))

    pd.DataFrame(AGG).to_csv(
        os.path.join(RES, "prevalence_sweep.csv"), index=False, encoding="utf-8"
    )
    pd.DataFrame(REP).to_csv(
        os.path.join(RES, "prevalence_sweep_reps.csv"), index=False, encoding="utf-8"
    )

    log("=" * 104)
    log("verdict")
    log("=" * 104)
    rows = [judge(*j) for j in JUD]
    pd.DataFrame(rows).to_csv(
        os.path.join(RES, "prevalence_sweep_fit.csv"), index=False, encoding="utf-8"
    )

    log("saved: %s" % os.path.join(RES, "prevalence_sweep.csv"))
    log("      %s" % os.path.join(RES, "prevalence_sweep_reps.csv"))
    log("      %s" % os.path.join(RES, "prevalence_sweep_fit.csv"))
    log("      %s" % os.path.join(RES, "prevalence_sweep_summary.txt"))
    prog("done - every file written")
    log.save(Path(RES) / "prevalence_sweep_summary.txt")


if __name__ == "__main__":
    main()
