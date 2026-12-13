"""
Sensitivity to tie handling in the sort - how far §10 (recalibration) and §11
(conformal) depend on an arbitrary choice (added 2026-09-22).

Why this is needed
------------------
§10 and §11 sort the training set by approval year and take the most recent
CALIB_FRAC as the internal calibration set. But compounds pile up on the
boundary year:

    DILIrank  boundary 1997  only 2 of that year's 16 training compounds enter
    DICTrank  boundary 1998  only 3 of that year's 20 training compounds enter

Which of the remaining 14 or 17 takes their place is decided by how the sort
handles ties.

    conformal_prediction.py : np.argsort(yr[train_idx])        -> quicksort (unstable)
    recalibration.py        : df.sort_values("approval_year")  -> quicksort (unstable)
    grid_calibration.py     : np.argsort(..., kind="stable")   -> stable

None of the three uses randomness, so all reproduce, and none has a
principled basis. In fact the DILIrank 90% marginal coverage of §11 is
0.737, while §9.6 computes the same combination with a stable sort and gets
0.705. Whether that 0.032 threatens the conclusion has to be measured.

A different row order also makes XGBoost's subsample and colsample draw
different rows, so the model itself changes. The two effects are separated.

Three experiments
-----------------
  E1. the boundary tie assignment alone - which of the boundary-year
      compounds enter the calibration set is drawn at random, while the
      fitting-set row order is always canonical (year then original index)
  E2. the fitting-set row order alone - the calibration set is fixed by a
      stable sort and only the fitting-set row order is shuffled
  E3. the three current implementations reproduced - np.argsort default /
      pandas sort_values default / stable sort

How to read it
--------------
A large spread in E1 means the numbers of §10 and §11 cannot be written as
single values and have to be ranges. A large spread in E2 means they are
noise from the model fit rather than a property of the time split. Small in
both means §10 and §11 stand as they are.

Usage
-----
    python src/tiebreak_sensitivity.py [--reps 20]

Output
------
    results/tiebreak_sensitivity.csv
    results/tiebreak_sensitivity_summary.txt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _shared as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

CALIB_FRAC = 0.25  # as in recalibration.py / conformal_prediction.py
ALPHAS = [0.10, 0.20]
log = S.Log()


# ------------------------------------------------------------ recalibration (as in recalibration.py)
def to_logit(p):
    # 2026-10-20: XGBoost's predict_proba returns float32. Without a cast the
    # logit and the logistic fit run in single precision (see step 10 of
    # src/diff_ladder.py). Everything is promoted to float64.
    p = np.asarray(p, dtype=np.float64)
    return np.log(np.clip(p, S.EPS, 1 - S.EPS) / np.clip(1 - p, S.EPS, 1 - S.EPS))


def platt(p_cal, y_cal, p_test):
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(to_logit(p_cal).reshape(-1, 1), y_cal)
    return lr.predict_proba(to_logit(p_test).reshape(-1, 1))[:, 1]


def isotonic(p_cal, y_cal, p_test):
    ir = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    ir.fit(p_cal, y_cal)
    return np.clip(ir.predict(p_test), S.EPS, 1 - S.EPS)


# ------------------------------------------------------------ conformal (as in conformal_prediction.py)
def conformal_eval(p_calib, y_calib, p_test, y_test, alpha):
    s_calib = 1 - np.where(y_calib == 1, p_calib, 1 - p_calib)
    n = len(s_calib)
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    qhat = np.quantile(s_calib, q_level, method="higher")
    in1 = (1 - p_test) <= qhat
    in0 = p_test <= qhat
    cov = np.where(y_test == 1, in1, in0)
    pos, neg = y_test == 1, y_test == 0
    return dict(
        marginal=float(cov.mean()),
        cov_pos=float(cov[pos].mean()) if pos.any() else np.nan,
        cov_neg=float(cov[neg].mean()) if neg.any() else np.nan,
        empty=float(((~in0) & (~in1)).mean()),
    )


# ------------------------------------------------------------ split variants
def canonical_order(yr, idx):
    """Year ascending, ties by original row number ascending. The one order that is uniquely determined."""
    return idx[np.lexsort((idx, yr[idx]))]


def variant_indices(kind, yr, tr_idx, n_cal, rng=None, df=None):
    """Build (fit_idx, cal_idx) according to kind, in the order the model will see."""
    if kind == "stable":  # grid_calibration.py / the supplementary analysis
        srt = tr_idx[np.argsort(yr[tr_idx], kind="stable")]
        return srt[:-n_cal], srt[-n_cal:]
    if kind == "npargsort":  # the current conformal_prediction.py
        srt = tr_idx[np.argsort(yr[tr_idx])]
        return srt[:-n_cal], srt[-n_cal:]
    if kind == "pandas":  # the current recalibration.py
        srt = np.asarray(pd.Series(yr[tr_idx], index=tr_idx).sort_values().index.values)
        return srt[:-n_cal], srt[-n_cal:]
    if kind == "E1":  # only the boundary tie assignment is randomised
        srt = canonical_order(yr, tr_idx)
        boundary = yr[srt[-n_cal]]
        above = srt[yr[srt] > boundary]  # always in the calibration set
        tie = srt[yr[srt] == boundary]  # the contested band
        # everything below the boundary is in the fitting set - setdiff1d below handles it.
        k = n_cal - len(above)
        pick = rng.choice(tie, size=k, replace=False) if k > 0 else np.array([], int)
        cal = np.concatenate([np.sort(pick), above])
        fit = canonical_order(yr, np.setdiff1d(tr_idx, cal, assume_unique=False))
        return fit, cal
    if kind == "E2":  # only the fitting-set row order is shuffled
        srt = canonical_order(yr, tr_idx)
        fit, cal = srt[:-n_cal], srt[-n_cal:]
        fit = fit.copy()
        rng.shuffle(fit)
        return fit, cal
    raise ValueError(kind)


# ------------------------------------------------------------ evaluate one variant
def evaluate(X, y, te, fit_idx, cal_idx, A_ece, E_ece):
    m = S.make_model().fit(X[fit_idx], y[fit_idx])
    p_cal = m.predict_proba(X[cal_idx])[:, 1]
    p_te = m.predict_proba(X[te])[:, 1]
    yte, ycal = y[te], y[cal_idx]

    p_B = platt(p_cal, ycal, p_te)
    p_C = isotonic(p_cal, ycal, p_te)
    den = A_ece - E_ece
    row = dict(
        n_fit=len(fit_idx),
        n_cal=len(cal_idx),
        auroc=roc_auc_score(yte, p_te),
        ece_Ap=S.ece(yte, p_te),
        ece_B=S.ece(yte, p_B),
        ece_C=S.ece(yte, p_C),
    )
    row["rec_B"] = 100 * (A_ece - row["ece_B"]) / den
    row["rec_C"] = 100 * (A_ece - row["ece_C"]) / den
    for a in ALPHAS:
        c = conformal_eval(p_cal, ycal, p_te, yte, a)
        t = "conf%d" % int((1 - a) * 100)
        row[t + "_marginal"] = c["marginal"]
        row[t + "_pos"] = c["cov_pos"]
        row[t + "_neg"] = c["cov_neg"]
        row[t + "_empty"] = c["empty"]
    return row


# ------------------------------------------------------------ one dataset
def run(name, path, reps):
    df = S.load(DATA / path)
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values
    tr, te = S.temporal_masks(df)
    tr_idx = np.where(tr)[0]
    n_cal = int(len(tr_idx) * CALIB_FRAC)

    srt = canonical_order(yr, tr_idx)
    boundary = int(yr[srt[-n_cal]])
    n_tie = int((yr[tr_idx] == boundary).sum())
    n_tie_in = int((yr[srt[-n_cal:]] == boundary).sum())

    log("=" * 92)
    log(f"{name}   train {len(tr_idx)} / held out {int(te.sum())}   calibration set {n_cal}")
    log(
        f"  boundary year {boundary} - only {n_tie_in} of that year's {n_tie} training compounds enter"
    )
    log(
        f"  => the placement of the other {n_tie - n_tie_in} is an arbitrary choice made by the tie handling"
    )
    log("=" * 92)

    # the baselines A (whole training, no recalibration) and E (oracle) - computed once in the canonical order
    full = canonical_order(yr, tr_idx)
    m_full = S.make_model().fit(X[full], y[full])
    p_base = m_full.predict_proba(X[te])[:, 1]
    A_ece = S.ece(y[te], p_base)
    E_ece = S.ece(y[te], platt(p_base, y[te], p_base))
    log(
        f"\n  baseline A no recalibration ECE {A_ece:.4f} / E oracle ECE {E_ece:.4f} "
        f"(recoverable {A_ece - E_ece:.4f}) - fixed in the canonical order"
    )

    rows = []

    # --- E3. the three current implementations
    log("\n--- E3. the three current implementations reproduced ---")
    for kind, tag in (
        ("npargsort", "np.argsort default (§11 current)"),
        ("pandas", "pandas sort_values default (§10 current)"),
        ("stable", "stable sort (§9.6 supplementary)"),
    ):
        fit_idx, cal_idx = variant_indices(kind, yr, tr_idx, n_cal)
        r = evaluate(X, y, te, fit_idx, cal_idx, A_ece, E_ece)
        r.update(dataset=name, experiment="E3. current implementation", variant=tag, seed="")
        rows.append(r)
        log(
            f"  {tag:32s} conf90 {r['conf90_marginal']:.4f}  conf80 {r['conf80_marginal']:.4f}"
            f"  B recovery {r['rec_B']:5.1f}%  C recovery {r['rec_C']:5.1f}%"
        )
    # do the three variants really give different calibration sets?
    sets = {}
    for kind in ("npargsort", "pandas", "stable"):
        _, c = variant_indices(kind, yr, tr_idx, n_cal)
        sets[kind] = set(c.tolist())
    log(
        f"  calibration sets compared: np.argsort and pandas share {len(sets['npargsort'] & sets['pandas'])}/{n_cal}, "
        f"np.argsort∩stable {len(sets['npargsort'] & sets['stable'])}/{n_cal}"
    )

    # --- E1. the boundary tie assignment alone
    log(f"\n--- E1. boundary tie assignment randomised ({reps} draws) ---")
    for i in range(reps):
        rng = np.random.default_rng(S.SEED + i)
        fit_idx, cal_idx = variant_indices("E1", yr, tr_idx, n_cal, rng)
        r = evaluate(X, y, te, fit_idx, cal_idx, A_ece, E_ece)
        r.update(dataset=name, experiment="E1. boundary ties", variant="random", seed=S.SEED + i)
        rows.append(r)
    sub = pd.DataFrame([r for r in rows if r["experiment"].startswith("E1")])
    for col, lab in (
        ("conf90_marginal", "conf90 marginal coverage"),
        ("conf80_marginal", "conf80 marginal coverage"),
        ("rec_B", "B Platt recovery %"),
        ("rec_C", "C isotonic recovery %"),
        ("auroc", "AUROC"),
    ):
        log(
            f"  {lab:22s} median {sub[col].median():8.4f}  "
            f"range {sub[col].min():8.4f}-{sub[col].max():8.4f}  spread {sub[col].max()-sub[col].min():.4f}"
        )

    # --- E2. the fitting-set row order alone
    log(f"\n--- E2. fitting-set row order randomised ({reps} draws, calibration set fixed) ---")
    for i in range(reps):
        rng = np.random.default_rng(1000 + S.SEED + i)
        fit_idx, cal_idx = variant_indices("E2", yr, tr_idx, n_cal, rng)
        r = evaluate(X, y, te, fit_idx, cal_idx, A_ece, E_ece)
        r.update(
            dataset=name,
            experiment="E2. row order of the fitting set",
            variant="random",
            seed=1000 + S.SEED + i,
        )
        rows.append(r)
    sub = pd.DataFrame([r for r in rows if r["experiment"].startswith("E2")])
    for col, lab in (
        ("conf90_marginal", "conf90 marginal coverage"),
        ("conf80_marginal", "conf80 marginal coverage"),
        ("rec_B", "B Platt recovery %"),
        ("rec_C", "C isotonic recovery %"),
        ("auroc", "AUROC"),
    ):
        log(
            f"  {lab:22s} median {sub[col].median():8.4f}  "
            f"range {sub[col].min():8.4f}-{sub[col].max():8.4f}  spread {sub[col].max()-sub[col].min():.4f}"
        )

    for r in rows:
        r["A_ece"] = A_ece
        r["E_ece"] = E_ece
        r["boundary_year"] = boundary
        r["n_tie"] = n_tie
        r["n_tie_in_calib"] = n_tie_in
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()

    log("Sensitivity to tie handling - how far §10 and §11 depend on an arbitrary choice")
    log(f"{a.reps} draws, seed {S.SEED}, cut-off {S.CUTOFF}, calibration fraction {CALIB_FRAC}")
    log("")

    allrows = []
    for name, f in S.DATASETS:
        allrows += run(name, f, a.reps)
        log("")

    out = pd.DataFrame(allrows)
    cols = [
        "dataset",
        "experiment",
        "variant",
        "seed",
        "boundary_year",
        "n_tie",
        "n_tie_in_calib",
        "n_fit",
        "n_cal",
        "auroc",
        "A_ece",
        "E_ece",
        "ece_Ap",
        "ece_B",
        "ece_C",
        "rec_B",
        "rec_C",
        "conf90_marginal",
        "conf90_pos",
        "conf90_neg",
        "conf90_empty",
        "conf80_marginal",
        "conf80_pos",
        "conf80_neg",
        "conf80_empty",
    ]
    out = out[cols]
    out.to_csv(RES / "tiebreak_sensitivity.csv", index=False)

    # ------------------------------------------------ verdict
    log("=" * 92)
    log("verdict")
    log("=" * 92)
    log("")
    log(
        f"{'dataset':10s} {'measure':22s} {'E3 three current':>22s} {'E1 tie spread':>12s} {'E2 row spread':>13s}"
    )
    log("-" * 92)
    for name, _ in S.DATASETS:
        d = out[out.dataset == name]
        e3 = d[d.experiment.str.startswith("E3")]
        for col, lab in (
            ("conf90_marginal", "conf90 marginal coverage"),
            ("conf80_marginal", "conf80 marginal coverage"),
            ("rec_B", "B Platt recovery %"),
            ("rec_C", "C isotonic recovery %"),
            ("auroc", "AUROC"),
        ):
            r3 = "%.4f / %.4f / %.4f" % tuple(e3[col].tolist())
            w1 = d[d.experiment.str.startswith("E1")][col]
            w2 = d[d.experiment.str.startswith("E2")][col]
            log(
                f"{name:10s} {lab:22s} {r3:>22s} {w1.max()-w1.min():12.4f} {w2.max()-w2.min():13.4f}"
            )
        log("-" * 92)
    log("")
    log(
        "[E3 column order] np.argsort default (current §11) / pandas default (current §10) / stable sort (§9.6)"
    )
    log("[how to read] A large E1 spread means the numbers of §10 and §11 have to be ranges.")
    log(
        "              A large E2 spread means they are noise from the model fit rather than a property of the time split."
    )
    log(
        "              If both spreads are far smaller than the gap the conclusion rests on (0.90 against 0.74, say), the current values stand."
    )
    log("")
    log(f"saved: {RES / 'tiebreak_sensitivity.csv'}")
    log(f"      {RES / 'tiebreak_sensitivity_summary.txt'}")
    log.save(RES / "tiebreak_sensitivity_summary.txt")


if __name__ == "__main__":
    main()
