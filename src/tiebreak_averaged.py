"""Remove the arbitrariness from the point estimates of §10 and §11 - limitation 12.

Why this is needed
------------------
Limitation 12 reads:

    "The point estimates of §10 and §11 are reproducible but arbitrary
     (§9.6). The tie assignment at the boundary of the internal calibration
     set and the row order of the fitting set move them. The conclusions
     hold under every variant, but the numbers have to be written as ranges."

§9.6 already shows how far they move (E1, 20 draws on boundary ties; E2, 20
on row order). But the numbers in the §10 and §11 tables are still the
result of one arbitrary choice - one realisation fixed by which sort
function was used. Recording the spread and removing the arbitrariness from
the point estimate itself are different things.

What this script does
---------------------
It randomises both sources together over R repeats (E4) and uses the mean as
the new point estimate. A mean does not depend on the arbitrary choice,
which is the standard remedy.

  E1 (§9.6)  boundary tie assignment randomised
  E2 (§9.6)  fitting-set row order randomised
  E4 (here)  both at once, plus the row order of the whole-training model

The whole-training model (row A of §10) also moves with the row order, so it
is included. The denominator of the recovery in §10 (A - E) then varies per
repeat too, and the recovery carries the arbitrariness at both ends.

The script also counts whether the conclusions hold in every repeat.
Reporting the spread alone cannot confirm 'the conclusions hold' - the
inequality has to be checked repeat by repeat.
  C1  is the conformal 90% coverage below nominal?
  C2  is the recovery of recalibration inside the training set (B) under 100%?
  C3  do the two datasets have different best methods (the conclusion of §10)?

C3 matters most - §10 says the prior-shift correction wins on DILIrank and
Platt on DICTrank, and if that order comes from one realisation it is not a
conclusion.

Usage
-----
    python src/tiebreak_averaged.py              # 50 repeats
    python src/tiebreak_averaged.py --reps 100
    python src/tiebreak_averaged.py --fresh

Each repeat is saved as it finishes, so an interrupted run continues.

Output
------
    results/tiebreak_averaged.csv          per repeat
    results/tiebreak_averaged_summary.txt
    results/tiebreak_averaged_progress.txt
"""

import argparse
import os
import sys
import time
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

OUT = os.path.join(RES, "tiebreak_averaged.csv")
PROG = os.path.join(RES, "tiebreak_averaged_progress.txt")
CALIB_FRAC = 0.25
ALPHAS = (0.10, 0.20)


def progress(m):
    with open(PROG, "a", encoding="utf-8") as f:
        f.write("%s  %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), m))


def append_row(row):
    df = pd.DataFrame([row])
    if os.path.exists(OUT):
        df.to_csv(OUT, mode="a", header=False, index=False, encoding="utf-8")
    else:
        df.to_csv(OUT, index=False, encoding="utf-8")


def done_set():
    if not os.path.exists(OUT):
        return set()
    try:
        d = pd.read_csv(OUT)
    except Exception:
        return set()
    if "dataset" not in d.columns or "rep" not in d.columns:
        return set()
    return set(zip(d.dataset.astype(str), d.rep.astype(int)))


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), S.EPS, 1 - S.EPS)
    return np.log(p / (1 - p))


def platt(p_cal, y_cal, p_te):
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(logit(p_cal).reshape(-1, 1), np.asarray(y_cal))
    return lr.predict_proba(logit(p_te).reshape(-1, 1))[:, 1]


def isotonic(p_cal, y_cal, p_te):
    ir = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    ir.fit(p_cal, np.asarray(y_cal))
    return np.clip(ir.predict(p_te), S.EPS, 1 - S.EPS)


def prior_shift(p, src, tgt):
    odds = (tgt / (1 - tgt)) / (src / (1 - src))
    return 1.0 / (1.0 + np.exp(-(logit(p) + np.log(odds))))


def conformal_eval(p_cal, y_cal, p_te, y_te, alpha):
    """The implementation of conformal_prediction.py."""
    s_cal = 1 - np.where(np.asarray(y_cal) == 1, p_cal, 1 - p_cal)
    n = len(s_cal)
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    qhat = np.quantile(s_cal, q_level, method="higher")
    in1 = (1 - p_te) <= qhat
    in0 = p_te <= qhat
    size = in1.astype(int) + in0.astype(int)
    cov = np.where(np.asarray(y_te) == 1, in1, in0)
    pos, neg = np.asarray(y_te) == 1, np.asarray(y_te) == 0
    return {
        "marginal": float(cov.mean()),
        "pos": float(cov[pos].mean()) if pos.sum() else float("nan"),
        "neg": float(cov[neg].mean()) if neg.sum() else float("nan"),
        "empty": float((size == 0).mean()),
    }


def canonical(yr, idx):
    """An order fully determined by year then original index."""
    idx = np.asarray(idx)
    return idx[np.lexsort((idx, yr[idx]))]


def joint_split(yr, tr_idx, n_cal, rng):
    """E4 - randomise the boundary tie assignment and the fitting-set row order together."""
    srt = canonical(yr, tr_idx)
    boundary = yr[srt[-n_cal]]
    above = srt[yr[srt] > boundary]
    tie = srt[yr[srt] == boundary]
    k = n_cal - len(above)
    pick = rng.choice(tie, size=k, replace=False) if k > 0 else np.array([], dtype=int)
    cal = np.concatenate([np.sort(pick), above])
    fit = np.setdiff1d(tr_idx, cal, assume_unique=False).copy()
    rng.shuffle(fit)  # the row order is randomised too
    return fit, cal


def run(name, fn, reps, done):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values
    tr_m, te_m = S.temporal_masks(df)
    tr_idx, te = np.where(tr_m)[0], np.where(te_m)[0]
    n_cal = int(round(len(tr_idx) * CALIB_FRAC))
    pi_tr, pi_te = float(y[tr_idx].mean()), float(y[te].mean())

    _srt = canonical(yr, tr_idx)
    boundary = int(yr[_srt[-n_cal]])
    n_tie = int((yr[tr_idx] == boundary).sum())

    log("=" * 124)
    log(
        "%s   train %d / held out %d   calibration set %d   boundary year %d (%d training compounds that year)"
        % (name, len(tr_idx), len(te), n_cal, boundary, n_tie)
    )
    log(
        "  E4: boundary ties, fitting-set row order and whole-training row order randomised together"
    )
    log("=" * 124)

    for r_i in range(reps):
        if (name, r_i) in done:
            continue
        rng = np.random.default_rng(S.SEED + 7000 + r_i)
        # row A - the whole training set, only the row order randomised
        tr_sh = tr_idx.copy()
        rng.shuffle(tr_sh)
        m_all = S.make_model().fit(X[tr_sh], y[tr_sh])
        p_A = m_all.predict_proba(X[te])[:, 1]
        ece_A = S.ece(y[te], p_A)
        # row E - the oracle Platt bound, using the held-out labels
        p_E = platt(p_A, y[te], p_A)
        ece_E = S.ece(y[te], p_E)
        # the calibration split - both sources of arbitrariness at once
        fit_i, cal_i = joint_split(yr, tr_idx, n_cal, rng)
        m_fit = S.make_model().fit(X[fit_i], y[fit_i])
        p_cal = m_fit.predict_proba(X[cal_i])[:, 1]
        p_tef = m_fit.predict_proba(X[te])[:, 1]
        p_B = platt(p_cal, y[cal_i], p_tef)
        p_C = isotonic(p_cal, y[cal_i], p_tef)
        p_D = prior_shift(p_A, pi_tr, pi_te)
        den = ece_A - ece_E
        row = {
            "dataset": name,
            "rep": r_i,
            "n_fit": len(fit_i),
            "n_cal": len(cal_i),
            "auroc_A": float(roc_auc_score(y[te], p_A)),
            "ece_A": ece_A,
            "ece_E": ece_E,
            "ece_Ap": S.ece(y[te], p_tef),
            "ece_B": S.ece(y[te], p_B),
            "ece_C": S.ece(y[te], p_C),
            "ece_D": S.ece(y[te], p_D),
        }
        for k in ("B", "C", "D"):
            row["rec_%s" % k] = (
                100.0 * (ece_A - row["ece_%s" % k]) / den if den != 0 else float("nan")
            )
        for a in ALPHAS:
            c = conformal_eval(p_cal, y[cal_i], p_tef, y[te], a)
            t = "conf%d" % int(round((1 - a) * 100))
            for kk in ("marginal", "pos", "neg", "empty"):
                row["%s_%s" % (t, kk)] = c[kk]
        # the best deployable method of this repeat (among B and C), and the best overall
        _dep = {"B": row["ece_B"], "C": row["ece_C"]}
        row["best_deployable"] = min(_dep, key=_dep.get)
        _all = {"B": row["ece_B"], "C": row["ece_C"], "D": row["ece_D"]}
        row["best_any"] = min(_all, key=_all.get)
        append_row(row)
        if (r_i + 1) % 10 == 0 or r_i == 0:
            progress(
                "%s %d/%d done (ece_B %.4f, conf90 %.4f)"
                % (name, r_i + 1, reps, row["ece_B"], row["conf90_marginal"])
            )
    log("  repeats finished")
    log("")


def ref_values():
    """Read the values the §10 and §11 tables in the text actually use.

    The 'current implementation' row of tiebreak_sensitivity.csv was used as
    the reference at first, but that script fits its own model, so its
    numbers differ from the tables (the second reading note of §9.6). Two
    reference values would make the report and this summary quote different
    numbers, so they are taken from the file the text reads.
    """
    rp = os.path.join(RES, "recalibration_results.csv")
    cp = os.path.join(RES, "conformal_prediction.csv")
    if not (os.path.exists(rp) and os.path.exists(cp)):
        return None
    rec = pd.read_csv(rp)
    conf = pd.read_csv(cp)

    def rr(d, pref):
        g = rec[rec.dataset.str.startswith(d)]
        return g[g.method.str.startswith(pref)].iloc[0]

    def rc(d, pref):
        a, e, x = rr(d, "A."), rr(d, "E."), rr(d, pref)
        return (a.ECE - x.ECE) / (a.ECE - e.ECE) * 100.0

    def cf(d, al):
        q = conf[(conf.dataset == d) & ((conf.alpha - al).abs() < 1e-9)]
        return float(q.marginal_coverage_temporal.iloc[0])

    out = {}
    for d, _fn in S.DATASETS:
        out[d] = {
            "ece_A": float(rr(d, "A.").ECE),
            "ece_Ap": float(rr(d, "A'.").ECE),
            "ece_B": float(rr(d, "B.").ECE),
            "ece_C": float(rr(d, "C.").ECE),
            "ece_D": float(rr(d, "D.").ECE),
            "ece_E": float(rr(d, "E.").ECE),
            "rec_B": rc(d, "B."),
            "rec_C": rc(d, "C."),
            "rec_D": rc(d, "D."),
            "conf90_marginal": cf(d, 0.1),
            "conf80_marginal": cf(d, 0.2),
            "auroc_A": float(rr(d, "A.").AUROC),
        }
    return out


def judge(reps, ref):
    if not os.path.exists(OUT):
        log("no repeat was computed - stopping.")
        return
    d = pd.read_csv(OUT)
    QTY = [
        ("ece_A", "A no recalibration ECE"),
        ("ece_Ap", "A' calibration set held out ECE"),
        ("ece_B", "B Platt ECE"),
        ("ece_C", "C Isotonic ECE"),
        ("ece_D", "D prior-shift ECE"),
        ("ece_E", "E oracle bound ECE"),
        ("rec_B", "B recovery (%)"),
        ("rec_C", "C recovery (%)"),
        ("rec_D", "D recovery (%)"),
        ("conf90_marginal", "conformal 90 coverage"),
        ("conf80_marginal", "conformal 80 coverage"),
        ("conf90_empty", "conformal 90 empty-set rate"),
        ("auroc_A", "A AUROC"),
    ]
    for ds, g in d.groupby("dataset", sort=False):
        log("=" * 124)
        log("%s   %d repeats - the mean becomes the new point estimate" % (ds, len(g)))
        log("=" * 124)
        log(
            "%-26s %10s %10s %10s %-20s %12s"
            % (
                "quantity",
                "mean",
                "SD",
                "SE",
                "2.5-97.5 percentile",
                "distance from the current value",
            )
        )
        log("-" * 124)
        for col, lab in QTY:
            if col not in g.columns:
                continue
            v = g[col].dropna()
            if not len(v):
                continue
            m, sd = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
            se = sd / np.sqrt(len(v)) if len(v) else float("nan")
            lo, hi = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            cur, dist = "—", "—"
            if ref is not None and ds in ref and col in ref[ds]:
                cur = float(ref[ds][col])
                # an SD of effectively 0 makes the SD unit meaningless.
                dist = "%+.1f SD" % ((cur - m) / sd) if sd > 1e-9 else "Δ%+.4f" % (cur - m)
                if not (float(v.min()) <= cur <= float(v.max())):
                    dist += " *outside*"
            log("%-26s %10.4f %10.4f %10.4f [%8.4f, %8.4f] %12s" % (lab, m, sd, se, lo, hi, dist))
        log("")
        # do the conclusions hold in every repeat?
        n = len(g)
        c1 = int((g.conf90_marginal < 0.90).sum())
        c2 = int((g.rec_B < 100).sum())
        log("  checking the conclusions (over %d repeats)" % n)
        log("    C1 conformal 90%% coverage below nominal: %d/%d" % (c1, n))
        log("    C2 recovery of Platt inside the training set under 100%%: %d/%d" % (c2, n))
        _bd = g.best_deployable.value_counts()
        _ba = g.best_any.value_counts()
        log(
            "    best deployable (B or C): %s"
            % ", ".join("%s %d times" % (k, int(vv)) for k, vv in _bd.items())
        )
        log(
            "    best of B, C and D: %s"
            % ", ".join("%s %d times" % (k, int(vv)) for k, vv in _ba.items())
        )
        log("")
    # C3 - do the two datasets have different best methods?
    log("=" * 124)
    log("verdict")
    log("=" * 124)
    log("[how to read] The mean does not depend on the arbitrary choice. **Replacing")
    log(
        "              the numbers in the tables with this mean and percentile range removes the 'arbitrary' of limitation 12.**"
    )
    log(
        "              The conclusion checks have to hold in every repeat before 'the conclusions hold' can be written."
    )
    log("")
    dsl = list(d.dataset.unique())
    if len(dsl) == 2:
        a, b = dsl
        ga, gb = d[d.dataset == a], d[d.dataset == b]
        same = 0
        nn = min(len(ga), len(gb))
        for i in range(nn):
            if ga.sort_values("rep").best_any.iloc[i] == gb.sort_values("rep").best_any.iloc[i]:
                same += 1
        log("  C3 repeats where the two datasets share a best method: %d/%d" % (same, nn))
        if same == 0:
            log("     -> **they differ in every repeat. The 'no single recommendation' of §10")
            log("       is not an artefact of the arbitrary choice.**")
        elif same == nn:
            log("     -> **they agree in every repeat. The wording of §10 has to change.**")
        else:
            log(
                "     -> **it depends on the repeat (%d/%d). The wording of §10 has to carry that proportion.**"
                % (same, nn)
            )
    log("")
    for ds, g in d.groupby("dataset", sort=False):
        log(
            "  %s - the form for the text: B recovery %.1f%% [%.1f, %.1f], "
            "conformal 90 coverage %.4f [%.4f, %.4f]"
            % (
                ds,
                g.rec_B.mean(),
                np.percentile(g.rec_B, 2.5),
                np.percentile(g.rec_B, 97.5),
                g.conf90_marginal.mean(),
                np.percentile(g.conf90_marginal, 2.5),
                np.percentile(g.conf90_marginal, 97.5),
            )
        )
    log("")
    log("saved: %s" % OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--judge-only", action="store_true")
    a = ap.parse_args()
    if a.fresh and os.path.exists(OUT):
        os.remove(OUT)
    log("Removing the arbitrariness from the point estimates of §10 and §11 - limitation 12")
    log(
        "Boundary ties, fitting-set row order and whole-training row order are randomised **together**"
    )
    log("and the mean becomes the new point estimate. %d repeats, seed %d" % (a.reps, S.SEED))
    log("")
    ref = ref_values()
    done = done_set()
    if done and not a.judge_only:
        log(
            "%d repeats already done are skipped (resuming). Use --fresh to start over." % len(done)
        )
        log("")
    if not a.judge_only:
        progress("starting (%d repeats, %d already done)" % (a.reps, len(done)))
        for name, fn in S.DATASETS:
            run(name, fn, a.reps, done)
    judge(a.reps, ref)
    log.save(Path(RES) / "tiebreak_averaged_summary.txt")


if __name__ == "__main__":
    main()
