"""Does refitting every year bring calibration back - a deployment simulation.

Why this was missing
--------------------
The paper tries a number of prescriptions and all or nearly all of them
fail - post-hoc recalibration (§10), prior estimation (§10.2, §10.3),
recency weighting (§20), the applicability filter (§21), class weighting
(§23) and covariate-shift weighting (§30). What is missing is the first
thing anyone does in practice: when a new drug is approved and labelled, put
it in the training set and rebuild the model. If a referee asks whether
refitting every year would not simply solve this, the manuscript has no
answer.

Design - prequential evaluation
-------------------------------
For each evaluation year T,

    train    = every compound with approval_year < T (growing each year)
    evaluate = the compounds with approval_year = T

and the predictions of every year are pooled and scored once. Pooling is
necessary because a year holds only a dozen or so compounds and a per-year
ECE is unusable. The pooled evaluation set is the same set as the held-out
set of §4-§10 (approved from 2010), so it pairs directly with the fixed model.

Four arms
---------
    P0  the fixed model (fitted once on everything before 2010) - the
        existing setting of this paper
    P1  refit every year
    P2  refit every year plus Platt recalibration inside the window each
        year (the most recent 25% of the window calibrates - the method of
        B in §10)
    C   the same procedure after shuffling the years (an exchangeable
        baseline, R repeats)

P1 and P2 against P0 are comparisons on the same compounds, so the dECE
interval comes from a paired bootstrap. The verdict never rests on point
estimates alone.

What has to be stated honestly
------------------------------
P1 and P2 are optimistic, because they assume the hepatotoxicity and
cardiotoxicity labels were settled at approval. In reality labels accumulate
over time (§12, label maturity). So a result of 'it recovers' is an upper
bound, and a result of 'it does not' means reality is worse still.

Usage
-----
    python src/prequential_retraining.py            # 10 control repeats
    python src/prequential_retraining.py --reps 20
    python src/prequential_retraining.py --fresh
    python src/prequential_retraining.py --judge-only

A model is fitted per year, so the number of fits is (years x 2) + (years x R).
Each repeat is saved as it finishes, so an interrupted run continues.

Output
------
    results/prequential_retraining.csv
    results/prequential_retraining_pred.csv
    results/prequential_retraining_summary.txt
    results/prequential_retraining_progress.txt
"""

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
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

OUT = os.path.join(RES, "prequential_retraining.csv")
PRED = os.path.join(RES, "prequential_retraining_pred.csv")
DELTA = os.path.join(RES, "prequential_retraining_delta.csv")
PROG = os.path.join(RES, "prequential_retraining_progress.txt")
CALIB_FRAC = 0.25
N_BOOT = 2000
MIN_FIT = 100  # a year whose training window is smaller than this is skipped


def progress(m):
    with open(PROG, "a", encoding="utf-8") as f:
        f.write("%s  %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), m))


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), S.EPS, 1 - S.EPS)
    return np.log(p / (1 - p))


def platt(p_cal, y_cal, p_te):
    """The implementation of B in §10."""
    if len(np.unique(y_cal)) < 2:
        return np.asarray(p_te, dtype=float)
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(logit(p_cal).reshape(-1, 1), np.asarray(y_cal))
    return lr.predict_proba(logit(p_te).reshape(-1, 1))[:, 1]


def metrics(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    out = {
        "ece": S.ece(y, p),
        "mean_pred": float(p.mean()),
        "obs_rate": float(y.mean()),
        "n": int(len(y)),
    }
    out["auroc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    try:
        out["slope"] = S.calib_slope(y, p)
    except Exception:
        out["slope"] = float("nan")
    return out


def prequential(X, y, yr, years, recal):
    """Expanding-window predictions by year; with recal=True, Platt is refitted inside the window.

    Returns: (predictions, the indices of those compounds, the window size per year)
    """
    ps, idxs, sizes = [], [], []
    for T in years:
        te = np.where(yr == T)[0]
        tr = np.where(yr < T)[0]
        if len(te) == 0 or len(tr) < MIN_FIT or len(np.unique(y[tr])) < 2:
            continue
        if not recal:
            m = S.make_model().fit(X[tr], y[tr])
            p = m.predict_proba(X[te])[:, 1]
        else:
            srt = tr[np.lexsort((tr, yr[tr]))]
            n_cal = int(len(srt) * CALIB_FRAC)
            fit_i, cal_i = srt[:-n_cal], srt[-n_cal:]
            if len(fit_i) < MIN_FIT or len(np.unique(y[cal_i])) < 2:
                m = S.make_model().fit(X[tr], y[tr])
                p = m.predict_proba(X[te])[:, 1]
            else:
                m = S.make_model().fit(X[fit_i], y[fit_i])
                p = platt(m.predict_proba(X[cal_i])[:, 1], y[cal_i], m.predict_proba(X[te])[:, 1])
        ps.append(p)
        idxs.append(te)
        sizes.append((int(T), len(tr), len(te)))
    if not ps:
        return np.array([]), np.array([], dtype=int), sizes
    return np.concatenate(ps), np.concatenate(idxs), sizes


def pick_ctrl(g, arm):
    """Pick the control that matches the arm's recalibration. Prevalence matching takes priority."""
    rc = arm.startswith("P2")
    order = ["C2r.", "C1r."] if rc else ["C2.", "C1."]
    for pre in order:
        q = g[g.arm.str.startswith(pre)]
        if len(q):
            return q
    return g.iloc[0:0]


def paired_delta(y, p_new, p_old, n_boot=N_BOOT, seed=S.SEED):
    """dECE = new - old on the same compounds. Negative is an improvement."""
    r = np.random.default_rng(seed)
    y = np.asarray(y)
    n = len(y)
    v = []
    for _ in range(n_boot):
        i = r.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        v.append(S.ece(y[i], p_new[i]) - S.ece(y[i], p_old[i]))
    if not v:
        return float("nan"), float("nan"), float("nan")
    a = np.sort(np.array(v))
    return (float(a.mean()), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))


def append_row(row):
    pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)


def done_set():
    if not os.path.exists(OUT):
        return set()
    d = pd.read_csv(OUT)
    return set(zip(d.dataset, d.arm, d.rep.astype(int)))


def run(name, fn, reps, done):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values
    tr_m, te_m = S.temporal_masks(df)
    pre, post = np.where(tr_m)[0], np.where(te_m)[0]
    years = sorted(set(int(v) for v in yr[post]))

    log("=" * 118)
    log(
        "%s   %d before 2010 / %d after   %d evaluation years (%d-%d)"
        % (name, len(pre), len(post), len(years), years[0], years[-1])
    )
    log("=" * 118)

    # ---- P1, P2 and P0 - deterministic, so one rep 0
    if (name, "P1. refit each year", 0) not in done:
        p1, i1, sizes = prequential(X, y, yr, years, recal=False)
        p2, i2, _ = prequential(X, y, yr, years, recal=True)
        assert np.array_equal(i1, i2), "P1 and P2 evaluate different compounds"
        m0 = S.make_model().fit(X[pre], y[pre])
        p0 = m0.predict_proba(X[i1])[:, 1]
        ys = y[i1]
        log(
            "  training window by year - %s"
            % ", ".join("%d: train %d evaluate %d" % s for s in sizes[:4])
        )
        log("    ... last %d: train %d evaluate %d" % sizes[-1] if sizes else "")
        log(
            "  %d compounds evaluated (of the %d held out - a year whose window holds "
            "fewer than %d is skipped)" % (len(ys), len(post), MIN_FIT)
        )
        for arm, p in (
            ("P0. fixed model", p0),
            ("P1. refit each year", p1),
            ("P2. refit and recalibrate", p2),
        ):
            r = metrics(ys, p)
            append_row(dict(dataset=name, arm=arm, rep=0, n_years=len(sizes), **r))
        pd.DataFrame(
            dict(
                dataset=name,
                idx=i1,
                year=yr[i1],
                y=ys,
                p_fixed=p0,
                p_retrain=p1,
                p_retrain_recal=p2,
            )
        ).to_csv(PRED, mode="a", header=not os.path.exists(PRED), index=False)
        progress("%s P0, P1 and P2 done" % name)

    # ---- C - the exchangeable baseline with the years shuffled
    for i in range(reps):
        if (name, "C1. year randomised", i) in done and (
            name,
            "C1r. year randomised + recalibrated",
            i,
        ) in done:
            continue
        rng = np.random.default_rng(S.SEED + 11000 + i)
        yr_s = yr.copy()
        rng.shuffle(yr_s)
        yrs_s = sorted(set(int(v) for v in yr_s[yr_s >= S.CUTOFF]))
        # The recalibration is matched. At first the control ran with recal=False
        # only, so P2 (with recalibration) was compared against a control without
        # it. That comparison cannot separate whether P2 beats the exchangeable
        # baseline because of the recalibration or because of the time axis (fixed 2026-10-20).
        rate = float(y[post].mean())
        for tag, rc in (("", False), ("r", True)):
            pc, ic, _ = prequential(X, y, yr_s, yrs_s, recal=rc)
            if len(ic) == 0:
                continue
            append_row(
                dict(
                    dataset=name,
                    arm="C1%s. year randomised%s" % (tag, " + recalibrated" if rc else ""),
                    rep=i,
                    n_years=len(yrs_s),
                    **metrics(y[ic], pc)
                )
            )
            pos = {v: k for k, v in enumerate(ic)}
            keep = S.subsample_to_rate(y, ic, rate, rng)
            if len(keep) >= 40 and len(np.unique(y[keep])) > 1:
                sel = np.array([pos[v] for v in keep])
                append_row(
                    dict(
                        dataset=name,
                        arm="C2%s. year randomised + positive rate matched%s"
                        % (tag, " + recalibrated" if rc else ""),
                        rep=i,
                        n_years=len(yrs_s),
                        **metrics(y[keep], pc[sel])
                    )
                )
        if (i + 1) % 5 == 0 or i == 0:
            progress("%s control %d/%d" % (name, i + 1, reps))
    log("  %d control repeats done" % reps)
    log("")


def judge():
    if not os.path.exists(OUT):
        log("nothing was computed - stopping.")
        return
    d = pd.read_csv(OUT)
    pr = pd.read_csv(PRED) if os.path.exists(PRED) else None
    drows = []

    for ds in d.dataset.unique():
        g = d[d.dataset == ds]
        log("=" * 118)
        log("%s" % ds)
        log("=" * 118)
        log(
            "%-20s %6s %8s %10s %8s %8s %9s %9s"
            % ("arm", "n", "ECE", "ECE SD", "AUROC", "slope", "mean pred", "observed rate")
        )
        log("-" * 118)
        for arm in (
            "P0. fixed model",
            "P1. refit each year",
            "P2. refit and recalibrate",
            "C1. year randomised",
            "C2. year randomised + positive rate matched",
            "C1r. year randomised + recalibrated",
            "C2r. year randomised + positive rate matched + recalibrated",
        ):
            a = g[g.arm == arm]
            if not len(a):
                continue
            sd = float(a.ece.std(ddof=1)) if len(a) > 1 else float("nan")
            log(
                "%-20s %6d %8.4f %10s %8.4f %8.4f %9.4f %9.4f"
                % (
                    arm,
                    int(a.n.mean()),
                    float(a.ece.mean()),
                    ("%.4f (%d repeats)" % (sd, len(a))) if len(a) > 1 else "—",
                    float(a.auroc.mean()),
                    float(a.slope.mean()),
                    float(a.mean_pred.mean()),
                    float(a.obs_rate.mean()),
                )
            )
        log("")

        if pr is None or not (pr.dataset == ds).any():
            continue
        q = pr[pr.dataset == ds]
        for arm, col in (
            ("P1. refit each year", "p_retrain"),
            ("P2. refit and recalibrate", "p_retrain_recal"),
        ):
            m, lo, hi = paired_delta(q.y.values, q[col].values, q.p_fixed.values)
            # written to CSV so the report does not have to parse prose (2026-10-20).
            _c = pick_ctrl(g, arm)
            drows.append(
                dict(
                    dataset=ds,
                    arm=arm,
                    delta=m,
                    delta_lo=lo,
                    delta_hi=hi,
                    verdict=(
                        "the improvement is significant"
                        if hi < 0
                        else "significantly worse instead" if lo > 0 else "no improvement detected"
                    ),
                    own_ece=float(g[g.arm == arm].ece.iloc[0]),
                    ctrl_arm=(str(_c.arm.iloc[0]) if len(_c) else ""),
                    ctrl_ece=(float(_c.ece.mean()) if len(_c) else float("nan")),
                    ctrl_sd=(float(_c.ece.std(ddof=1)) if len(_c) > 1 else float("nan")),
                    ctrl_reps=(len(_c) if len(_c) else 0),
                )
            )
            ctrl = pick_ctrl(g, arm)
            cm = float(ctrl.ece.mean()) if len(ctrl) else float("nan")
            own = float(g[g.arm == arm].ece.iloc[0])
            v = (
                "the improvement is significant"
                if hi < 0
                else "significantly worse instead" if lo > 0 else "no improvement detected"
            )
            log(
                "  %s against P0 - paired dECE %+.4f [%+.4f, %+.4f] -> %s"
                % (arm.split(". ")[1], m, lo, hi, v)
            )
            if cm == cm:
                log(
                    "      this arm's ECE %.4f against the exchangeable baseline %.4f (%s, ratio %.2f)"
                    % (
                        own,
                        cm,
                        str(ctrl.arm.iloc[0]).split(". ")[0],
                        own / cm if cm else float("nan"),
                    )
                )
        log("")

    # ---- verdict
    log("=" * 118)
    log("verdict")
    log("=" * 118)
    log("[how to read] P1 and P2 assume the labels were settled at approval, so they")
    log("              are **optimistic** (§12, label maturity). A result of 'no")
    log("              recovery' is therefore worse in reality, and 'recovery' is an upper bound.")
    log("")
    for ds in d.dataset.unique():
        g = d[d.dataset == ds]
        pr2 = pr[pr.dataset == ds] if pr is not None else None
        if pr2 is None or not len(pr2):
            continue
        best, bl, bh, bname = None, None, None, None
        for arm, col in (("P1", "p_retrain"), ("P2", "p_retrain_recal")):
            m, lo, hi = paired_delta(pr2.y.values, pr2[col].values, pr2.p_fixed.values)
            if best is None or m < best:
                best, bl, bh, bname = m, lo, hi, arm
        ctrl = pick_ctrl(g, "P2. refit and recalibrate" if bname == "P2" else "P1. refit each year")
        cm = float(ctrl.ece.mean()) if len(ctrl) else float("nan")
        csd = float(ctrl.ece.std(ddof=1)) if len(ctrl) > 1 else float("nan")
        own = float(
            g[
                g.arm == ("P1. refit each year" if bname == "P1" else "P2. refit and recalibrate")
            ].ece.iloc[0]
        )
        log(
            "  %s - the best arm is %s, dECE against the fixed model %+.4f [%+.4f, %+.4f]"
            % (ds, bname, best, bl, bh)
        )
        if bh < 0:
            log("      **refitting every year improves calibration significantly.**")
        elif bl > 0:
            log("      **refitting every year makes it significantly worse.**")
        else:
            log("      **no improvement detected - the interval includes 0.**")
        if cm == cm:
            _above = (own - cm) / csd if csd == csd and csd > 0 else float("nan")
            _d = own - cm
            log(
                "      %.4f %s than the exchangeable baseline (%s %.4f)"
                % (
                    abs(_d),
                    "higher" if _d > 0 else "lower",
                    str(ctrl.arm.iloc[0]).split(". ")[0],
                    cm,
                )
                + (
                    ""
                    if _above != _above
                    else " - %.1f times the control's standard deviation" % abs(_above)
                )
            )
        log("")
    if drows:
        pd.DataFrame(drows).to_csv(DELTA, index=False)
        log("saved: %s" % DELTA)
    log("saved: %s" % OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--judge-only", action="store_true")
    a = ap.parse_args()
    if a.fresh:
        for p in (OUT, PRED):
            if os.path.exists(p):
                os.remove(p)
    log("Does refitting every year bring calibration back - a deployment simulation")
    log(
        "Sequential prediction on an expanding window, pooled and scored once. %d control repeats, seed %d"
        % (a.reps, S.SEED)
    )
    log("")
    done = done_set()
    if done and not a.judge_only:
        log(
            "%d combinations already done are skipped (resuming). Use --fresh to start over."
            % len(done)
        )
        log("")
    if not a.judge_only:
        progress("starting (%d control repeats, %d already done)" % (a.reps, len(done)))
        for name, fn in S.DATASETS:
            run(name, fn, a.reps, done)
    judge()
    log.save(Path(RES) / "prequential_retraining_summary.txt")


if __name__ == "__main__":
    main()
