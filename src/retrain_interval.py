"""How often does the model have to be refitted - a dose-response on the interval.

Why this is needed
------------------
§34 showed that refitting and recalibrating every year improves calibration
significantly. Two things follow immediately.

  (1) The referee: is that improvement an accident of one particular
      schedule (yearly)?
  (2) The practitioner: then how often does it have to be done?

One experiment answers both. Refitting intervals of 1, 2, 3 and 5 years and
'never' (the fixed model) are laid out and the calibration error is read
against the interval. A dose-response rather than a single contrast makes
the conclusion of §34 much stronger.

Why the power does not drop
---------------------------
A longer interval does not change the evaluation set. At an interval of two
years the model predicts while up to one year stale, and the compounds
evaluated are the whole held-out set, the same throughout. So every interval
is compared on the same compounds, pairwise. (The first judgement was that a
longer interval would widen the intervals beyond use; that was wrong, and
came from imagining a design where the evaluation set shrinks. 2026-10-20)

Design
------
For an interval k the refits happen at CUTOFF, CUTOFF+k, CUTOFF+2k, ..., and
a compound approved in year Y is predicted by the model built at the most
recent refit at or before Y. That model's training window is every compound
approved before that point. The model is therefore 0 to k-1 years stale, and
the mean staleness is reported with it - staleness, not the interval, is the
real explanatory variable.

Each arm comes with and without recalibration. Recalibration is P2 of §34:
at each refit, Platt is fitted again on the most recent 25% of the window.

Standard errors decide the verdict
----------------------------------
The ECE difference between interval k and interval 1 is bootstrapped on the
same compounds. A monotone set of point estimates is not enough to claim a
trend - the interval between 1 and 5 years has to exclude 0 before 'a longer
interval is worse' can be written.

Usage
-----
    python src/retrain_interval.py
    python src/retrain_interval.py --intervals 1,2,3,5
    python src/retrain_interval.py --judge-only

Output
------
    results/retrain_interval.csv
    results/retrain_interval_pred.csv
    results/retrain_interval_summary.txt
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

OUT = os.path.join(RES, "retrain_interval.csv")
PRED = os.path.join(RES, "retrain_interval_pred.csv")
DELTA = os.path.join(RES, "retrain_interval_delta.csv")
PROG = os.path.join(RES, "retrain_interval_progress.txt")
CALIB_FRAC = 0.25
N_BOOT = 2000
MIN_FIT = 100


def progress(m):
    with open(PROG, "a", encoding="utf-8") as f:
        f.write("%s  %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), m))


def logit(p):
    p = np.asarray(p, dtype=float)
    return np.log(np.clip(p, S.EPS, 1 - S.EPS) / np.clip(1 - p, S.EPS, 1 - S.EPS))


def platt(p_cal, y_cal, p_te):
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


def fit_at(X, y, yr, T, recal):
    """A predictor fitted on the compounds with approval_year < T; with recal, Platt inside the window too."""
    tr = np.where(yr < T)[0]
    if len(tr) < MIN_FIT or len(np.unique(y[tr])) < 2:
        return None
    if not recal:
        m = S.make_model().fit(X[tr], y[tr])
        return lambda idx: m.predict_proba(X[idx])[:, 1]
    srt = tr[np.lexsort((tr, yr[tr]))]
    n_cal = int(len(srt) * CALIB_FRAC)
    fit_i, cal_i = srt[:-n_cal], srt[-n_cal:]
    if len(fit_i) < MIN_FIT or len(np.unique(y[cal_i])) < 2:
        m = S.make_model().fit(X[tr], y[tr])
        return lambda idx: m.predict_proba(X[idx])[:, 1]
    m = S.make_model().fit(X[fit_i], y[fit_i])
    p_cal = m.predict_proba(X[cal_i])[:, 1]
    return lambda idx: platt(p_cal, y[cal_i], m.predict_proba(X[idx])[:, 1])


def run_interval(X, y, yr, years, k, recal):
    """Interval k. Returns (predictions, indices, years stale, number of refits)."""
    refits = list(range(S.CUTOFF, max(years) + 1, k)) if k > 0 else [S.CUTOFF]
    cache, ps, idxs, age, used = {}, [], [], [], 0
    for T in years:
        r = max([t for t in refits if t <= T], default=S.CUTOFF)
        if r not in cache:
            cache[r] = fit_at(X, y, yr, r, recal)
            if cache[r] is not None:
                used += 1
        f = cache[r]
        te = np.where(yr == T)[0]
        if f is None or len(te) == 0:
            continue
        ps.append(f(te))
        idxs.append(te)
        age.append(np.full(len(te), T - r, dtype=float))
    if not ps:
        return np.array([]), np.array([], dtype=int), np.array([]), used
    return (np.concatenate(ps), np.concatenate(idxs), np.concatenate(age), used)


def paired_delta(y, p_new, p_old, seed=S.SEED):
    r = np.random.default_rng(seed)
    y = np.asarray(y)
    n = len(y)
    v = []
    for _ in range(N_BOOT):
        i = r.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        v.append(S.ece(y[i], p_new[i]) - S.ece(y[i], p_old[i]))
    if not v:
        return float("nan"), float("nan"), float("nan")
    a = np.sort(np.array(v))
    return (float(a.mean()), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))


def run(name, fn, ks):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values
    tr_m, te_m = S.temporal_masks(df)
    post = np.where(te_m)[0]
    years = sorted(set(int(v) for v in yr[post]))

    log("=" * 122)
    log(
        "%s   %d evaluation years (%d-%d), %d compounds evaluated - the same set at every interval"
        % (name, len(years), years[0], years[-1], len(post))
    )
    log("=" * 122)
    log(
        "%-16s %-7s %7s %8s %8s %8s %9s %9s"
        % (
            "interval",
            "recal",
            "refits",
            "mean staleness",
            "ECE",
            "AUROC",
            "calib slope",
            "mean pred",
        )
    )
    log("-" * 122)

    rows, preds = [], {}
    for recal in (False, True):
        for k in ks:
            p, idx, age, used = run_interval(X, y, yr, years, k, recal)
            if len(idx) == 0:
                continue
            tag = ("every %d years" % k) if k > 0 else "never (fixed)"
            m = metrics(y[idx], p)
            log(
                "%-16s %-7s %7d %8.2f %8.4f %8.4f %9.4f %9.4f"
                % (
                    tag,
                    "yes" if recal else "no",
                    used,
                    float(age.mean()),
                    m["ece"],
                    m["auroc"],
                    m["slope"],
                    m["mean_pred"],
                )
            )
            rows.append(
                dict(
                    dataset=name,
                    interval=k,
                    recal=recal,
                    n_refit=used,
                    mean_age=float(age.mean()),
                    max_age=float(age.max()),
                    **m
                )
            )
            preds[(k, recal)] = (idx, p)
            progress("%s k=%d recal=%s done" % (name, k, recal))
        log("-" * 122)
    # the predictions are stored - the paired comparison is made on the same compounds
    base_idx = preds[(ks[0], False)][0]
    d = {"dataset": name, "idx": base_idx, "year": yr[base_idx], "y": y[base_idx]}
    for (k, rc), (idx, p) in preds.items():
        assert np.array_equal(idx, base_idx), "the compounds evaluated at interval %d differ" % k
        d["p_k%d_%s" % (k, "recal" if rc else "raw")] = p
    pd.DataFrame(d).to_csv(PRED, mode="a", header=not os.path.exists(PRED), index=False)
    log("")
    return rows


def judge(ks):
    if not os.path.exists(OUT):
        log("nothing was computed - stopping.")
        return
    d = pd.read_csv(OUT)
    pr = pd.read_csv(PRED)
    drows = []
    log("=" * 122)
    log("verdict - paired dECE against an interval of one year")
    log("=" * 122)
    log("[how to read] A monotone set of point estimates is not a trend. The difference")
    log(
        "              between one year and the longest interval has to exclude 0 before 'a longer interval is worse' is written."
    )
    log("")
    for ds in d.dataset.unique():
        q = pr[pr.dataset == ds]
        g = d[d.dataset == ds]
        for rc in (True, False):
            sfx = "recal" if rc else "raw"
            b = "p_k%d_%s" % (ks[0], sfx)
            if b not in q.columns:
                continue
            log("  %s - recalibration %s" % (ds, "on" if rc else "off"))
            log("    %-16s %9s %-22s %s" % ("interval", "ΔECE", "95% CI", "verdict"))
            res = {}
            for k in ks[1:]:
                c = "p_k%d_%s" % (k, sfx)
                if c not in q.columns:
                    continue
                m, lo, hi = paired_delta(q.y.values, q[c].values, q[b].values)
                res[k] = (m, lo, hi)
                # written to CSV so the report does not have to parse prose.
                _a = g[(g.interval == k) & (g.recal == rc)]
                drows.append(
                    dict(
                        dataset=ds,
                        interval=k,
                        recal=rc,
                        base_interval=ks[0],
                        delta=m,
                        delta_lo=lo,
                        delta_hi=hi,
                        ece=(float(_a.ece.iloc[0]) if len(_a) else float("nan")),
                        mean_age=(float(_a.mean_age.iloc[0]) if len(_a) else float("nan")),
                        n_refit=(int(_a.n_refit.iloc[0]) if len(_a) else 0),
                        verdict=(
                            "significantly worse than one year"
                            if lo > 0
                            else (
                                "significantly better than one year"
                                if hi < 0
                                else "not distinguishable from one year"
                            )
                        ),
                    )
                )
                log(
                    "    %-16s %+9.4f [%+.4f, %+.4f] %s"
                    % (
                        ("every %d years" % k) if k > 0 else "never (fixed)",
                        m,
                        lo,
                        hi,
                        (
                            "**significantly worse than one year**"
                            if lo > 0
                            else (
                                "significantly better than one year"
                                if hi < 0
                                else "not distinguishable from one year"
                            )
                        ),
                    )
                )
            _long = [k for k in ks[1:] if k > 0]
            if _long and max(_long) in res:
                m, lo, hi = res[max(_long)]
                log(
                    "    -> difference between the longest interval (%d years) and one year: %s"
                    % (
                        max(_long),
                        (
                            "significant - a longer interval is worse"
                            if lo > 0
                            else (
                                "not significant - **up to %d years is not distinguishable from one**"
                                % max(_long)
                            )
                        ),
                    )
                )
            if 0 in res:
                m, lo, hi = res[0]
                log(
                    "    -> difference between the fixed model and one year: %s (%+.4f [%+.4f, %+.4f])"
                    % ("significant" if lo > 0 else "not significant", m, lo, hi)
                )
            log("")
    # ---- reproducing §34: k=1 has to equal P1 and P2 of §34, and k=0 equal P0
    _p = os.path.join(RES, "prequential_retraining.csv")
    if os.path.exists(_p):
        pq = pd.read_csv(_p)
        log("=" * 122)
        log("reproducing §34 (k=1 is P1 and P2, k=0 (fixed) is the same procedure as P0)")
        log("=" * 122)
        worst = 0.0
        for ds in d.dataset.unique():
            for k, rc, arm in ((ks[0], False, "P1."), (ks[0], True, "P2."), (0, False, "P0.")):
                a9 = d[(d.dataset == ds) & (d.interval == k) & (d.recal == rc)]
                b9 = pq[(pq.dataset == ds) & pq.arm.str.startswith(arm)]
                if not (len(a9) and len(b9)):
                    continue
                dif = abs(float(a9.ece.iloc[0]) - float(b9.ece.iloc[0]))
                worst = max(worst, dif)
                log(
                    "  %s %-4s k=%d recal=%-5s  §34 %.6f  here %.6f  difference %.2e"
                    % (ds, arm, k, str(rc), float(b9.ece.iloc[0]), float(a9.ece.iloc[0]), dif)
                )
        log(
            "  largest difference %.2e - %s"
            % (
                worst,
                (
                    "same"
                    if worst < 1e-9
                    else (
                        "same at the reported precision (floating-point level)"
                        if worst < 1e-4
                        else "**differs. The two scripts have drifted apart**"
                    )
                ),
            )
        )
        log("")
    log("=" * 122)
    log("summary")
    log("=" * 122)
    for ds in d.dataset.unique():
        g = d[(d.dataset == ds)]
        gr = g[g.recal]
        if not len(gr):
            continue
        _o = gr.sort_values("mean_age")
        log(
            "  %s (with recalibration) - ECE %s at a mean staleness of %s"
            % (
                ds,
                " → ".join("%.2f" % v for v in _o.mean_age),
                " → ".join("%.4f" % v for v in _o.ece),
            )
        )
    log("")
    if drows:
        pd.DataFrame(drows).to_csv(DELTA, index=False)
        log("saved: %s" % DELTA)
    log("saved: %s" % OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--intervals",
        default="1,2,3,5,0",
        help="refitting interval in years. 0 means never (the fixed model)",
    )
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--judge-only", action="store_true")
    a = ap.parse_args()
    ks = [int(v) for v in a.intervals.split(",")]
    if a.fresh:
        for p in (OUT, PRED):
            if os.path.exists(p):
                os.remove(p)
    log("How often does the model have to be refitted - a dose-response on the interval")
    log(
        "intervals %s / the evaluation set is the same at every interval. Seed %d"
        % (", ".join(("%d years" % k) if k else "fixed" for k in ks), S.SEED)
    )
    log("")
    if not a.judge_only:
        if os.path.exists(OUT):
            log(
                "Existing results are deleted and recomputed (a changed set of intervals must not be mixed in)."
            )
            for p in (OUT, PRED):
                if os.path.exists(p):
                    os.remove(p)
            log("")
        rows = []
        for name, fn in S.DATASETS:
            rows += run(name, fn, ks)
        pd.DataFrame(rows).to_csv(OUT, index=False)
    judge(ks)
    log.save(Path(RES) / "retrain_interval_summary.txt")


if __name__ == "__main__":
    main()
