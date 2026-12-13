"""Recency weighting - does down-weighting older training molecules restore calibration?

Why this is needed
------------------
In §18 a DILIrank model trained on the 125 compounds approved from 2010
(AUROC 0.7290) beat one trained on the 640 from before 2010 (0.6476). Five
times less data from the same era beat five times more from the past. The
obvious follow-up is whether down-weighting the older molecules would do it.

§10 dealt with correcting the predictions afterwards (Platt, isotonic, the
prior-shift correction), and §10.2 showed that every attempt to estimate the
prevalence without the held-out labels fails (EM -17.4%). This section goes
the other way: it corrects during training.

Design
------
  [1] recency weighting : w_i = 0.5^((2010 - approval_year_i) / tau)
                          tau is the half-life in years. tau=inf is uniform
                          weighting, the setting of §8.
  [2] hard truncation   : train only on molecules from 2010-K onwards (a
                          K-year window), the simple alternative a
                          practitioner tries first.
  The held-out set is fixed in both cases to everything from 2010.

  The effective sample size n_eff = (sum w)^2 / sum w^2 is reported with
  them. Weighting is not free - concentrating on the recent end shrinks the
  real sample, and that trade has to be visible.

The important part: how tau is chosen
-------------------------------------
Sweeping and picking the best tau on the held-out set is leakage. So a
second arm is added.

  the honest protocol : pre-2010 is split in two again.
      inner training set = before 2000
      inner validation   = 2000-2009
    The tau* with the lowest ECE on the inner validation set is chosen,
    pre-2010 is refitted in full with that tau*, and it is evaluated on
    2010 onwards. It is a rule that can be applied without seeing the
    future, so it is deployable.

The limits of that protocol come first. The inner shift (the 1990s to the
2000s) is far smaller than the real one (pre-2010 to post-2010), and the
change in prevalence in particular is almost nil inside, against -0.3470 in
reality for DILIrank. So there is no guarantee that a tau* chosen inside
carries over to the real shift. If it does not, that is an answer too - the
same conclusion as the failure of the blind estimators in §10.2, confirmed
from the training side, and 'a shift over time cannot be fixed for free,
either by correcting afterwards or by weighting beforehand' becomes the
paper's honest conclusion.

Usage
-----
    python src/recency_weighting.py

Output
------
    results/recency_weighting.csv
    results/recency_weighting_summary.txt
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

TAUS = [None, 30.0, 20.0, 15.0, 10.0, 7.0, 5.0, 3.0]  # None = uniform weighting
WINDOWS = [30, 20, 15, 10, 5]  # hard truncation, K years
INNER_CUT = 2000  # the inner boundary of the honest protocol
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


def weights(years, tau, cut=S.CUTOFF):
    """Exponential weights with half-life tau. tau=None is uniform."""
    if tau is None:
        return np.ones(len(years), dtype=float)
    return 0.5 ** ((cut - np.asarray(years, dtype=float)) / float(tau))


def n_eff(w):
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / (w**2).sum())


def fit_predict(X, y, tr, te, w=None):
    m = S.make_model()
    if w is None:
        m.fit(X[tr], y[tr])
    else:
        m.fit(X[tr], y[tr], sample_weight=w)
    return m.predict_proba(X[te])[:, 1]


def boot_ece(y, p, n_boot=N_BOOT, seed=S.SEED):
    """ECE uncertainty from resampling the held-out set. The predictions are fixed, so there is no refitting."""
    r = np.random.default_rng(seed)
    n = len(y)
    v = []
    for _ in range(n_boot):
        i = r.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        v.append(S.ece(y[i], p[i]))
    if not v:
        return float("nan"), float("nan")
    v = np.sort(np.array(v))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def run(name, fn):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values
    tr_m, te_m = S.temporal_masks(df)
    pre = np.where(tr_m)[0]
    post = np.where(te_m)[0]
    y_post = y[post]

    log("=" * 104)
    log(
        "%s   train pre-2010 %d (%d-%d) / held out post-2010 %d"
        % (name, len(pre), yr[pre].min(), yr[pre].max(), len(post))
    )
    log("  The held-out set is the same in every setting. One fit per setting (deterministic).")
    log("=" * 104)
    log(
        "%-26s %8s %8s %8s %8s %8s %8s %8s %-18s"
        % (
            "setting",
            "train n",
            "eff n",
            "train rate",
            "gap",
            "AUROC",
            "ECE",
            "slope",
            "ECE 95% CI",
        )
    )
    log("-" * 110)

    rows = []

    def record(tag, kind, tau, tr_idx, w, note=""):
        p = fit_predict(X, y, tr_idx, post, w)
        m = metrics(y_post, p)
        lo, hi = boot_ece(y_post, p)
        ne = n_eff(w) if w is not None else float(len(tr_idx))
        wr = float(np.average(y[tr_idx], weights=w)) if w is not None else float(y[tr_idx].mean())
        log(
            "%-26s %8d %8.1f %8.4f %+8.4f %8.4f %8.4f %8.4f [%.4f, %.4f]"
            % (
                tag,
                len(tr_idx),
                ne,
                wr,
                wr - float(y_post.mean()),
                m["auroc"],
                m["ece"],
                m["slope"],
                lo,
                hi,
            )
        )
        rows.append(
            {
                "dataset": name,
                "kind": kind,
                "tag": tag,
                "tau": np.nan if tau is None else tau,
                "n_train": len(tr_idx),
                "n_eff": ne,
                "train_rate_weighted": wr,
                "n_test": len(post),
                "test_rate": float(y_post.mean()),
                "gap": wr - float(y_post.mean()),
                "ece_lo": lo,
                "ece_hi": hi,
                "note": note,
                **m,
            }
        )
        return m

    # --- [1] the recency weighting sweep --------------------------
    base = None
    for tau in TAUS:
        tag = "uniform weights (= §8)" if tau is None else "half-life %g years" % tau
        m = record(tag, "weight", tau, pre, weights(yr[pre], tau))
        if tau is None:
            base = m
    log("")

    # --- [2] hard truncation windows ------------------------------
    for K in WINDOWS:
        sel = pre[yr[pre] >= S.CUTOFF - K]
        if len(sel) < 60 or len(np.unique(y[sel])) < 2:
            log("%-26s too few (%d) - skipped" % ("last %d years only" % K, len(sel)))
            continue
        record("last %d years only" % K, "window", float(K), sel, None)
    log("")

    # --- [3] the honest protocol: tau* is chosen on the inner validation set ----
    inner_tr = pre[yr[pre] < INNER_CUT]
    inner_te = pre[yr[pre] >= INNER_CUT]
    log("the honest protocol - tau chosen without seeing the future")
    log(
        "  inner training %d (to %d) / inner validation %d (%d-2009)"
        % (len(inner_tr), INNER_CUT - 1, len(inner_te), yr[inner_te].min() if len(inner_te) else -1)
    )
    log(
        "  inner prevalence shift %+.4f  (the real shift is %+.4f - the inner one is far smaller)"
        % (
            float(y[inner_te].mean()) - float(y[inner_tr].mean()),
            float(y_post.mean()) - float(y[pre].mean()),
        )
    )
    log("")
    log("  %-22s %8s %8s %8s" % ("tau", "inner ECE", "inner AUROC", "inner eff n"))
    log("  " + "-" * 56)
    inner = []
    for tau in TAUS:
        w = weights(yr[inner_tr], tau, cut=INNER_CUT)
        p = fit_predict(X, y, inner_tr, inner_te, w)
        mm = metrics(y[inner_te], p)
        inner.append((tau, mm["ece"], mm["auroc"], n_eff(w)))
        log(
            "  %-22s %8.4f %8.4f %8.1f"
            % (
                "uniform" if tau is None else "half-life %g years" % tau,
                mm["ece"],
                mm["auroc"],
                n_eff(w),
            )
        )
        rows.append(
            {
                "dataset": name,
                "kind": "inner",
                "tag": "internal uniform" if tau is None else "internal half-life %g years" % tau,
                "tau": np.nan if tau is None else tau,
                "n_train": len(inner_tr),
                "n_eff": n_eff(w),
                "train_rate_weighted": float(np.average(y[inner_tr], weights=w)),
                "n_test": len(inner_te),
                "test_rate": float(y[inner_te].mean()),
                "ece_lo": np.nan,
                "ece_hi": np.nan,
                "note": "internal validation (for choosing tau)",
                **mm,
            }
        )
    best = min(inner, key=lambda t: t[1])
    tau_star = best[0]
    log("")
    log(
        "  chosen: tau* = %s  (lowest inner ECE at %.4f)"
        % ("uniform" if tau_star is None else "half-life %g years" % tau_star, best[1])
    )
    log("")
    sel_m = record(
        "honest selection tau*=%s" % ("uniform" if tau_star is None else "%g years" % tau_star),
        "honest",
        np.nan if tau_star is None else tau_star,
        pre,
        weights(yr[pre], tau_star),
        note="chosen on the internal validation set",
    )
    log("")
    return rows, base, sel_m


def main():
    argparse.ArgumentParser().parse_args()
    log("Recency weighting - can a shift over time be corrected during training?")
    log("seed %d, %d bootstrap draws. One fit per setting (deterministic)." % (S.SEED, N_BOOT))
    log("")
    rows, B, H = [], {}, {}
    for name, fn in S.DATASETS:
        rr, b, h = run(name, fn)
        rows += rr
        B[name], H[name] = b, h

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "recency_weighting.csv"), index=False, encoding="utf-8")

    log("=" * 104)
    log("verdict")
    log("=" * 104)
    log("[how to read] Two rows are enough - **uniform weighting (= §8)** against")
    log("              **the honestly selected tau***. The honest selection has to beat")
    log("              uniform on ECE to count as a deployable prescription. The sweep")
    log(
        "              minimum was chosen by looking at the held-out set, so it is an upper bound and must not be quoted as a prescription."
    )
    log("")
    for d in B:
        g = out[(out.dataset == d) & (out.kind == "weight")]
        bestsweep = g.loc[g.ece.idxmin()]
        log("  %s" % d)
        log("    uniform (= §8)           ECE %.4f  AUROC %.4f" % (B[d]["ece"], B[d]["auroc"]))
        _dd = H[d]["ece"] - B[d]["ece"]
        _pp = abs(_dd) / B[d]["ece"] * 100
        log(
            "    honest selection tau*    ECE %.4f  AUROC %.4f  -> %+.4f against uniform (%s %.1f%%)"
            % (H[d]["ece"], H[d]["auroc"], _dd, "worse by" if _dd > 0 else "better by", _pp)
        )
        log(
            "    (for reference) sweep minimum  ECE %.4f at %s - **an upper bound chosen on the held-out set**"
            % (bestsweep.ece, bestsweep.tag)
        )
        gw = out[(out.dataset == d) & (out.kind == "window")]
        if len(gw):
            bw = gw.loc[gw.ece.idxmin()]
            log(
                "    (for reference) best hard truncation ECE %.4f at %s (effective n %d)"
                % (bw.ece, bw.tag, int(bw.n_eff))
            )
        log("")
    # ---------------- a predictive test of the law of §19 ----------------
    _fitp = os.path.join(RES, "prevalence_sweep_fit.csv")
    if os.path.exists(_fitp):
        SWF = {r.dataset: r for _, r in pd.read_csv(_fitp).iterrows()}
        log("=" * 104)
        log(
            "A predictive test of the law of §19 - a prediction made in advance, not an explanation after the fact"
        )
        log("=" * 104)
        log("[the logic] §19 said the calibration error is a function of the gap between")
        log("       the training and held-out prevalence, and measured a slope per 0.10 of")
        log("       absolute gap. Recency weighting changes the training positive rate and")
        log("       so the gap, which means the change in ECE **can be computed in advance**")
        log(
            "       from the §19 slope alone. Agreement with the observed value is the law of §19 predicting in an independent experiment."
        )
        log("")
        log(
            "  %-10s %-20s %8s %8s %10s %10s %9s"
            % (
                "dataset",
                "setting",
                "gap",
                "|gap| change",
                "predicted dECE",
                "observed dECE",
                "difference",
            )
        )
        log("  " + "-" * 86)
        for d in B:
            if d not in SWF:
                continue
            sl = float(SWF[d]["slope_per_0.10"]) / 0.10  # per 1.0 of gap
            g = out[(out.dataset == d) & (out.kind == "weight")]
            b = g[g.tau.isna()].iloc[0]
            for _, r in g[g.tau.notna()].iterrows():
                dgap = abs(float(r.gap)) - abs(float(b.gap))
                pred = sl * dgap
                obs = float(r.ece) - float(b.ece)
                log(
                    "  %-10s %-20s %+8.4f %+8.4f %+10.4f %+10.4f %+9.4f"
                    % (d, r.tag, float(r.gap), dgap, pred, obs, obs - pred)
                )
        log("")
        log("  [note] §19 used random splits at a fixed training size, while this is a real")
        log("         time split with a changing effective sample size. So the comparison")
        log("         reads **direction and order of magnitude**, not a precise predictive test.")
        log("")
    log("saved: %s" % os.path.join(RES, "recency_weighting.csv"))
    log("      %s" % os.path.join(RES, "recency_weighting_summary.txt"))
    log.save(Path(RES) / "recency_weighting_summary.txt")


if __name__ == "__main__":
    main()
