"""Class weighting during training - fixing it afterwards against preventing it.

Why this is needed
------------------
§19 showed that the calibration error is a function of the gap in prevalence
between training and held-out sets. The natural prescription is then to match
the effective prevalence during training to the held-out side. Only two
things have been tried so far:

  §10 D  post-hoc prior-shift correction : multiply the odds after the
                                           predictions are made
  §20    recency weighting               : weighting along the time axis (it failed)

The missing third is weighting along the label axis. XGBoost's
scale_pos_weight changes the effective ratio of positives to negatives during
training. It uses the same information (the held-out prevalence) but applies
it before rather than after, which separates 'can the damage be undone' from
'can it be prevented'.

Design
------
  W0  no weighting (scale_pos_weight = 1)            <- the §8 setting
  W1  matched to the held-out prevalence (oracle)    <- the information of §10 D
  W2+ misspecified (the held-out prevalence taken as +-0.1, +-0.2 off)
      - in practice the prevalence is unknown, so misspecification is the
        question that matters
  P   for reference: the post-hoc prior-shift correction of §10 D (same
      oracle information, applied afterwards)

The weight: to reach a target prevalence pi,
    scale_pos_weight = (pi / (1 - pi)) / (n_pos / n_neg)
makes the effective weighted share of positives pi.

The limitation comes first. W1 assumes the held-out prevalence is known, and
§10.2 showed that estimating it without labels fails. W1 is therefore an
upper bound, not a deployable prescription. Whether this is usable at all is
decided by the misspecification rows: if being 0.1 out still beats no
weighting it is worth having, and if it is worse it is not.

Usage
-----
    python src/class_weighting.py

Output
------
    results/class_weighting.csv
    results/class_weighting_summary.txt
"""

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

OFFSETS = [-0.20, -0.10, 0.0, +0.10, +0.20]  # how far the held-out prevalence is misspecified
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


def spw(y_tr, pi_target):
    """The scale_pos_weight that reaches a target prevalence pi."""
    npos = int((y_tr == 1).sum())
    nneg = int((y_tr == 0).sum())
    if npos == 0 or nneg == 0 or pi_target <= 0 or pi_target >= 1:
        return 1.0
    return (pi_target / (1.0 - pi_target)) / (npos / float(nneg))


def fit_w(X, y, tr, te, w_pos):
    """Weight the positives only (equivalent to scale_pos_weight)."""
    sw = np.where(y[tr] == 1, float(w_pos), 1.0)
    m = S.make_model().fit(X[tr], y[tr], sample_weight=sw)
    return m.predict_proba(X[te])[:, 1]


def prior_shift(p, pi_src, pi_tgt):
    o = np.clip(p, S.EPS, 1 - S.EPS) / np.clip(1 - p, S.EPS, 1 - S.EPS)
    k = (pi_tgt / (1 - pi_tgt)) / (pi_src / (1 - pi_src))
    return (o * k) / (1.0 + o * k)


def boot_ece(y, p, n_boot=N_BOOT, seed=S.SEED):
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
    a = np.sort(np.array(v))
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def run(name, fn):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    tr_m, te_m = S.temporal_masks(df)
    tr, te = np.where(tr_m)[0], np.where(te_m)[0]
    pi_tr = float(y[tr].mean())
    pi_te = float(y[te].mean())

    log("=" * 112)
    log(
        "%s   train %d (positive rate %.4f) / held-out %d (positive rate %.4f, gap %+.4f)"
        % (name, len(tr), pi_tr, len(te), pi_te, pi_te - pi_tr)
    )
    log("=" * 112)
    log(
        "%-34s %9s %9s %8s %8s %8s %8s %-20s"
        % ("setting", "target prev.", "weight", "AUROC", "ECE", "slope", "resolution", "ECE 95%CI")
    )
    log("-" * 112)

    rows = []

    def rec(tag, pi_t, w, p):
        m = metrics(y[te], p)
        lo, hi = boot_ece(y[te], p)
        log(
            "%-34s %9s %9s %8.4f %8.4f %8.4f %8.4f [%.4f, %.4f]"
            % (
                tag,
                "—" if pi_t is None else "%.4f" % pi_t,
                "—" if w is None else "%.3f" % w,
                m["auroc"],
                m["ece"],
                m["slope"],
                m["res"],
                lo,
                hi,
            )
        )
        rows.append(
            {
                "dataset": name,
                "arm": tag,
                "pi_target": np.nan if pi_t is None else pi_t,
                "scale_pos_weight": np.nan if w is None else w,
                "pi_train": pi_tr,
                "pi_test": pi_te,
                "n_train": len(tr),
                "n_test": len(te),
                "ece_lo": lo,
                "ece_hi": hi,
                **m,
            }
        )
        return m

    # W0 - no weighting (= §8)
    base = rec("W0. no weighting (= §8)", None, 1.0, fit_w(X, y, tr, te, 1.0))

    # W1+ - train weighted towards a target of pi_te + offset
    for off in OFFSETS:
        pi_t = float(np.clip(pi_te + off, 0.02, 0.98))
        w = spw(y[tr], pi_t)
        tag = (
            "W1. held-out prevalence matched (oracle)"
            if off == 0.0
            else "W%s. prevalence misspecified by %+.2f" % ("2" if off < 0 else "3", off)
        )
        rec(tag, pi_t, w, fit_w(X, y, tr, te, w))

    # P - post-hoc prior-shift correction (same oracle information, applied afterwards)
    p0 = fit_w(X, y, tr, te, 1.0)
    rec("P. post-hoc prior-shift correction (§10 D)", pi_te, None, prior_shift(p0, pi_tr, pi_te))
    log("")
    return rows, base


def main():
    log("Class weighting during training - correcting afterwards against preventing")
    log("seed %d, %d bootstrap resamples. One fit per setting (deterministic)." % (S.SEED, N_BOOT))
    log("")
    rows, B = [], {}
    for name, fn in S.DATASETS:
        rr, b = run(name, fn)
        rows += rr
        B[name] = b
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "class_weighting.csv"), index=False, encoding="utf-8")

    log("=" * 112)
    log("verdict")
    log("=" * 112)
    log("[how to read] W1 takes the held-out prevalence itself as the target. It is")
    log("              **not an upper bound** - as the table shows, aiming lower than")
    log("              the held-out prevalence can do better. The damage is therefore")
    log("              not a pure prior shift, and weighting changes the fit itself,")
    log("              not only the intercept. Usability is decided by the")
    log("              **misspecification rows (W2, W3)**, and the direction of the")
    log("              error matters: under- and over-specification are not symmetric.")
    log("")
    for d in out.dataset.unique():
        g = out[out.dataset == d].set_index("arm")
        b = B[d]
        log("  %s   unweighted ECE %.4f / AUROC %.4f" % (d, b["ece"], b["auroc"]))
        for arm in g.index:
            if arm.startswith("W0"):
                continue
            r = g.loc[arm]
            dd = float(r.ece) - b["ece"]
            log(
                "    %-34s ECE %.4f (%+.4f, %s)  AUROC %.4f (%+.4f)"
                % (
                    arm,
                    r.ece,
                    dd,
                    "better" if dd < 0 else "worse",
                    r.auroc,
                    float(r.auroc) - b["auroc"],
                )
            )
        _mis = g[g.index.str.contains("misspecified")]
        _worse = int((_mis.ece > b["ece"]).sum())
        _under = _mis[_mis.index.str.contains("-0")]
        _over = _mis[_mis.index.str.contains("\\+0")]
        log(
            "    -> %d of %d misspecified settings are worse than no weighting "
            "(%d of %d under-specified / %d of %d over-specified)."
            % (
                _worse,
                len(_mis),
                int((_under.ece > b["ece"]).sum()),
                len(_under),
                int((_over.ece > b["ece"]).sum()),
                len(_over),
            )
        )
        _w = g[g.index.str.startswith(("W1", "W2", "W3"))]
        _best = _w.ece.idxmin()
        log(
            "    -> lowest ECE among the weighted settings: **%s** (%.4f). Is the oracle (W1) the lowest: %s"
            % (
                _best,
                float(_w.loc[_best].ece),
                (
                    "yes"
                    if str(_best).startswith("W1")
                    else "**no** - taking the held-out prevalence as the target is not optimal"
                ),
            )
        )
        if "P. post-hoc prior-shift correction (§10 D)" in g.index:
            _po = float(g.loc["P. post-hoc prior-shift correction (§10 D)"].ece)
            _w1 = float(g.loc["W1. held-out prevalence matched (oracle)"].ece)
            log(
                "    -> same information, afterwards (%.4f) against beforehand (%.4f): **%s** wins"
                % (_po, _w1, "post-hoc correction" if _po < _w1 else "weighting during training")
            )
        log("")
    log("saved: %s" % os.path.join(RES, "class_weighting.csv"))
    log("      %s" % os.path.join(RES, "class_weighting_summary.txt"))
    log.save(Path(RES) / "class_weighting_summary.txt")


if __name__ == "__main__":
    main()
