"""Decision curve analysis - what a calibration collapse costs in decisions.

Why this is needed
------------------
The paper currently says ECE worsened from 0.1207 to 0.4384. The reader's
next question is bound to be what that changes in use. A discrimination
measure (AUROC) is threshold-free and a calibration measure (ECE) grades the
scale of the probabilities, but neither speaks to the cost of a decision.

Net benefit fills that gap (Vickers & Elkin 2006):

    NB(p_t) = TP/N - (FP/N) x p_t/(1 - p_t)

p_t is the threshold probability, and it encodes the ratio at which the
decision-maker trades the cost of missing a positive against the cost of
wrongly filtering out a negative. Two baselines are drawn alongside: treat
everything as positive (send every compound for further testing) and treat
everything as negative (do nothing, NB = 0).

A model is useful only where its NB sits above both baselines. When
calibration breaks, the scale of the predicted probabilities is wrong, so
decisions taken on a threshold probability are systematically off. That is
the cost AUROC cannot show.

A caution on reading this section
---------------------------------
In toxicity prediction a 'positive call' means further testing or a hold, not
giving a treatment. So p_t reads as 'at this much risk I would look further'
and does not carry the meaning it has in a clinical treatment decision. NB
also depends directly on the held-out prevalence, so the NB of the time-split
and random-split held-out sets cannot be compared on one scale. Each split is
therefore compared only with its own baselines.

The four arms
-------------
  A. time split, no recalibration     <- the §8 setting
  B. time split, Platt inside the training set  <- what can be done without held-out labels
  C. time split, prior-shift correction         <- assumes the held-out prevalence is known (§10 D)
  R. random split, no recalibration             <- reference

Usage
-----
    python src/decision_curve.py

Output
------
    results/decision_curve.csv
    results/decision_curve_summary.txt
"""

import os
import sys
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

PT = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]
N_BOOT = 2000


def net_benefit(y, p, pt):
    """Vickers & Elkin 2006. Net benefit at threshold probability pt."""
    y = np.asarray(y)
    p = np.asarray(p)
    n = len(y)
    flag = p >= pt
    tp = int(((flag) & (y == 1)).sum())
    fp = int(((flag) & (y == 0)).sum())
    return tp / n - (fp / n) * (pt / (1.0 - pt))


def nb_all(y, pt):
    """Treat everything as positive."""
    y = np.asarray(y)
    n = len(y)
    return (y == 1).sum() / n - ((y == 0).sum() / n) * (pt / (1.0 - pt))


def boot_nb(y, p, pt, n_boot=N_BOOT, seed=S.SEED):
    r = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    n = len(y)
    v = [net_benefit(y[i], p[i], pt) for i in (r.integers(0, n, n) for _ in range(n_boot))]
    a = np.sort(np.array(v))
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def platt(y_tr, p_tr, p_te):
    def lp(q):
        return np.log(np.clip(q, S.EPS, 1 - S.EPS) / np.clip(1 - q, S.EPS, 1 - S.EPS))

    lr = LogisticRegression(max_iter=1000)
    lr.fit(lp(p_tr).reshape(-1, 1), y_tr)
    return lr.predict_proba(lp(p_te).reshape(-1, 1))[:, 1]


def prior_shift(p, pi_src, pi_tgt):
    """Saerens-style prior-shift correction - multiply the odds by the prevalence ratio."""
    o = np.clip(p, S.EPS, 1 - S.EPS) / np.clip(1 - p, S.EPS, 1 - S.EPS)
    k = (pi_tgt / (1 - pi_tgt)) / (pi_src / (1 - pi_src))
    o2 = o * k
    return o2 / (1.0 + o2)


def run(name, fn):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    tr_m, te_m = S.temporal_masks(df)
    tr, te = np.where(tr_m)[0], np.where(te_m)[0]

    m = S.make_model().fit(X[tr], y[tr])
    p_t = m.predict_proba(X[te])[:, 1]
    p_tr = m.predict_proba(X[tr])[:, 1]
    p_platt = platt(y[tr], p_tr, p_t)
    p_prior = prior_shift(p_t, float(y[tr].mean()), float(y[te].mean()))

    r = np.random.default_rng(S.SEED)
    idx = r.permutation(len(y))
    rte, rtr = idx[: len(te)], idx[len(te) :]
    mr = S.make_model().fit(X[rtr], y[rtr])
    p_r = mr.predict_proba(X[rte])[:, 1]

    arms = [
        ("A. time split without recalibration", y[te], p_t),
        ("B. time split + Platt (training set)", y[te], p_platt),
        ("C. time split + prior-shift correction", y[te], p_prior),
        ("R. random split without recalibration (reference)", y[rte], p_r),
    ]

    log("=" * 104)
    log(
        "%s   time-split held-out %d (positive rate %.4f) / random-split held-out %d (%.4f)"
        % (name, len(te), float(y[te].mean()), len(rte), float(y[rte].mean()))
    )
    log(
        "  NB depends directly on the held-out prevalence - each split is compared only with its own baselines."
    )
    log("=" * 104)
    log(
        "%-28s %7s %9s %9s %9s %-18s %s"
        % ("setting", "p_t", "NB", "treat all", "difference (model - all)", "NB 95%CI", "verdict")
    )
    log("-" * 112)

    rows = []
    for tag, yy, pp in arms:
        for pt in PT:
            nb = net_benefit(yy, pp, pt)
            na = nb_all(yy, pt)
            lo, hi = boot_nb(yy, pp, pt)
            # useful means above both baselines (treat all, and treat none = 0)
            useful = (nb > na) and (nb > 0)
            log(
                "%-28s %7.2f %9.4f %9.4f %9.4f [%+.4f, %+.4f] %s"
                % (tag, pt, nb, na, nb - na, lo, hi, "useful" if useful else "")
            )
            rows.append(
                {
                    "dataset": name,
                    "arm": tag,
                    "p_t": pt,
                    "net_benefit": nb,
                    "nb_treat_all": na,
                    "nb_minus_all": nb - na,
                    "nb_lo": lo,
                    "nb_hi": hi,
                    "beats_both": bool(useful),
                    "n_test": len(yy),
                    "test_rate": float(yy.mean()),
                    "auroc": float(roc_auc_score(yy, pp)),
                    "ece": S.ece(yy, pp),
                }
            )
        log("-" * 112)
    log("")
    return rows


def main():
    log(
        "Decision curve analysis - the decision cost of the calibration collapse (Vickers & Elkin 2006)"
    )
    log("threshold probabilities %s, %d bootstrap resamples" % (PT, N_BOOT))
    log("[note] a 'positive call' in toxicity prediction means further testing or a hold. p_t")
    log("       reads as 'at this much risk I would look further'.")
    log("")
    rows = []
    for name, fn in S.DATASETS:
        rows += run(name, fn)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "decision_curve.csv"), index=False, encoding="utf-8")

    log("=" * 104)
    log("verdict")
    log("=" * 104)
    log("[how to read] The count of useful p_t points is not used - it is dominated by")
    log("              the held-out prevalence. A high prevalence makes the 'treat all'")
    log("              baseline strong, and no model beats it at low thresholds.")
    log("              Two things are read instead: (1) where NB goes **negative**")
    log("              (worse than doing nothing), and (2) how much NB recalibration")
    log("              restores against no recalibration.")
    log("")
    for d in out.dataset.unique():
        g = out[out.dataset == d]
        base = g[g.arm.str.startswith("A.")].set_index("p_t")
        log("  %s   held-out positive rate %.4f" % (d, float(base.test_rate.iloc[0])))
        neg = base[base.net_benefit < 0]
        if len(neg):
            log(
                "    uncorrected NB is negative for p_t >= %.2f "
                "(lowest %.4f at p_t %.2f) - **worse than doing nothing**"
                % (
                    float(neg.index.min()),
                    float(neg.net_benefit.min()),
                    float(neg.net_benefit.idxmin()),
                )
            )
        else:
            log("    uncorrected NB stays at or above 0 throughout")
        for arm in g.arm.unique():
            if arm.startswith("A."):
                continue
            a2 = g[g.arm == arm].set_index("p_t")
            if arm.startswith("R."):
                log(
                    "    %-28s (a different held-out set - NB not directly comparable, for reference)"
                    % arm
                )
                continue
            dd = (a2.net_benefit - base.net_benefit).dropna()
            if not len(dd):
                continue
            log(
                "    %-28s NB against no recalibration: largest %+.4f (p_t %.2f) / "
                "smallest %+.4f (p_t %.2f)"
                % (arm, float(dd.max()), float(dd.idxmax()), float(dd.min()), float(dd.idxmin()))
            )
            hi = dd[dd.index >= 0.40]
            if len(hi):
                log("      mean over p_t >= 0.40: %+.4f" % float(hi.mean()))
        log("")
    log("  [caution] Calibration error and decision cost are not monotonically related.")
    log("            A model that over-predicts behaves close to 'treat all' at low")
    log("            thresholds, so it loses little there. The cost appears at **high")
    log("            thresholds** - the more a decision-maker dislikes false positives,")
    log("            the more is lost. The asymmetry follows from the **direction** of")
    log("            the error, and a model biased the other way would show the reverse.")
    log("")
    log("saved: %s" % os.path.join(RES, "decision_curve.csv"))
    log("      %s" % os.path.join(RES, "decision_curve_summary.txt"))
    log.save(Path(RES) / "decision_curve_summary.txt")


if __name__ == "__main__":
    main()
