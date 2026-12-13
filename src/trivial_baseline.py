"""Trivial baselines - does the fitted model beat a constant prediction?

Why this section exists
-----------------------
The paper says calibration breaks while AUROC holds. The strongest, and most
dangerous, way to test that claim is to compare against a predictor that uses
no chemical structure at all.

A constant predictor gives every compound the same probability. It has no
discrimination by construction, so AUROC is meaningless for it. But it can
still beat the fitted model on calibration measures and on a proper scoring
rule (Brier). If it does, two sentences are true at once:

    the model's ranking is better than chance (the permutation test of §5)
    the model's probabilities are worse than a constant that ignores structure

That contrast is the sharpest form of 'discrimination and calibration measure
different things'.

If this section is left out, a referee computes it first, 'your model is worse
than a constant' arrives as a review comment and the paper is on the defensive.
Written first, the same fact becomes a central piece of the argument.

What is compared
----------------
  M   the fitted model (XGBoost)
  C0  constant = training positive rate   <- what practice uses with no model
  C1  constant = 0.5                      <- the most naive value
  C2  constant = held-out positive rate   <- oracle; its ECE is 0 by definition
  The same comparison is run on a random split: the contrast has to appear
  under the time split only for the shift to be the cause.

How to read it
  The proper scoring rule (Brier) decides. ECE alone invites the objection
  that a constant has zero resolution and so is bound to look good; Brier
  counts calibration and resolution together, and losing on Brier closes that
  objection.
  Brier skill score (BSS) = 1 - Brier(model)/Brier(C0). Negative means
  fitting a model was worse than having none.

Note
  A constant predictor is useless - with zero resolution it cannot tell you
  which compound to pick. The conclusion here is not 'use a constant' but
  'under the time split this model's probabilities cannot be trusted', which
  leads to the prescription of using the ranking and the probabilities
  separately.

Usage
-----
    python src/trivial_baseline.py

Output
------
    results/trivial_baseline.csv
    results/trivial_baseline_summary.txt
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

N_BOOT = 2000


def brier(y, p):
    return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))


def full(y, p):
    d = S.decompose(y, p)
    out = {
        "ece": S.ece(y, p),
        "brier": brier(y, p),
        "rel": d["reliability"],
        "res": d["resolution"],
        "unc": d["uncertainty"],
    }
    try:
        out["auroc"] = float(roc_auc_score(y, p)) if len(np.unique(p)) > 1 else float("nan")
    except Exception:
        out["auroc"] = float("nan")
    try:
        out["slope"] = S.calib_slope(y, p) if len(np.unique(p)) > 1 else float("nan")
    except Exception:
        out["slope"] = float("nan")
    return out


def boot_diff(y, p_m, p_c, fn, n_boot=N_BOOT, seed=S.SEED):
    """95% interval on model minus constant, with the same resample for both."""
    r = np.random.default_rng(seed)
    y = np.asarray(y)
    n = len(y)
    v = []
    for _ in range(n_boot):
        i = r.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        v.append(fn(y[i], np.asarray(p_m)[i]) - fn(y[i], np.asarray(p_c)[i]))
    if not v:
        return float("nan"), float("nan")
    a = np.sort(np.array(v))
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def run(name, fn):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    tr_m, te_m = S.temporal_masks(df)
    tr, te = np.where(tr_m)[0], np.where(te_m)[0]

    r = np.random.default_rng(S.SEED)
    idx = r.permutation(len(y))
    rte, rtr = idx[: len(te)], idx[len(te) :]

    rows = []
    for split, a, b in (("time split", tr, te), ("random split", rtr, rte)):
        m = S.make_model().fit(X[a], y[a])
        p_m = m.predict_proba(X[b])[:, 1]
        yb = y[b]
        pi_tr = float(y[a].mean())
        pi_te = float(yb.mean())

        cands = [
            ("M. fitted model (XGBoost)", p_m),
            ("C0. constant = training positive rate", np.full(len(yb), pi_tr)),
            ("C1. constant = 0.5", np.full(len(yb), 0.5)),
            ("C2. constant = held-out positive rate (oracle)", np.full(len(yb), pi_te)),
        ]

        log("=" * 112)
        log(
            "%s / %s   train %d (positive rate %.4f) / held-out %d (positive rate %.4f)"
            % (name, split, len(a), pi_tr, len(b), pi_te)
        )
        log("=" * 112)
        log(
            "%-32s %8s %8s %8s %8s %8s %8s %-22s"
            % (
                "predictor",
                "AUROC",
                "ECE",
                "Brier",
                "reliability",
                "resolution",
                "BSS",
                "dBrier vs M 95%CI",
            )
        )
        log("-" * 118)

        b0 = brier(yb, np.full(len(yb), pi_tr))
        base_m = None
        for tag, pp in cands:
            mm = full(yb, pp)
            bss = 1.0 - mm["brier"] / b0 if b0 else float("nan")
            if tag.startswith("M."):
                base_m = pp
                ci = "—"
            else:
                lo, hi = boot_diff(yb, base_m, pp, brier)
                ci = "[%+.4f, %+.4f]" % (lo, hi)
            log(
                "%-32s %8s %8.4f %8.4f %8.4f %8.4f %8.4f %s"
                % (
                    tag,
                    "—" if mm["auroc"] != mm["auroc"] else "%.4f" % mm["auroc"],
                    mm["ece"],
                    mm["brier"],
                    mm["rel"],
                    mm["res"],
                    bss,
                    ci,
                )
            )
            rows.append(
                {
                    "dataset": name,
                    "split": split,
                    "predictor": tag,
                    "n_train": len(a),
                    "n_test": len(b),
                    "pi_train": pi_tr,
                    "pi_test": pi_te,
                    "bss_vs_C0": bss,
                    **mm,
                }
            )
        log("")
    return rows


def main():
    log("Trivial baselines - does the fitted model beat a constant prediction?")
    log("seed %d, %d bootstrap resamples. One fit per split (deterministic)." % (S.SEED, N_BOOT))
    log("[note] A constant predictor has zero resolution and is **useless**. The")
    log("       conclusion here is not 'use a constant' but 'under the time split")
    log("       this model's probabilities cannot be trusted'.")
    log("")
    rows = []
    for name, fn in S.DATASETS:
        rows += run(name, fn)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "trivial_baseline.csv"), index=False, encoding="utf-8")

    log("=" * 112)
    log("verdict")
    log("=" * 112)
    log("[how to read] Brier decides. ECE alone invites the objection that a")
    log("              constant has zero resolution and is bound to look good,")
    log("              but Brier counts both. **The contrast has to appear under")
    log("              the time split only** for shift to be the cause - read the")
    log("              random-split rows alongside them.")
    log("")
    for d in out.dataset.unique():
        log("  %s" % d)
        for sp in out.split.unique():
            g = out[(out.dataset == d) & (out.split == sp)].set_index("predictor")
            m = g[g.index.str.startswith("M.")].iloc[0]
            lose = [
                i for i in g.index if not i.startswith("M.") and float(g.loc[i].brier) < m.brier
            ]
            log(
                "    %-10s model Brier %.4f / ECE %.4f / AUROC %.4f / BSS %+.4f"
                % (sp, m.brier, m.ece, m.auroc, m.bss_vs_C0)
            )
            if lose:
                log(
                    "      -> **%d constants with a lower (better) Brier than the model**: %s"
                    % (len(lose), ", ".join(i.split(". ")[0] for i in lose))
                )
            else:
                log("      -> the model's Brier is below every constant (as expected)")
        log("")
    log("saved: %s" % os.path.join(RES, "trivial_baseline.csv"))
    log("      %s" % os.path.join(RES, "trivial_baseline_summary.txt"))
    log.save(Path(RES) / "trivial_baseline_summary.txt")


if __name__ == "__main__":
    main()
