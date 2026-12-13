"""Does tuning the hyperparameters bring calibration back - all 54 combinations.

Why this is needed (the most common objection)
----------------------------------------------
Every number in this paper comes from one fixed setting in
`_shared.make_model()` (n_estimators=400, max_depth=6, learning_rate=0.05,
subsample=0.8, colsample_bytree=0.8). It was never tuned. So the referee
asks the obvious question: has an untuned model overfitted and skewed its
probabilities?

The 32 combinations of §9.1 vary the model type and the molecular
representation, with one fixed set of hyperparameters per model. The
repository has no answer to this objection.

What this script does
---------------------
  the grid    max_depth {3,6,9} x n_estimators {200,400,800}
              x learning_rate {0.02,0.05,0.10} x min_child_weight {1,5}
              = 54 combinations. The paper's fixed setting (6,400,0.05,1) is
              inside the grid, and its predictions are first checked against
              make_model().

  (A) honest selection  Chosen from the training set (before 2010) alone.
                        The training set is split by year, the first 75%
                        fits and the last 25% (the recent part of the
                        training era) selects the combination with the best
                        log loss / ECE / AUROC. The held-out set is never
                        seen. That combination is refitted on the whole
                        training set and evaluated on the held-out set. It
                        is the best that can be done in practice.

  (B) best in hindsight All 54 are evaluated directly on the held-out set
                        and the lowest time-split ECE is taken. This is
                        chosen by looking at the held-out set, so it is an
                        unattainable lower bound and is labelled as such. It
                        answers one question: does a combination that
                        restores calibration exist in the grid at all? If
                        not, the failure of (A) is not a problem of how the
                        selection was done.

  (C) controls          For the fixed setting and for the combination chosen
                        in (A), the random-split control of §8 is run and
                        the ECE ratio computed, to see whether tuning
                        reduces the ratio.

Usage
-----
    python src/hparam_sensitivity.py                    # 54 combinations + 50 control repeats
    python src/hparam_sensitivity.py --ctrl-reps 200    # the control as in §8
    python src/hparam_sensitivity.py --quick            # the grid cut to 18

Output
------
    results/hparam_sensitivity.csv          54 combinations x 2 datasets
    results/hparam_sensitivity_ctrl.csv     the ratio controls
    results/hparam_sensitivity_summary.txt
    results/hparam_progress.txt             progress, readable while it runs
"""

import argparse
import itertools
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared as S

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
log = S.Log()

PROG = os.path.join(RES, "hparam_progress.txt")
INNER_FRAC = 0.25  # the last 25% of the training set selects the combination
FIXED = dict(max_depth=6, n_estimators=400, learning_rate=0.05, min_child_weight=1)
TOL = 1e-9  # tolerance for reproducing the fixed setting


def grid(quick=False):
    md = [3, 6, 9]
    ne = [200, 400] if quick else [200, 400, 800]
    lr = [0.05, 0.10] if quick else [0.02, 0.05, 0.10]
    mc = [1, 5]
    out = [
        dict(max_depth=a, n_estimators=b, learning_rate=c, min_child_weight=d)
        for a, b, c, d in itertools.product(md, ne, lr, mc)
    ]
    # the fixed setting has to be in the grid for any comparison to be possible
    if FIXED not in out:
        out.append(dict(FIXED))
    return out


def model(cfg, seed=S.SEED):
    """Keep every other argument as make_model() has it and vary only the grid arguments."""
    return XGBClassifier(
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1,
        **cfg
    )


def tag(cfg):
    return "d%d/n%d/lr%.2f/mcw%d" % (
        cfg["max_depth"],
        cfg["n_estimators"],
        cfg["learning_rate"],
        cfg["min_child_weight"],
    )


def score(y, p):
    return {
        "auroc": float(roc_auc_score(y, p)),
        "logloss": float(log_loss(y, np.clip(p, S.EPS, 1 - S.EPS))),
        "ece": S.ece(y, p),
        "slope": S.calib_slope(y, p),
        "brier": float(np.mean((np.asarray(y) - p) ** 2)),
    }


def progress(msg):
    with open(PROG, "a", encoding="utf-8") as f:
        f.write("%s  %s\n" % (time.strftime("%H:%M:%S"), msg))


def control_ratio(X, y, te_n, reps, cfg, rate_te, rate_tr, matched):
    """Mean ECE of a random-split control of the same design as §8."""
    E = []
    for i in range(reps):
        r = np.random.default_rng(S.SEED + i)
        idx = r.permutation(len(y))
        ti, ri = idx[:te_n], idx[te_n:]
        if matched:
            ti = S.subsample_to_rate(y, ti, rate_te, r)
            ri = S.subsample_to_rate(y, ri, rate_tr, r)
        if len(np.unique(y[ti])) < 2 or len(np.unique(y[ri])) < 2:
            continue
        if len(ti) < 30 or len(ri) < 100:
            continue
        m = model(cfg).fit(X[ri], y[ri])
        E.append(S.ece(y[ti], m.predict_proba(X[ti])[:, 1]))
    if not E:
        return float("nan"), 0
    return float(np.mean(E)), len(E)


def run(name, fn, G, ctrl_reps):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values
    tr_m, te_m = S.temporal_masks(df)
    tr, te = np.where(tr_m)[0], np.where(te_m)[0]
    rate_te, rate_tr = float(y[te].mean()), float(y[tr].mean())

    # a time split inside the training set, for selection only. The held-out set is never used.
    order = tr[np.argsort(yr[tr], kind="stable")]
    n_in = int(round(len(order) * INNER_FRAC))
    fit_i, sel_i = order[:-n_in], order[-n_in:]

    log("=" * 122)
    log(
        "%s   train %d (inner fit %d / inner selection %d, approved %d-%d) / held out %d"
        % (
            name,
            len(tr),
            len(fit_i),
            len(sel_i),
            int(yr[sel_i].min()),
            int(yr[sel_i].max()),
            len(te),
        )
    )
    log("=" * 122)

    rows = []
    for k, cfg in enumerate(G):
        # (A) the selection measures - inside the training set only
        mi = model(cfg).fit(X[fit_i], y[fit_i])
        s_in = score(y[sel_i], mi.predict_proba(X[sel_i])[:, 1])
        # (B) evaluation in hindsight - fitted on the whole training set, scored on the held-out set
        mf = model(cfg).fit(X[tr], y[tr])
        p_te = mf.predict_proba(X[te])[:, 1]
        s_te = score(y[te], p_te)
        rows.append(
            dict(
                {"dataset": name, "config": tag(cfg)},
                **cfg,
                **{"inner_%s" % a: b for a, b in s_in.items()},
                **{"temporal_%s" % a: b for a, b in s_te.items()},
                is_fixed=(cfg == FIXED)
            )
        )
        progress(
            "%s %d/%d %s inner_ll=%.4f temporal_ece=%.4f"
            % (name, k + 1, len(G), tag(cfg), s_in["logloss"], s_te["ece"])
        )
        if cfg == FIXED:
            # check that this grid reproduces the paper's fixed setting exactly
            p_ref = S.make_model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            d = float(np.max(np.abs(p_ref - p_te)))
            log(
                "  fixed-setting check (largest prediction difference against make_model) %.2e -> %s"
                % (d, "same" if d < TOL else "**differs - stopping**")
            )
            assert d < TOL, "failed to reproduce the fixed setting: largest difference %.3e" % d

    R = pd.DataFrame(rows)

    # ---- (A) the honest selection ----
    pick = {}
    pick["log loss"] = R.loc[R.inner_logloss.idxmin()]
    pick["ECE"] = R.loc[R.inner_ece.idxmin()]
    pick["AUROC"] = R.loc[R.inner_auroc.idxmax()]
    fixed_row = R[R.is_fixed].iloc[0]

    log("")
    log(
        "(A) chosen from the training set alone - the held-out performance was seen only afterwards"
    )
    log(
        "%-10s %-22s %12s %12s %10s %10s"
        % (
            "selection rule",
            "chosen",
            "inner measure",
            "held-out ECE",
            "held-out AUROC",
            "against fixed",
        )
    )
    log("-" * 122)
    for crit, r in pick.items():
        inner = {"log loss": r.inner_logloss, "ECE": r.inner_ece, "AUROC": r.inner_auroc}[crit]
        log(
            "%-10s %-22s %12.4f %12.4f %10.4f %+10.4f"
            % (
                crit,
                r.config,
                inner,
                r.temporal_ece,
                r.temporal_auroc,
                r.temporal_ece - fixed_row.temporal_ece,
            )
        )
    log(
        "%-10s %-22s %12s %12.4f %10.4f %10s"
        % ("(fixed)", fixed_row.config, "-", fixed_row.temporal_ece, fixed_row.temporal_auroc, "-")
    )

    # ---- (B) the best in hindsight ----
    best = R.loc[R.temporal_ece.idxmin()]
    rank = int((R.temporal_ece < fixed_row.temporal_ece).sum()) + 1
    log("")
    log("(B) best chosen by looking at the held-out set - an unattainable lower bound")
    log(
        "    lowest held-out ECE %.4f (%s), highest %.4f, median %.4f"
        % (best.temporal_ece, best.config, R.temporal_ece.max(), R.temporal_ece.median())
    )
    log("    of %d combinations the fixed setting ranks %d by held-out ECE" % (len(R), rank))
    log("    held-out AUROC runs %.4f to %.4f" % (R.temporal_auroc.min(), R.temporal_auroc.max()))

    # ---- (C) the control ratios ----
    ctrl = []
    for lab, cfg_row in (
        ("fixed setting", fixed_row),
        ("chosen by internal log loss", pick["log loss"]),
    ):
        cfg = {k: (int(cfg_row[k]) if k != "learning_rate" else float(cfg_row[k])) for k in FIXED}
        c1, n1 = control_ratio(X, y, len(te), ctrl_reps, cfg, rate_te, rate_tr, matched=False)
        c3, n3 = control_ratio(X, y, len(te), ctrl_reps, cfg, rate_te, rate_tr, matched=True)
        ctrl.append(
            {
                "dataset": name,
                "arm": lab,
                "config": tag(cfg),
                "temporal_ece": float(cfg_row.temporal_ece),
                "ctrl_R1_ece": c1,
                "ctrl_R1_n": n1,
                "ratio_R1": float(cfg_row.temporal_ece) / c1 if c1 > 0 else float("nan"),
                "ctrl_R3_ece": c3,
                "ctrl_R3_n": n3,
                "ratio_R3": float(cfg_row.temporal_ece) / c3 if c3 > 0 else float("nan"),
            }
        )
        progress("%s control %s done (R1 %d repeats, R3 %d repeats)" % (name, lab, n1, n3))
    C = pd.DataFrame(ctrl)
    log("")
    log("(C) the same combinations against a %d-repeat random-split control" % ctrl_reps)
    log(
        "%-20s %-22s %10s %10s %8s %10s %8s"
        % (
            "combination",
            "setting",
            "held-out ECE",
            "R1 control",
            "R1 ratio",
            "R3 control",
            "R3 ratio",
        )
    )
    log("-" * 122)
    for _, r in C.iterrows():
        log(
            "%-20s %-22s %10.4f %10.4f %8.2f %10.4f %8.2f"
            % (
                r.arm,
                r.config,
                r.temporal_ece,
                r.ctrl_R1_ece,
                r.ratio_R1,
                r.ctrl_R3_ece,
                r.ratio_R3,
            )
        )
    log("")

    # ---- verdict ----
    c1_fixed = float(C[C.arm == "fixed setting"].ctrl_R1_ece.iloc[0])
    n_below = int((R.temporal_ece <= c1_fixed).sum())
    log(
        "  of the %d combinations in the grid, %d reach a held-out ECE at or below the random-split level (%.4f)"
        % (len(R), n_below, c1_fixed)
    )
    if n_below == 0:
        log("  -> **no combination in the grid undoes the calibration collapse.** The same")
        log(
            "     holds when choosing in hindsight on the held-out set, so this is not a problem of selection."
        )
    else:
        log(
            "  -> **a combination does undo it. The combination and its conditions belong in the text.**"
        )
    sel_ok = all(pick[c].temporal_ece >= c1_fixed for c in pick)
    log(
        "  do all three selection rules of (A) also land above the control level: %s"
        % ("yes" if sel_ok else "no")
    )
    log("")
    return rows, ctrl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl-reps", type=int, default=50)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()

    open(PROG, "w", encoding="utf-8").write(
        "hparam_sensitivity progress log - %s\n" % time.strftime("%Y-%m-%d %H:%M")
    )
    G = grid(a.quick)
    log("Does tuning the hyperparameters bring calibration back - all %d combinations" % len(G))
    log(
        "Everything is compared against the fixed setting %s. Selection happens inside the training set only"
        " (the inner last %.0f%%)." % (tag(FIXED), INNER_FRAC * 100)
    )
    log("%d control repeats, seed %d" % (a.ctrl_reps, S.SEED))
    log("")

    rows, ctrl = [], []
    for name, fn in S.DATASETS:
        x, c = run(name, fn, G, a.ctrl_reps)
        rows += x
        ctrl += c

    pd.DataFrame(rows).to_csv(
        os.path.join(RES, "hparam_sensitivity.csv"), index=False, encoding="utf-8"
    )
    pd.DataFrame(ctrl).to_csv(
        os.path.join(RES, "hparam_sensitivity_ctrl.csv"), index=False, encoding="utf-8"
    )
    log("=" * 122)
    log("saved: %s" % os.path.join(RES, "hparam_sensitivity.csv"))
    log("      %s" % os.path.join(RES, "hparam_sensitivity_ctrl.csv"))
    log.save(Path(RES) / "hparam_sensitivity_summary.txt")


if __name__ == "__main__":
    main()
