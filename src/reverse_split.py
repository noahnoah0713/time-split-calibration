"""§12.2 - the time axis reversed (train on the future, test on the past).

Why this is needed
------------------
§12 controlled for label censoring (a recently approved drug has had a short
exposure period and its toxicity may not yet have been reported) by
truncating on exposure, weighting the negatives and truncating on both sides.
All three remove immature labels from the held-out set, and none of them
refutes the censoring hypothesis head on.

Reversing the axis does. Training on 2010 onwards and testing on everything
before 2010 makes the held-out labels the mature ones, observed for decades.
If the censoring hypothesis is right, calibration should not break in this
direction. If it breaks anyway, the cause is the distribution shift rather
than label maturity.

The same controls as the forward direction (R1 size matched / R2 held-out
prevalence matched / R3 both matched) are run at the same repeat count, so
the ECE ratio and the permutation p read on the same scale as §8. The
implementation uses the same _shared functions as prevalence_control.py.

Note: training on the future to predict the past is not a realistic setting.
Read it as a control experiment that separates the censoring hypothesis, not
as a deployment scenario.

Usage
-----
    python src/reverse_split.py                # 200 control repeats
    python src/reverse_split.py --reps 50      # a quick check

Output
------
    results/reverse_split.csv
    results/reverse_split_summary.txt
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


def phipson_smyth(n_ge, n_valid):
    return (1.0 + n_ge) / (1.0 + n_valid)


def evaluate(y_tr, X_tr, y_te, X_te):
    m = S.make_model().fit(X_tr, y_tr)
    p = m.predict_proba(X_te)[:, 1]
    d = S.decompose(y_te, p)
    return {
        "auroc": roc_auc_score(y_te, p),
        "ece": S.ece(y_te, p),
        "slope": S.calib_slope(y_te, p),
        "rel": d["reliability"],
        "res": d["resolution"],
        "unc": d["uncertainty"],
    }


def run(name, fn, reps):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    fwd_tr, fwd_te = S.temporal_masks(df)  # forward: train <2010 / test >=2010
    rev_tr, rev_te = fwd_te, fwd_tr  # reverse: train >=2010 / test <2010

    n_test = int(rev_te.sum())
    rate_t = float(y[rev_te].mean())
    rate_tr = float(y[rev_tr].mean())

    log("=" * 100)
    log(f"{name}   reverse: train {int(rev_tr.sum())}(>=2010) / " f"test {n_test}(<2010)")
    log(f"         forward for reference: train {int(fwd_tr.sum())} / test {int(fwd_te.sum())}")
    log("=" * 100)
    log(
        f"training positive rate {rate_tr:.4f} / held-out positive rate {rate_t:.4f} "
        f"(shift {rate_t - rate_tr:+.4f})"
    )
    log(
        "  The shift running **the other way** from the forward direction is expected - the two groups have simply swapped roles."
    )
    log("")

    obs = evaluate(y[rev_tr], X[rev_tr], y[rev_te], X[rev_te])
    fwd = evaluate(y[fwd_tr], X[fwd_tr], y[fwd_te], X[fwd_te])

    rows = [
        {
            "dataset": name,
            "direction": "forward (reference)",
            "setting": "T. time split",
            "n_test": int(fwd_te.sum()),
            "pos_rate": float(y[fwd_te].mean()),
            "n_rep_valid": np.nan,
            "n_ge": np.nan,
            "p_phipson_smyth": np.nan,
            "ece_ratio": np.nan,
            "share_rel": np.nan,
            **fwd,
        },
        {
            "dataset": name,
            "direction": "reverse",
            "setting": "T. time split",
            "n_test": n_test,
            "pos_rate": rate_t,
            "n_rep_valid": np.nan,
            "n_ge": np.nan,
            "p_phipson_smyth": np.nan,
            "ece_ratio": np.nan,
            "share_rel": np.nan,
            **obs,
        },
    ]

    log(
        f"{'setting':30s} {'held n':>6s} {'pos rate':>7s} {'AUROC':>7s} {'ECE':>8s} "
        f"{'slope':>8s} {'ratio':>6s} {'share':>7s} {'excess':>9s} {'p':>8s}"
    )
    log("-" * 100)
    log(
        f"{'forward T (reference)':30s} {int(fwd_te.sum()):6d} {float(y[fwd_te].mean()):7.4f} "
        f"{fwd['auroc']:7.4f} {fwd['ece']:8.4f} {fwd['slope']:8.4f} "
        f"{'—':>6s} {'—':>7s} {'—':>9s} {'—':>8s}"
    )
    log(
        f"{'reverse T':30s} {n_test:6d} {rate_t:7.4f} "
        f"{obs['auroc']:7.4f} {obs['ece']:8.4f} {obs['slope']:8.4f} "
        f"{'—':>6s} {'—':>7s} {'—':>9s} {'—':>8s}"
    )

    configs = [
        ("R1. random (standard)", False, False),
        ("R2. random + held-out rate matched", True, False),
        ("R3. random + train and held-out rates matched", True, True),
    ]

    for tag, match_test, match_train in configs:
        E, A, SL, REL, RES_, N = [], [], [], [], [], []
        for i in range(reps):
            r = np.random.default_rng(S.SEED + i)
            idx = r.permutation(len(y))
            ti, ri = idx[:n_test], idx[n_test:]
            if match_test:
                ti = S.subsample_to_rate(y, ti, rate_t, r)
            if match_train:
                ri = S.subsample_to_rate(y, ri, rate_tr, r)
            if len(np.unique(y[ti])) < 2 or len(np.unique(y[ri])) < 2:
                continue
            if len(ti) < 30 or len(ri) < 100:
                continue
            e = evaluate(y[ri], X[ri], y[ti], X[ti])
            E.append(e["ece"])
            A.append(e["auroc"])
            SL.append(e["slope"])
            REL.append(e["rel"])
            RES_.append(e["res"])
            N.append(len(ti))
        if not E:
            log(f"{tag:30s} no valid repeats - skipped")
            continue
        E = np.array(E)
        n_ge = int((E >= obs["ece"]).sum())
        p = phipson_smyth(n_ge, len(E))
        ratio = obs["ece"] / float(E.mean())
        d_rel = obs["rel"] - float(np.mean(REL))
        d_res = float(np.mean(RES_)) - obs["res"]  # the loss is taken as positive
        share = d_rel / (d_rel + d_res) * 100 if (d_rel + d_res) != 0 else np.nan
        log(
            f"{tag:30s} {int(np.mean(N)):6d} {rate_t:7.4f} "
            f"{float(np.mean(A)):7.4f} {float(E.mean()):8.4f} "
            f"{float(np.mean(SL)):8.4f} {ratio:6.2f} {share:6.1f}% "
            f"{n_ge:4d}/{len(E):<4d} {p:8.4f}"
        )
        rows.append(
            {
                "dataset": name,
                "direction": "reverse",
                "setting": tag,
                "n_test": int(np.mean(N)),
                "pos_rate": rate_t,
                "auroc": float(np.mean(A)),
                "ece": float(E.mean()),
                "slope": float(np.mean(SL)),
                "rel": float(np.mean(REL)),
                "res": float(np.mean(RES_)),
                "unc": np.nan,
                "n_rep_valid": len(E),
                "n_ge": n_ge,
                "p_phipson_smyth": p,
                "ece_ratio": ratio,
                "share_rel": share,
            }
        )
    log("")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()

    log("Reversed time split - train on the future, test on the past (§12.2)")
    log(f"{a.reps} control repeats, seed {S.SEED}")
    log("")
    rows = []
    for name, fn in S.DATASETS:
        rows += run(name, fn, a.reps)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "reverse_split.csv"), index=False, encoding="utf-8")

    log("=" * 100)
    log("verdict")
    log("=" * 100)
    log("[how to read] If the ECE ratio exceeds 1 in the reverse direction too and the")
    log("              calibration share is above half, the collapse is not caused by")
    log("              recent labels being immature - the held-out labels here have")
    log("              been observed for decades. If the collapse disappears in")
    log(
        "              reverse, the censoring controls of §12 were insufficient and the causal wording in the text has to be weakened."
    )
    log("")
    for d in out.dataset.unique():
        g = out[(out.dataset == d) & (out.direction == "reverse")]
        t = g[g.setting.str.startswith("T")]
        for b in ("R1", "R2", "R3"):
            rr = g[g.setting.str.startswith(b)]
            if not len(t) or not len(rr):
                continue
            log(
                f"  {d} reverse {b}: ECE {float(t.ece.iloc[0]):.4f} against "
                f"{float(rr.ece.iloc[0]):.4f} -> ratio {float(rr.ece_ratio.iloc[0]):.2f}, "
                f"share {float(rr.share_rel.iloc[0]):.1f}%, "
                f"p {float(rr.p_phipson_smyth.iloc[0]):.4f}"
            )
    log("")
    log(f"saved: {os.path.join(RES, 'reverse_split.csv')}")
    log(f"      {os.path.join(RES, 'reverse_split_summary.txt')}")
    log.save(Path(RES) / "reverse_split_summary.txt")


if __name__ == "__main__":
    main()
