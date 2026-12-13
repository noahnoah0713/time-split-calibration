"""Sensitivity to the label threshold - is the conclusion an artefact of where
the labels were cut?

Why this is needed (the most pressing sensitivity)
--------------------------------------------------
Both source lists carry three-level labels.

    DILIrank   vNo 334 / vLess 321 / vMost 205
    DICTrank   no  253 / less  413 / most  253

The main analysis treats less and most together as positive (positive rates
0.61 / 0.72). The other common choice in the literature is most alone, which
drops the positive rate to 0.24 / 0.28, less than half.

The central claim of this paper is that the gap in prevalence between
training and held-out sets produces the calibration error - and it is this
binarisation that sets that prevalence. So the referee's question is
unavoidable: is your conclusion an artefact of where you cut the labels?
§16 (curation sensitivity) covers three decisions, and the label threshold is
not among them.

Design (the main pipeline repeated with the alternative labels)
---------------------------------------------------------------
  Two label definitions
    L1  less+most positive  <- the main analysis
    L2  most only positive  <- the alternative
  For each of them
    T   time split
    R1  random (standard)
    R2  random + held-out positive rate matched
    R3  random + training and held-out rates matched
  -> the ECE ratio of §8 and the ladder of §16, side by side for both labels.

How to read it
  If the ratio exceeds 1 under L2 as well and the ladder keeps its order
  (R1 > R2 > R3), the conclusion is robust to the threshold. If it breaks,
  the claim has to be narrowed to 'under the definition that treats less as
  positive' - and that has to be written plainly rather than hidden.

Note
  L2 has a lower positive rate and so fewer positive compounds (DILIrank
  held-out positives fall from 48 under L1 to 21 under L2). Its intervals are
  therefore wide, and the ratios of L1 and L2 must not be subtracted from one
  another. Each is compared with its own control.

Usage
-----
    python src/label_threshold.py              # 100 control repeats
    python src/label_threshold.py --reps 10    # a quick check

Output
------
    results/label_threshold.csv
    results/label_threshold_summary.txt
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

# the three-level label column and the 'most severe' category (the wording differs by dataset)
LABCOL = {
    "DILIrank": ("label", "vMost", ("vLess", "vMost")),
    "DICTrank": ("label", "most", ("less", "most")),
}
N_BOOT = 2000


def phipson_smyth(r, n):
    return (1.0 + r) / (1.0 + n)


def metrics(y, p):
    d = S.decompose(y, p)
    return {
        "auroc": float(roc_auc_score(y, p)),
        "ece": S.ece(y, p),
        "slope": S.calib_slope(y, p),
        "rel": d["reliability"],
        "res": d["resolution"],
    }


def evaluate(X, y, tr, te):
    m = S.make_model().fit(X[tr], y[tr])
    return metrics(y[te], m.predict_proba(X[te])[:, 1])


def run(name, fn, reps):
    df = S.load(os.path.join(PROC, fn))
    col, most, both = LABCOL[name]
    assert col in df.columns, "%s has no %s column" % (name, col)
    raw = df[col].astype(str).str.strip()
    # absorb differences in case and spacing
    low = raw.str.lower()
    y_l1 = df["y"].values  # the main-analysis label
    y_l2 = (low == most.lower()).astype(int).values
    # check that L1 really equals less+most (a trust check on the pipeline)
    y_chk = low.isin([b.lower() for b in both]).astype(int).values
    n_mis = int((y_l1 != y_chk).sum())
    X = S.featurize(df["smiles"].tolist())
    tr_m, te_m = S.temporal_masks(df)
    tr, te = np.where(tr_m)[0], np.where(te_m)[0]

    log("=" * 108)
    log("%s   three-level label distribution: %s" % (name, dict(raw.value_counts())))
    log(
        "  L1 (main analysis, %s positive) against the y column of the CSV: %d disagree"
        % ("+".join(both), n_mis)
    )
    log(
        "  overall positive rate L1 %.4f / L2 (%s only) %.4f"
        % (float(y_l1.mean()), most, float(y_l2.mean()))
    )
    log("=" * 108)

    rows = []
    for ltag, y in (("L1 less+most", y_l1), ("L2 most only", y_l2)):
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            log("%s - one class is empty, skipped" % ltag)
            continue
        rate_te = float(y[te].mean())
        rate_tr = float(y[tr].mean())
        obs = evaluate(X, y, tr, te)
        log("")
        log(
            "%s   training positive rate %.4f / held-out %.4f (gap %+.4f) / "
            "held-out positives %d" % (ltag, rate_tr, rate_te, rate_te - rate_tr, int(y[te].sum()))
        )
        log(
            "%-34s %8s %8s %8s %8s %8s %8s"
            % ("setting", "AUROC", "ECE", "slope", "ratio", "valid repeats", "p")
        )
        log("-" * 94)
        log(
            "%-34s %8.4f %8.4f %8.4f %8s %8s %8s"
            % ("T. time split", obs["auroc"], obs["ece"], obs["slope"], "—", "—", "—")
        )
        rows.append(
            {
                "dataset": name,
                "label_def": ltag,
                "setting": "T. time split",
                "n_train": len(tr),
                "n_test": len(te),
                "rate_train": rate_tr,
                "rate_test": rate_te,
                "n_test_pos": int(y[te].sum()),
                "ece_ratio": np.nan,
                "n_rep_valid": np.nan,
                "n_ge": np.nan,
                "p_phipson_smyth": np.nan,
                **obs,
            }
        )

        for stag, mt, mr in (
            ("R1. random (standard)", False, False),
            ("R2. random + held-out rate matched", True, False),
            ("R3. random + train and held-out rates matched", True, True),
        ):
            E, A, SL = [], [], []
            for i in range(reps):
                r = np.random.default_rng(S.SEED + 50000 + i)
                idx = r.permutation(len(y))
                ti, ri = idx[: len(te)], idx[len(te) :]
                if mt:
                    ti = S.subsample_to_rate(y, ti, rate_te, r)
                if mr:
                    ri = S.subsample_to_rate(y, ri, rate_tr, r)
                if len(np.unique(y[ti])) < 2 or len(np.unique(y[ri])) < 2:
                    continue
                if len(ti) < 30 or len(ri) < 100:
                    continue
                e = evaluate(X, y, ri, ti)
                E.append(e["ece"])
                A.append(e["auroc"])
                SL.append(e["slope"])
            if not E:
                log("%-34s no valid repeats - skipped" % stag)
                continue
            E = np.array(E)
            n_ge = int((E >= obs["ece"]).sum())
            pv = phipson_smyth(n_ge, len(E))
            ratio = obs["ece"] / float(E.mean())
            log(
                "%-34s %8.4f %8.4f %8.4f %8.2f %8s %8.4f"
                % (
                    stag,
                    float(np.mean(A)),
                    float(E.mean()),
                    float(np.mean(SL)),
                    ratio,
                    "%d/%d" % (n_ge, len(E)),
                    pv,
                )
            )
            rows.append(
                {
                    "dataset": name,
                    "label_def": ltag,
                    "setting": stag,
                    "n_train": len(tr),
                    "n_test": len(te),
                    "rate_train": rate_tr,
                    "rate_test": rate_te,
                    "n_test_pos": int(y[te].sum()),
                    "auroc": float(np.mean(A)),
                    "ece": float(E.mean()),
                    "slope": float(np.mean(SL)),
                    "rel": np.nan,
                    "res": np.nan,
                    "ece_ratio": ratio,
                    "n_rep_valid": len(E),
                    "n_ge": n_ge,
                    "p_phipson_smyth": pv,
                }
            )
    log("")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    a = ap.parse_args()
    log("Label threshold sensitivity - is the conclusion an artefact of the threshold?")
    log("%d control repeats, seed %d" % (a.reps, S.SEED))
    log("")
    rows = []
    for name, fn in S.DATASETS:
        rows += run(name, fn, a.reps)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "label_threshold.csv"), index=False, encoding="utf-8")

    log("=" * 108)
    log("verdict")
    log("=" * 108)
    log("[how to read] If the ratio exceeds 1 under L2 too and the order R1 > R2 > R3")
    log("              holds, the conclusion is robust to the threshold. If not, the")
    log("              claim has to be narrowed to the L1 definition. L2 has few")
    log("              positives and wide uncertainty, so do not subtract the L1 and L2 ratios.")
    log("")
    for d in out.dataset.unique():
        for ltag in out[out.dataset == d].label_def.unique():
            g = out[(out.dataset == d) & (out.label_def == ltag)]
            t = g[g.setting.str.startswith("T")]
            if not len(t):
                continue
            t = t.iloc[0]
            log(
                "  %s / %s - held-out positives %d, gap %+.4f, time-split ECE %.4f"
                % (d, ltag, int(t.n_test_pos), t.rate_test - t.rate_train, t.ece)
            )
            seq = []
            for b in ("R1", "R2", "R3"):
                rr = g[g.setting.str.startswith(b)]
                if not len(rr):
                    continue
                rr = rr.iloc[0]
                seq.append(float(rr.ece_ratio))
                log(
                    "      %-34s ratio %.2f  p %.4f  (%d/%d)"
                    % (
                        rr.setting,
                        rr.ece_ratio,
                        rr.p_phipson_smyth,
                        int(rr.n_ge),
                        int(rr.n_rep_valid),
                    )
                )
            if len(seq) == 3:
                log(
                    "      -> every ratio above 1: %s / ladder decreasing (R1>R2>R3): %s"
                    % (
                        "yes" if all(x > 1 for x in seq) else "**no**",
                        "yes" if seq[0] > seq[1] > seq[2] else "**no**",
                    )
                )
            log("")
    log("saved: %s" % os.path.join(RES, "label_threshold.csv"))
    log("      %s" % os.path.join(RES, "label_threshold_summary.txt"))
    log.save(Path(RES) / "label_threshold_summary.txt")


if __name__ == "__main__":
    main()
