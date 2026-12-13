r"""Shift-matched non-temporal splits - closing limitation 18.

Why this is needed (the homework the limitation set itself)
-----------------------------------------------------------
§13.5 built splits along non-temporal axes (molecular weight, logP,
fingerprint clusters) and asked whether more shift breaks calibration more.
But those axes are in the model's input, so the shift AUC saturated at
0.98-1.00, while the time split's is 0.6835 / 0.7917. The amounts of shift
simply do not match. So §13.5 could say only that more shift does not break
calibration further, and could not answer the question it wanted - whether
the time split is worse at the same amount of shift. That is limitation 18,
and the remedy is written there too: redesign the control to match the shift.

Design - not hiding the axis, but tuning the amount of shift
-------------------------------------------------------------
Looking for an axis outside the model's input is a dead end. Fingerprints
correlate with molecular size and polarity, so no physicochemical axis can
be hidden from the input entirely.

So it goes the other way: the amount of shift is tuned continuously to match
the time split.

  alpha = 0  a pure random split (shift AUC about 0.5)
  alpha = 1  the extreme of the axis (shift AUC about 1.0, = §13.5)
  between    each molecule is assigned by the axis order with probability
             alpha and at random with probability 1-alpha

Sweeping alpha raises the shift AUC continuously from 0.5 to 1.0. The
alpha* closest to the time split's shift AUC is chosen and that split's ECE
is compared with the time split's.

Two controls against confounding
--------------------------------
  (1) The held-out size and positive rate are matched to the time split. As
      §19 showed, a difference in positive rate alone moves ECE; without
      matching, the comparison does not hold.
  (2) The training positive rate is matched too, so the comparison sits on
      the same two-sided control as R3. The only remaining difference from
      the time split is then the axis of the split.

The shift AUC is measured as in §13.1 - the same features, the same model,
the out-of-fold cross-validated AUC for the split label.

Usage
-----
    python src/shift_matched_v2.py                 # 3 axes x 6 alphas x 10 repeats
    python src/shift_matched_v2.py --reps 20       # steadier
    python src/shift_matched_v2.py --fresh         # start over

Each (dataset, axis, alpha) is saved as it finishes, so re-running the same
command after an interruption continues with what is left.

Output
------
    results/shift_matched_v2.csv
    results/shift_matched_v2_matched.csv
    results/shift_matched_v2_summary.txt
    results/shift_matched_v2_progress.txt
"""

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared as S

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
log = S.Log()

OUT = os.path.join(RES, "shift_matched_v2.csv")
OUT_M = os.path.join(RES, "shift_matched_v2_matched.csv")
PROG = os.path.join(RES, "shift_matched_v2_progress.txt")

ALPHAS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
N_FOLD_SHIFT = 3  # cross-validation for the shift AUC (3 folds, for cost)
N_BOOT = 2000
TOL = 5e-4


def progress(m):
    with open(PROG, "a", encoding="utf-8") as f:
        f.write("%s  %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), m))


def append_row(row, path):
    df = pd.DataFrame([row])
    if os.path.exists(path):
        df.to_csv(path, mode="a", header=False, index=False, encoding="utf-8")
    else:
        df.to_csv(path, index=False, encoding="utf-8")


def done_set(path, keys):
    """The set of keys already finished.

    2026-10-20: alpha is saved as "%.3f", but pandas reads the column as a
    number and astype(str) turned "0.400" into "0.4", so resuming did not
    work. A column read as a number is reformatted the same way to match.
    """
    if not os.path.exists(path):
        return set()
    try:
        d = pd.read_csv(path)
    except Exception:
        return set()
    if any(k not in d.columns for k in keys):
        return set()
    cols = []
    for k in keys:
        c = d[k]
        if c.dtype.kind in "fi":
            cols.append(c.astype(float).map(lambda v: "%.3f" % v))
        else:
            cols.append(c.astype(str))
    return set(zip(*cols))


def shift_auc(X, lab, seed=S.SEED):
    """As in §13.1 - the OOF AUC for the split label. The label y is not used."""
    lab = np.asarray(lab, dtype=int)
    if len(np.unique(lab)) < 2:
        return float("nan")
    p = np.zeros(len(lab), dtype=float)
    skf = StratifiedKFold(n_splits=N_FOLD_SHIFT, shuffle=True, random_state=seed)
    for tri, tei in skf.split(X, lab):
        m = S.make_model().fit(X[tri], lab[tri])
        p[tei] = m.predict_proba(X[tei])[:, 1]
    return float(roc_auc_score(lab, p))


def axes(X, df):
    """The three split axes. The larger values become the held-out set."""
    desc = X[:, -6:]  # the six descriptors featurize appends
    r = np.random.default_rng(S.SEED)
    # the random direction: an arbitrary linear combination of fingerprint space, with no physicochemical reading.
    v = r.normal(size=X.shape[1])
    v = v / np.linalg.norm(v)
    return {
        "A1. molecular weight": desc[:, 0],
        "A2. logP": desc[:, 1],
        "A3. random direction": X.astype(float) @ v,
    }


def blended_split(score, n_test, alpha, r):
    """Blend the axis order with a random assignment through alpha.

    Each molecule gets a score of alpha * (axis rank) + (1-alpha) *
    (random rank) and the top n_test become the held-out set. alpha=0 is a
    pure random split and alpha=1 the extreme of the axis.
    """
    n = len(score)
    rank_axis = np.argsort(np.argsort(score)) / max(n - 1, 1)
    rank_rand = r.permutation(n) / max(n - 1, 1)
    blend = alpha * rank_axis + (1.0 - alpha) * rank_rand
    order = np.argsort(-blend)
    te = order[:n_test]
    tr = order[n_test:]
    return tr, te


def run(name, fn, reps, done):
    # ALPHAS can be overridden from main with --alphas
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    tr_m, te_m = S.temporal_masks(df)
    tr0, te0 = np.where(tr_m)[0], np.where(te_m)[0]
    n_test = len(te0)
    rate_te, rate_tr = float(y[te0].mean()), float(y[tr0].mean())

    # the reference - the time split
    m0 = S.make_model().fit(X[tr0], y[tr0])
    p0 = m0.predict_proba(X[te0])[:, 1]
    ece_T = S.ece(y[te0], p0)
    auc_T = shift_auc(X, te_m.astype(int))

    log("=" * 124)
    log(
        "%s   train %d / held out %d   time-split ECE %.4f   shift AUC %.4f (%d folds)"
        % (name, len(tr0), n_test, ece_T, auc_T, N_FOLD_SHIFT)
    )
    log(
        "  the goal: build a non-temporal split whose shift AUC is %.4f and compare the ECE."
        % auc_T
    )
    log("=" * 124)

    AX = axes(X, df)
    log(
        "%-16s %7s %10s %10s %10s %8s %8s"
        % ("axis", "alpha", "shift AUC", "ECE", "AUROC", "held n", "pos rate")
    )
    log("-" * 124)

    for aname, score in AX.items():
        for al in ALPHAS:
            if (name, aname, "%.3f" % al) in done:
                log("%-16s %7.1f  already computed - skipped" % (aname, al))
                continue
            E, A, NT, RT, AU = [], [], [], [], []
            for i in range(reps):
                r = np.random.default_rng(S.SEED + i)
                tr_i, te_i = blended_split(score, n_test, al, r)
                # matched on size and prevalence on both sides (the control of R3)
                te_i = S.subsample_to_rate(y, te_i, rate_te, r)
                tr_i = S.subsample_to_rate(y, tr_i, rate_tr, r)
                if len(np.unique(y[te_i])) < 2 or len(np.unique(y[tr_i])) < 2:
                    continue
                if len(te_i) < 30 or len(tr_i) < 100:
                    continue
                lab = np.zeros(len(y), dtype=int)
                lab[te_i] = 1
                sub = np.concatenate([tr_i, te_i])
                AU.append(shift_auc(X[sub], lab[sub], seed=S.SEED + i))
                mm = S.make_model().fit(X[tr_i], y[tr_i])
                pp = mm.predict_proba(X[te_i])[:, 1]
                E.append(S.ece(y[te_i], pp))
                A.append(float(roc_auc_score(y[te_i], pp)))
                NT.append(len(te_i))
                RT.append(float(y[te_i].mean()))
            if not E:
                log("%-16s %7.1f  no valid repeats - skipped" % (aname, al))
                continue
            row = {
                "dataset": name,
                "axis": aname,
                "alpha": "%.3f" % al,
                "alpha_num": al,
                "n_rep_valid": len(E),
                "shift_auc": float(np.mean(AU)),
                "shift_auc_sd": float(np.std(AU, ddof=1)) if len(AU) > 1 else float("nan"),
                "ece": float(np.mean(E)),
                "ece_sd": float(np.std(E, ddof=1)) if len(E) > 1 else float("nan"),
                "auroc": float(np.mean(A)),
                "n_test": float(np.mean(NT)),
                "pos_rate": float(np.mean(RT)),
                "ece_temporal": ece_T,
                "shift_auc_temporal": auc_T,
            }
            append_row(row, OUT)
            progress(
                "%s %s alpha=%.3f shift AUC %.4f ECE %.4f"
                % (name, aname, al, row["shift_auc"], row["ece"])
            )
            log(
                "%-16s %7.1f %10.4f %10.4f %10.4f %8.1f %8.4f"
                % (
                    aname,
                    al,
                    row["shift_auc"],
                    row["ece"],
                    row["auroc"],
                    row["n_test"],
                    row["pos_rate"],
                )
            )
    log("")


def judge(reps):
    if not os.path.exists(OUT):
        log("nothing was computed - stopping.")
        return
    d = pd.read_csv(OUT)
    rows = []
    log("=" * 124)
    log("comparison at the matched amount of shift")
    log("=" * 124)
    log(
        "%-10s %-16s %7s %10s %10s %10s %10s %-10s"
        % (
            "dataset",
            "axis",
            "alpha*",
            "shift AUC",
            "time AUC",
            "matched ECE",
            "time ECE",
            "verdict",
        )
    )
    log("-" * 124)
    for (ds, ax), g in d.groupby(["dataset", "axis"]):
        tgt = float(g.shift_auc_temporal.iloc[0])
        ece_T = float(g.ece_temporal.iloc[0])
        k = (g.shift_auc - tgt).abs().idxmin()
        b = g.loc[k]
        # did the matching work - a shift AUC difference above 0.05 is a failed match
        matched = abs(float(b.shift_auc) - tgt) <= 0.05
        # 2026-10-20: this used to decide on the point estimates alone. Without the
        # standard error across repeats, a difference of 0.01 printed as 'worse'. A
        # difference that does not pass 2 SE is recorded as a tie.
        _sd = float(b.ece_sd) if b.ece_sd == b.ece_sd else float("nan")
        _se = (
            _sd / np.sqrt(float(b.n_rep_valid))
            if _sd == _sd and float(b.n_rep_valid) > 0
            else float("nan")
        )
        _dif = ece_T - float(b.ece)
        _z = _dif / _se if _se == _se and _se > 0 else float("nan")
        if abs(_z) <= 2.0:
            verdict = "tie (difference %+.4f, %.1f SE)" % (_dif, _z)
        elif _dif > 0:
            verdict = "the time split is worse (%.1f SE)" % _z
        else:
            verdict = "the matched split is worse (%.1f SE)" % abs(_z)
        if not matched:
            verdict = "matching failed (shift AUC difference %.3f)" % abs(float(b.shift_auc) - tgt)
        rows.append(
            {
                "dataset": ds,
                "axis": ax,
                "alpha_star": float(b.alpha_num),
                "shift_auc_matched": float(b.shift_auc),
                "shift_auc_temporal": tgt,
                "shift_auc_gap": float(b.shift_auc) - tgt,
                "matched": bool(matched),
                "ece_matched": float(b.ece),
                "ece_temporal": ece_T,
                "ece_diff": ece_T - float(b.ece),
                "ece_ratio_T_over_matched": (
                    ece_T / float(b.ece) if float(b.ece) > 0 else float("nan")
                ),
                "n_rep_valid": int(b.n_rep_valid),
                "ece_matched_sd": _sd,
                "ece_matched_se": _se,
                "diff_se_units": _z,
                "verdict": verdict,
            }
        )
        log(
            "%-10s %-16s %7.1f %10.4f %10.4f %10.4f %10.4f %-10s"
            % (ds, ax, float(b.alpha_num), float(b.shift_auc), tgt, float(b.ece), ece_T, verdict)
        )
    M = pd.DataFrame(rows)
    M.to_csv(OUT_M, index=False, encoding="utf-8")
    log("")
    log("[how to read] alpha* is where the shift AUC is closest to the time split's.")
    log("              An ECE there **below** the time split's means the time split is")
    log("              worse at the same amount of shift - the comparison §13.5 could not make.")
    log("")
    ok = M[M.matched]
    log("  settings where the match succeeded: %d/%d (shift AUC within 0.05)" % (len(ok), len(M)))
    if len(ok):
        _w = int((ok.diff_se_units > 2).sum())
        _tie = (
            int(ok.diff_se_units.abs() <= 2).__int__()
            if False
            else int((ok.diff_se_units.abs() <= 2).sum())
        )
        _l = int((ok.diff_se_units < -2).sum())
        log(
            "  of those, settings where the time split is worse by more than 2 SE: **%d/%d** "
            "(%d ties, %d the other way)" % (_w, len(ok), _tie, _l)
        )
        log(
            "  time/matched ECE ratio %.2f-%.2f (median %.2f)"
            % (
                ok.ece_ratio_T_over_matched.min(),
                ok.ece_ratio_T_over_matched.max(),
                ok.ece_ratio_T_over_matched.median(),
            )
        )
        if _w + _tie == len(ok) and _w > 0:
            log(
                "  -> **the time split is worse even at the same amount of shift. Limitation 18 closes.**"
            )
            log("    So the calibration collapse is not explained by 'the shift is large' alone;")
            log("    there is a **component specific to the time axis**.")
        elif _w == 0 and _l == 0:
            log("  -> **matching the shift makes the difference disappear.** The calibration")
            log("    collapse is then a function of the amount of shift and the time axis is")
            log("    not special. The text has to be rewritten that way.")
        else:
            log("  -> **it depends on the axis. The text has to say so axis by axis.**")
    else:
        log("  -> **no axis matched the amount of shift.** Either the alpha grid needs to be")
        log("    finer or the axes changed. These results cannot close limitation 18.")
    log("")
    for _, r in M.iterrows():
        log(
            "  %-10s %-16s alpha* %.1f, shift AUC %.4f (target %.4f, difference %+.4f), "
            "ECE %.4f against %.4f"
            % (
                r.dataset,
                r.axis,
                r.alpha_star,
                r.shift_auc_matched,
                r.shift_auc_temporal,
                r.shift_auc_gap,
                r.ece_matched,
                r.ece_temporal,
            )
        )
    log("")
    log("saved: %s" % OUT)
    log("      %s" % OUT_M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument(
        "--alphas",
        type=str,
        default="",
        help="give the alpha grid directly (for example 0.3,0.4,0.5,0.6,0.7). "
        "When the match fails, re-running that band more finely is enough "
        "- the settings already done are skipped.",
    )
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument(
        "--judge-only",
        action="store_true",
        help="reprint the verdict from the saved CSV (no model fitting)",
    )
    a = ap.parse_args()
    global ALPHAS
    if a.alphas.strip():
        ALPHAS = [float(x) for x in a.alphas.split(",") if x.strip()]
    if a.fresh:
        for p in (OUT, OUT_M):
            if os.path.exists(p):
                os.remove(p)
    log("Shift-matched non-temporal splits - limitation 18")
    log("alpha blends the axis order with a random assignment to match the time split's shift AUC.")
    log(
        "alpha grid %s, 3 axes, %d repeats, shift AUC over %d folds, seed %d"
        % (ALPHAS, a.reps, N_FOLD_SHIFT, S.SEED)
    )
    log(
        "The held-out size and positive rate and the training positive rate are matched to the time split (the control of R3)."
    )
    log("")
    done = done_set(OUT, ["dataset", "axis", "alpha"])
    if done:
        log(
            "%d settings already done are skipped (resuming). Use --fresh to start over."
            % len(done)
        )
        log("")
    if a.judge_only:
        log("recomputing the verdict only (no model fitting).")
        log("")
    else:
        progress("starting (%d repeats, %d settings already done)" % (a.reps, len(done)))
        for name, fn in S.DATASETS:
            run(name, fn, a.reps, done)
    judge(a.reps)
    log.save(Path(RES) / "shift_matched_v2_summary.txt")


if __name__ == "__main__":
    main()
