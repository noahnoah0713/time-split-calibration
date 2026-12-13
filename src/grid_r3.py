"""The headline ratio across all 32 cells of the model x representation grid,
under the most conservative control.

Why this is needed (a gap in coverage)
--------------------------------------
The 32-cell grid of §9.5 (4 models x 4 representations) ran its controls only
as far as R1 and R2 (`results/grid_calibration.csv` has no r3 column, checked
2026-10-19). But the number the paper falls back on is R3 - the 1.37 and 1.21
of §8 and §26, from the control that matches the positive rate on both the
training and the held-out side.

So the position is this:
  R1 and R2 ratios: above 1 in all 32 cells (already confirmed)
  R3 ratio:         confirmed in one cell only, XGBoost + ECFP4+desc

A referee will ask whether the 1.37 under the strictest control is a property
of that one model. This script widens that single cell to all 32.

Design
------
The same models, representations and seed as grid_calibration.py (the
definitions come from `_shared.grid_models()` / `grid_reps()`), and the
time-split ECE of every cell is first checked against the existing results.
Only then is the R3 control run. The calibration share is reported on the R3
basis too, to see whether '§7.1: the DICTrank share falls once both sides are
controlled' is specific to one model.

Usage
-----
    python src/grid_r3.py                  # 15 control repeats (as in §9.5)
    python src/grid_r3.py --reps 50        # steadier
    python src/grid_r3.py --reps 3         # plumbing check

Output
------
    results/grid_r3.csv
    results/grid_r3_summary.txt
"""

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared as S

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
log = S.Log()
PROG = os.path.join(RES, "grid_r3_progress.txt")

N_REP_DEFAULT = 15  # as in grid_calibration.py
TOL = 1e-6  # tolerance for reproducing each cell's time-split ECE


def progress(m):
    with open(PROG, "a", encoding="utf-8") as f:
        f.write("%s  %s\n" % (time.strftime("%H:%M:%S"), m))


def run(name, fn, n_rep, ref):
    df = S.load(os.path.join(PROC, fn))
    mols = [Chem.MolFromSmiles(s) for s in df["smiles"].tolist()]
    y = df["y"].values
    tr_m, te_m = S.temporal_masks(df)
    tr, te = np.where(tr_m)[0], np.where(te_m)[0]
    n_test = len(te)
    rate_te, rate_tr = float(y[te].mean()), float(y[tr].mean())

    log("=" * 112)
    log(
        "%s   train %d / held-out %d   positive rate train %.4f / held-out %.4f   %d control repeats"
        % (name, len(tr), n_test, rate_tr, rate_te, n_rep)
    )
    log("=" * 112)
    log(
        "%-12s %-14s %9s %9s %9s %9s %9s"
        % ("representation", "model", "time ECE", "R3 control", "R3 ratio", "R3 share", "matches")
    )
    log("-" * 112)

    REPS = S.grid_reps()
    MODELS = S.grid_models()
    rows = []
    for rname, rfn in REPS.items():
        X = rfn(mols)
        for mname, mk in MODELS.items():
            m = mk().fit(X[tr], y[tr])
            p_t = m.predict_proba(X[te])[:, 1]
            ece_T = S.ece(y[te], p_t)
            dt = S.decompose(y[te], p_t)

            ok = "—"
            if ref is not None:
                q = ref[(ref.dataset == name) & (ref.rep == rname) & (ref.model == mname)]
                if len(q):
                    d0 = abs(float(q.ece_temporal.iloc[0]) - ece_T)
                    ok = "same" if d0 < TOL else "**differs %.1e**" % d0
                    assert d0 < TOL, "failed to reproduce §9.5 for %s/%s/%s: %.6f against %.6f" % (
                        name,
                        rname,
                        mname,
                        float(q.ece_temporal.iloc[0]),
                        ece_T,
                    )

            acc = {k: [] for k in ("reliability", "resolution", "uncertainty")}
            E = []
            for i in range(n_rep):
                r = np.random.default_rng(S.SEED + i)
                idx = r.permutation(len(y))
                ti, ri = idx[:n_test], idx[n_test:]
                ti = S.subsample_to_rate(y, ti, rate_te, r)
                ri = S.subsample_to_rate(y, ri, rate_tr, r)
                if len(np.unique(y[ti])) < 2 or len(np.unique(y[ri])) < 2:
                    continue
                if len(ti) < 30 or len(ri) < 100:
                    continue
                mm = mk().fit(X[ri], y[ri])
                pp = mm.predict_proba(X[ti])[:, 1]
                E.append(S.ece(y[ti], pp))
                dd = S.decompose(y[ti], pp)
                for k in acc:
                    acc[k].append(dd[k])
            if not E:
                log("%-12s %-14s no valid repeats - skipped" % (rname, mname))
                continue
            ctrl = float(np.mean(E))
            d_rel = dt["reliability"] - float(np.mean(acc["reliability"]))
            d_res = dt["resolution"] - float(np.mean(acc["resolution"]))
            share = d_rel / (d_rel + d_res) * 100.0 if (d_rel + d_res) != 0 else float("nan")
            rows.append(
                {
                    "dataset": name,
                    "rep": rname,
                    "model": mname,
                    "auroc_temporal": float(roc_auc_score(y[te], p_t)),
                    "ece_temporal": ece_T,
                    "r3_ece_random": ctrl,
                    "r3_ece_sd": float(np.std(E, ddof=1)) if len(E) > 1 else float("nan"),
                    "r3_n_rep_valid": len(E),
                    "r3_ece_ratio": ece_T / ctrl if ctrl > 0 else float("nan"),
                    "r3_d_reliability": d_rel,
                    "r3_d_resolution": d_res,
                    "r3_share2": share,
                }
            )
            log(
                "%-12s %-14s %9.4f %9.4f %9.2f %8.1f%% %9s"
                % (rname, mname, ece_T, ctrl, ece_T / ctrl, share, ok)
            )
            progress("%s %s/%s ratio %.2f" % (name, rname, mname, ece_T / ctrl))
    log("")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=N_REP_DEFAULT)
    a = ap.parse_args()
    open(PROG, "w", encoding="utf-8").write(
        "grid_r3 progress log - %s\n" % time.strftime("%Y-%m-%d %H:%M")
    )
    log("The headline ratio across all 32 cells - R3 (prevalence controlled on both sides)")
    log(
        "§9.5 ran only as far as R1 and R2. This widens R3, the paper's fallback, to the whole grid."
    )
    log("%d control repeats, seed %d" % (a.reps, S.SEED))
    log("")
    ref = None
    _p = os.path.join(RES, "grid_calibration.csv")
    if os.path.exists(_p):
        ref = pd.read_csv(_p)
        log(
            "Each of the %d existing cells has its time-split ECE compared (tolerance %.0e)."
            % (len(ref), TOL)
        )
        log("")

    rows = []
    for name, fn in S.DATASETS:
        rows += run(name, fn, a.reps, ref)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "grid_r3.csv"), index=False, encoding="utf-8")

    log("=" * 112)
    log("verdict")
    log("=" * 112)
    log("[how to read] If the R3 ratio exceeds 1 in all 32 cells, the headline does")
    log(
        "              not depend on the choice of model or representation. Any cell at or below 1 belongs in the text."
    )
    log("")
    bad = out[~(out.r3_ece_ratio > 1.0)]
    log(
        "  %d cells / R3 ratio %.2f-%.2f (median %.2f)"
        % (len(out), out.r3_ece_ratio.min(), out.r3_ece_ratio.max(), out.r3_ece_ratio.median())
    )
    if len(bad):
        log("  **%d cells at or below 1 - state these in the text**" % len(bad))
        for _, r in bad.iterrows():
            log("      %-10s %-12s %-14s ratio %.2f" % (r.dataset, r.rep, r.model, r.r3_ece_ratio))
    else:
        log("  **all 32 cells exceed 1 - even under the strictest control this does not")
        log("    depend on the model or the representation.**")
    log("")
    for d, g in out.groupby("dataset"):
        log(
            "  %s ratio %.2f-%.2f / calibration share %.1f%%-%.1f%% (%d cells below 50%%)"
            % (
                d,
                g.r3_ece_ratio.min(),
                g.r3_ece_ratio.max(),
                g.r3_share2.min(),
                g.r3_share2.max(),
                int((g.r3_share2 < 50).sum()),
            )
        )
    log("")
    log("  median ratio by model")
    for m, g in out.groupby("model"):
        log("    %-14s %.2f" % (m, g.r3_ece_ratio.median()))
    log("  median ratio by representation")
    for m, g in out.groupby("rep"):
        log("    %-14s %.2f" % (m, g.r3_ece_ratio.median()))
    log("")
    log("saved: %s" % os.path.join(RES, "grid_r3.csv"))
    log.save(Path(RES) / "grid_r3_summary.txt")


if __name__ == "__main__":
    main()
