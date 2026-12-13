"""
[supplementary 3] Extend the Brier decomposition and conformal coverage to
the whole model x representation grid.

The problem:
  The ECE ratio was confirmed in all 32 combinations (robustness.py), but the
  headline "86.1% / 82.5% of the worsening in Brier comes from calibration"
  and the collapse of conformal coverage were computed for one combination
  only, ECFP4+desc / XGBoost. Whether the calibration share is specific to
  that model has no answer.

This script computes, for each of the 16 combinations (4 representations x 4
models) on each of the 2 datasets:
    - the calibration share of the Murphy decomposition (against two
      baselines: R1 size-matched, R2 size- and prevalence-matched)
    - split conformal coverage, marginal and per class (alpha 0.1, 0.2)

Usage:
    python src/grid_calibration.py [--reps N] [--only-decomp | --only-conformal]

Output:
    results/grid_calibration.csv
    results/grid_calibration_summary.txt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _shared as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
RES.mkdir(exist_ok=True)
N_REP_DEFAULT = 15  # as in robustness.py
CALIB_FRAC = 0.25  # as in conformal_prediction.py
ALPHAS = [0.10, 0.20]
log = S.Log()


# ------------------------------------------------------------ representations
def _mols(smiles):
    return [Chem.MolFromSmiles(s) for s in smiles]


# The representations are defined only in _shared.grid_reps() (unified 2026-10-01).
# The comment above used to say 'as in robustness.py' while the dtypes in fact
# differed (int8+float64 here, float32 there). See grid_reps() for the history.
REPS = S.grid_reps()
rep_ecfp_desc = REPS["ECFP4+desc"]


def models():
    """The models are defined only in _shared.grid_models() (unified 2026-09-30).
    This file and robustness.py used to define them separately and the
    hyperparameters drifted apart."""
    return S.grid_models()


# ------------------------------------------------------------ conformal
def conformal_eval(p_calib, y_calib, p_test, y_test, alpha):
    """The implementation of conformal_prediction.py."""
    s_calib = 1 - np.where(y_calib == 1, p_calib, 1 - p_calib)
    n = len(s_calib)
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    qhat = np.quantile(s_calib, q_level, method="higher")
    in1 = (1 - p_test) <= qhat
    in0 = (1 - (1 - p_test)) <= qhat
    size = in1.astype(int) + in0.astype(int)
    cov = np.where(y_test == 1, in1, in0)
    pos, neg = y_test == 1, y_test == 0
    return dict(
        marginal=cov.mean(),
        cov_pos=cov[pos].mean() if pos.sum() else np.nan,
        cov_neg=cov[neg].mean() if neg.sum() else np.nan,
        set_size=size.mean(),
        empty=(size == 0).mean(),
    )


def run(name, path, n_rep, do_decomp, do_conf):
    df = S.load(path)
    mols = _mols(df["smiles"].tolist())
    y = df["y"].values
    tr, te = S.temporal_masks(df)
    n_test = int(te.sum())
    rate_t = float(y[te].mean())
    order = np.argsort(df["approval_year"].values[tr], kind="stable")
    tr_idx = np.where(tr)[0][order]  # training set in order of approval year
    n_cal = int(len(tr_idx) * CALIB_FRAC)
    fit_idx, cal_idx = tr_idx[:-n_cal], tr_idx[-n_cal:]

    log("=" * 96)
    log(
        f"{name}   train {tr.sum()} / held-out {n_test}   "
        f"(conformal: fit {len(fit_idx)} / calibrate {len(cal_idx)})"
    )
    log("=" * 96)

    rows = []
    for rname, rfn in REPS.items():
        X = rfn(mols)
        for mname, mk in models().items():
            row = dict(dataset=name, rep=rname, model=mname)
            try:
                m = mk().fit(X[tr], y[tr])
                p_t = m.predict_proba(X[te])[:, 1]
                yte = y[te]
                row["auroc_temporal"] = roc_auc_score(yte, p_t)
                row["ece_temporal"] = S.ece(yte, p_t)

                if do_decomp:
                    dt = S.decompose(yte, p_t)
                    for base, target in [("r1", None), ("r2", rate_t)]:
                        acc = {
                            k: []
                            for k in ("reliability", "resolution", "uncertainty", "brier_approx")
                        }
                        ec = []
                        for i in range(n_rep):
                            r = np.random.default_rng(S.SEED + i)
                            idx = r.permutation(len(y))
                            ti, ri = idx[:n_test], idx[n_test:]
                            if target is not None:
                                ti = S.subsample_to_rate(y, ti, target, r)
                            if len(np.unique(y[ti])) < 2:
                                continue
                            mm = mk().fit(X[ri], y[ri])
                            pp = mm.predict_proba(X[ti])[:, 1]
                            d = S.decompose(y[ti], pp)
                            for k in acc:
                                acc[k].append(d[k])
                            ec.append(S.ece(y[ti], pp))
                        mean = {k: float(np.mean(v)) for k, v in acc.items()}
                        dR = dt["reliability"] - mean["reliability"]
                        dS = mean["resolution"] - dt["resolution"]
                        dU = dt["uncertainty"] - mean["uncertainty"]
                        dB = dt["brier_approx"] - mean["brier_approx"]
                        row[f"{base}_ece_random"] = float(np.mean(ec))
                        row[f"{base}_ece_ratio"] = row["ece_temporal"] / float(np.mean(ec))
                        row[f"{base}_d_reliability"] = dR
                        row[f"{base}_d_resolution"] = dS
                        row[f"{base}_d_uncertainty"] = dU
                        row[f"{base}_share2"] = 100 * dR / (dR + dS) if (dR + dS) else np.nan
                        row[f"{base}_share3"] = 100 * dR / dB if dB else np.nan

                if do_conf:
                    mf = mk().fit(X[fit_idx], y[fit_idx])
                    p_cal = mf.predict_proba(X[cal_idx])[:, 1]
                    p_te = mf.predict_proba(X[te])[:, 1]
                    for a in ALPHAS:
                        c = conformal_eval(p_cal, y[cal_idx], p_te, yte, a)
                        tag = f"conf{int((1-a)*100)}"
                        row[f"{tag}_marginal"] = c["marginal"]
                        row[f"{tag}_cov_pos"] = c["cov_pos"]
                        row[f"{tag}_cov_neg"] = c["cov_neg"]
                        row[f"{tag}_sep"] = c["cov_pos"] - c["cov_neg"]
                        row[f"{tag}_empty"] = c["empty"]
                rows.append(row)
                msg = f"  {rname:12s} {mname:13s} AUROC {row['auroc_temporal']:.4f}"
                if do_decomp:
                    msg += (
                        f"  ECE ratio R1 {row['r1_ece_ratio']:.2f} / "
                        f"R2 {row['r2_ece_ratio']:.2f}"
                        f"  calibration share R1 {row['r1_share2']:5.1f}% / "
                        f"R2 {row['r2_share2']:5.1f}%"
                    )
                if do_conf:
                    msg += f"  conf90 {row['conf90_marginal']:.3f}"
                log(msg)
            except Exception as e:
                log(f"  {rname:12s} {mname:13s} failed: {str(e)[:60]}")
    log("")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=N_REP_DEFAULT)
    ap.add_argument("--only-decomp", action="store_true")
    ap.add_argument("--only-conformal", action="store_true")
    a = ap.parse_args()
    do_d = not a.only_conformal
    do_c = not a.only_decomp

    log(
        "Grid extension - Brier decomposition and conformal coverage over every model and representation"
    )
    log(f"{a.reps} random control repeats, seed {S.SEED}, cut-off {S.CUTOFF}")
    log("R1 = random matched on size / R2 = random matched on size and prevalence\n")

    out = []
    for nm, fn in S.DATASETS:
        p = PROC / fn
        if p.exists():
            out.append(run(nm, p, a.reps, do_d, do_c))
    if not out:
        log("no data")
        return
    df = pd.concat(out, ignore_index=True)
    df.to_csv(RES / "grid_calibration.csv", index=False)

    log("=" * 96)
    log("consistency")
    log("=" * 96)
    for ds in df.dataset.unique():
        s = df[df.dataset == ds]
        log(f"\n{ds}  ({len(s)} combinations)")
        if do_d:
            for base, lab in [("r1", "R1 size matched"), ("r2", "R2 size and prevalence matched")]:
                v = s[f"{base}_share2"].dropna()
                if not len(v):
                    continue
                log(
                    f"  [{lab}] median calibration share {v.median():.1f}%  "
                    f"range {v.min():.1f}-{v.max():.1f}%  "
                    f"above 50% in {(v > 50).sum()}/{len(v)} combinations"
                )
                r = s[f"{base}_ece_ratio"].dropna()
                log(
                    f"           median ECE ratio {r.median():.2f}  "
                    f"range {r.min():.2f}-{r.max():.2f}  "
                    f"above 1 in {(r > 1).sum()}/{len(r)} combinations"
                )
        if do_c:
            for tag, t in [("conf90", 0.90), ("conf80", 0.80)]:
                mg = s[f"{tag}_marginal"].dropna()
                sp = s[f"{tag}_sep"].dropna()
                if not len(mg):
                    continue
                log(
                    f"  [conformal target {t:.0%}] median marginal coverage "
                    f"{mg.median():.3f}  range {mg.min():.3f}-{mg.max():.3f}  "
                    f"below target in {(mg < t).sum()}/{len(mg)} combinations"
                )
                log(
                    f"           median positive-negative separation {sp.median():.3f}  "
                    f"range {sp.min():.3f}-{sp.max():.3f}"
                )
    log("")
    log("[how to read] The value to report is the R2 one; R1 still carries the prevalence shift.")
    log(
        "              'above 50%' at 16/16 means the dominance of calibration is not model-specific."
    )
    log.save(RES / "grid_calibration_summary.txt")
    print(f"\nsaved: {RES/'grid_calibration.csv'}")
    print(f"      {RES/'grid_calibration_summary.txt'}")


if __name__ == "__main__":
    main()
