"""
[supplementary 4] Sensitivity to the size of the internal calibration set.

The problem:
  recalibration.py uses a single value, CALIB_FRAC = 0.25 (the most recent 25%
  of the training set). The conclusion of §10 - that B and C, which respect
  the prospective constraint, recover only 8-10% (DILIrank) and 40-42%
  (DICTrank) of what is recoverable, a four- to fivefold difference between
  datasets - hangs on that one arbitrary choice. conformal_prediction.py uses
  the same value.

This script:
  Varies CALIB_FRAC over 0.15 / 0.20 / 0.25 / 0.33 / 0.40 and recomputes the
  ECE and the recovery of A / A' / B (Platt) / C (isotonic) / D (prior shift)
  / E (oracle). Recovery is defined as in §10 of the report:
      recovery = (A - the method) / (A - E)

Usage:
    python src/recalibration_sensitivity.py

Output:
    results/recalibration_sensitivity.csv
    results/recalibration_sensitivity_summary.txt
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _shared as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
RES.mkdir(exist_ok=True)
FRACS = [0.15, 0.20, 0.25, 0.33, 0.40]
log = S.Log()


def logit(p):
    # 2026-10-20: XGBoost's predict_proba returns float32. Without a cast the
    # logit and the logistic fit run in single precision (see step 10 of
    # src/diff_ladder.py). Everything is promoted to float64.
    p = np.clip(np.asarray(p, dtype=np.float64), S.EPS, 1 - S.EPS)
    return np.log(p / (1 - p))


def platt(p_cal, y_cal, p_te):
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(logit(p_cal).reshape(-1, 1), y_cal)
    return lr.predict_proba(logit(p_te).reshape(-1, 1))[:, 1]


def isotonic(p_cal, y_cal, p_te):
    ir = IsotonicRegression(out_of_bounds="clip")
    ir.fit(p_cal, y_cal)
    return ir.predict(p_te)


def prior_shift(p, src_rate, tgt_rate):
    """Saerens intercept correction: shift the log-odds by the target/source odds ratio."""
    off = np.log(tgt_rate / (1 - tgt_rate)) - np.log(src_rate / (1 - src_rate))
    z = logit(p) + off
    return 1 / (1 + np.exp(-z))


def run(name, path):
    df = S.load(path)
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    tr, te = S.temporal_masks(df)
    yte = y[te]
    rate_te = float(yte.mean())

    order = np.argsort(df["approval_year"].values[tr], kind="stable")
    tr_idx = np.where(tr)[0][order]

    log("=" * 88)
    log(
        f"{name}   train {len(tr_idx)} / held-out {int(te.sum())}  "
        f"held-out positive {rate_te:.1%}"
    )
    log("=" * 88)

    # A: fit on the whole training set (independent of the calibration fraction)
    mA = S.make_model().fit(X[tr_idx], y[tr_idx])
    pA = mA.predict_proba(X[te])[:, 1]
    eceA, aucA = S.ece(yte, pA), roc_auc_score(yte, pA)
    rate_all = float(y[tr_idx].mean())
    pD = prior_shift(pA, rate_all, rate_te)
    # E: oracle Platt (uses the held-out labels; an upper bound)
    pE = platt(pA, yte, pA)
    eceD, eceE = S.ece(yte, pD), S.ece(yte, pE)
    log(f"\n  A  none (fit on all)   ECE {eceA:.4f}  AUROC {aucA:.4f}")
    log(f"  D  prior-shift          ECE {eceD:.4f}   (independent of the fraction)")
    log(f"  E  oracle Platt bound   ECE {eceE:.4f}   (independent of the fraction)")
    denom = eceA - eceE
    log(f"  recoverable (A - E) = {denom:.4f}\n")

    log(
        f"  {'frac':>6s} {'fit n':>6s} {'calib n':>6s} "
        f"{'A′ECE':>8s} {'B ECE':>8s} {'C ECE':>8s} "
        f"{'B rec.':>7s} {'C rec.':>7s} {'A2 AUROC':>8s} {'B AUROC':>8s}"
    )
    log("  " + "-" * 84)

    rows = [
        dict(
            dataset=name,
            calib_frac=np.nan,
            n_fit=len(tr_idx),
            n_calib=0,
            method="A. none (fit on all training data)",
            ece=eceA,
            auroc=aucA,
            recovery=np.nan,
        ),
        dict(
            dataset=name,
            calib_frac=np.nan,
            n_fit=len(tr_idx),
            n_calib=0,
            method="D. prior-shift correction",
            ece=eceD,
            auroc=aucA,
            recovery=100 * (eceA - eceD) / denom,
        ),
        dict(
            dataset=name,
            calib_frac=np.nan,
            n_fit=len(tr_idx),
            n_calib=0,
            method="E. oracle Platt (upper bound)",
            ece=eceE,
            auroc=aucA,
            recovery=100.0,
        ),
    ]

    for f in FRACS:
        n_cal = int(len(tr_idx) * f)
        if n_cal < 30 or len(tr_idx) - n_cal < 100:
            log(f"  {f:6.2f} too few (fit {len(tr_idx)-n_cal}, calibration {n_cal})")
            continue
        fit_i, cal_i = tr_idx[:-n_cal], tr_idx[-n_cal:]
        if len(np.unique(y[cal_i])) < 2:
            log(f"  {f:6.2f} calibration set has one class only - skipped")
            continue
        m = S.make_model().fit(X[fit_i], y[fit_i])
        pAp = m.predict_proba(X[te])[:, 1]
        p_cal = m.predict_proba(X[cal_i])[:, 1]
        pB = platt(p_cal, y[cal_i], pAp)
        pC = isotonic(p_cal, y[cal_i], pAp)
        e = {k: S.ece(yte, v) for k, v in (("Ap", pAp), ("B", pB), ("C", pC))}
        a = {k: roc_auc_score(yte, v) for k, v in (("Ap", pAp), ("B", pB), ("C", pC))}
        recB = 100 * (eceA - e["B"]) / denom
        recC = 100 * (eceA - e["C"]) / denom
        log(
            f"  {f:6.2f} {len(fit_i):6d} {n_cal:6d} "
            f"{e['Ap']:8.4f} {e['B']:8.4f} {e['C']:8.4f} "
            f"{recB:6.1f}% {recC:6.1f}% {a['Ap']:8.4f} {a['B']:8.4f}"
        )
        for k, lab in [
            ("Ap", "A'. none (calibration set held out of the fit)"),
            ("B", "B. Platt (inside the training set)"),
            ("C", "C. isotonic (inside the training set)"),
        ]:
            rows.append(
                dict(
                    dataset=name,
                    calib_frac=f,
                    n_fit=len(fit_i),
                    n_calib=n_cal,
                    method=lab,
                    ece=e[k],
                    auroc=a[k],
                    recovery=(100 * (eceA - e[k]) / denom) if k != "Ap" else np.nan,
                )
            )
    log("")
    return pd.DataFrame(rows)


def main():
    log(
        "Sensitivity to the internal calibration fraction - a sweep of CALIB_FRAC in recalibration.py"
    )
    log(f"fractions {FRACS}, seed {S.SEED}, cut-off {S.CUTOFF}")
    log("recovery = (A - the method) / (A - E), as defined in §10 of the report\n")
    out = []
    for nm, fn in S.DATASETS:
        p = PROC / fn
        if p.exists():
            out.append(run(nm, p))
    if not out:
        log("no data")
        return
    df = pd.concat(out, ignore_index=True)
    df.to_csv(RES / "recalibration_sensitivity.csv", index=False)

    log("=" * 88)
    log("verdict - how much the recovery of the prospective methods (B, C) moves with the fraction")
    log("=" * 88)
    for ds in df.dataset.unique():
        s = df[(df.dataset == ds) & df.calib_frac.notna()]
        log(f"\n{ds}")
        for meth in ["B. Platt (inside the training set)", "C. isotonic (inside the training set)"]:
            v = s[s.method == meth]["recovery"].dropna()
            if not len(v):
                continue
            log(
                f"  {meth:26s} recovery {v.min():5.1f}% to {v.max():5.1f}% "
                f"(median {v.median():5.1f}%, spread {v.max()-v.min():4.1f} pp)"
            )
        d = df[(df.dataset == ds) & (df.method == "D. prior-shift correction")]["recovery"]
        if len(d):
            log(
                f"  {'D. prior-shift':26s} recovery {d.iloc[0]:5.1f}% "
                "(independent of the fraction)"
            )
    log("")
    log(
        "[how to read] A small spread for B and C means the §10 conclusion does not depend on the 25% choice."
    )
    log("              A large spread means the text has to report a range and justify the 25%.")
    log.save(RES / "recalibration_sensitivity_summary.txt")
    print(f"\nsaved: {RES/'recalibration_sensitivity.csv'}")
    print(f"      {RES/'recalibration_sensitivity_summary.txt'}")


if __name__ == "__main__":
    main()
