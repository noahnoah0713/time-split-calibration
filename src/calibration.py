"""
Quantify the collapse of probability calibration under the time split.

AUROC measures ranking only and is invariant to prevalence, but a deployed
model decides on a threshold, and a model whose calibration has broken cannot
be used that way.

The measures:
  - Brier score          : the total error of the probability predictions
  - ECE                  : expected calibration error (the weighted mean of
                           |observed - predicted| over bins)
  - MCE                  : maximum calibration error
  - calibration slope    : the slope of a logistic recalibration (1 is ideal)
  - calibration intercept: the intercept (0 is ideal)
  - mean predicted probability against the observed prevalence
  - shift of the optimal threshold: the threshold maximising Youden's J

Compared: random splits (repeated) against the time split.

Usage:
    python src/calibration.py

Output:
    results/calibration_results.csv
    results/calibration_summary.txt
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

SEED, CUTOFF = 42, 2010
N_RAND = 20
N_BINS = 10

log_lines = []


def log(m=""):
    print(m)
    log_lines.append(str(m))


def featurize(smiles):
    fps, desc = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        fps.append(np.array(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048), dtype=np.int8))
        desc.append(
            [
                Descriptors.MolWt(m),
                Descriptors.MolLogP(m),
                Descriptors.TPSA(m),
                Descriptors.NumHDonors(m),
                Descriptors.NumHAcceptors(m),
                Descriptors.NumRotatableBonds(m),
            ]
        )
    return np.hstack([np.array(fps), np.array(desc)])


def make_model():
    return XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
    )


def ece_mce(y, p, n_bins=N_BINS):
    """Expected and maximum calibration error."""
    edges = np.linspace(0, 1, n_bins + 1)
    ece, mce, rows = 0.0, 0.0, []
    for i in range(n_bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= 1)
        if m.sum() == 0:
            continue
        conf, acc = p[m].mean(), y[m].mean()
        gap = abs(acc - conf)
        ece += m.sum() / len(p) * gap
        mce = max(mce, gap)
        rows.append(
            {
                "bin": f"{edges[i]:.1f}-{edges[i+1]:.1f}",
                "n": int(m.sum()),
                "pred": conf,
                "actual": acc,
                "gap": acc - conf,
            }
        )
    return ece, mce, pd.DataFrame(rows)


def calib_slope_intercept(y, p):
    """Logistic recalibration on logit(p). slope=1 and intercept=0 are ideal."""
    # 2026-10-21: XGBoost's predict_proba returns float32. Without a cast the
    # logit and the logistic fit after it run in single precision. The same
    # defect was fixed in seven places on 10-20, but this function was missed
    # because its name is not calib_slope and it matched neither name list of
    # [1c] nor [1d] - finding duplicates by name was the mistake, so the logit
    # transforms were swept for in the body instead.
    # On this input float32 against float64 moved the slope by 4.6e-10.
    p = np.asarray(p, dtype=np.float64)
    eps = 1e-6
    lp = np.log(np.clip(p, eps, 1 - eps) / np.clip(1 - p, eps, 1 - eps))
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(lp.reshape(-1, 1), y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def best_threshold(y, p):
    """The threshold that maximises Youden's J."""
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    return float(thr[np.argmax(j)])


def assess(y, p, tag):
    auc = roc_auc_score(y, p)
    pred = (p >= 0.5).astype(int)
    ece, mce, bins = ece_mce(y, p)
    slope, intercept = calib_slope_intercept(y, p)
    thr = best_threshold(y, p)
    pred_opt = (p >= thr).astype(int)
    return {
        "setting": tag,
        "n": len(y),
        "prevalence": float(y.mean()),
        "mean_pred": float(p.mean()),
        "AUROC": auc,
        "Brier": brier_score_loss(y, p),
        "ECE": ece,
        "MCE": mce,
        "calib_slope": slope,
        "calib_intercept": intercept,
        "BalAcc@0.5": balanced_accuracy_score(y, pred),
        "MCC@0.5": matthews_corrcoef(y, pred),
        "best_thr": thr,
        "BalAcc@best": balanced_accuracy_score(y, pred_opt),
        "MCC@best": matthews_corrcoef(y, pred_opt),
    }, bins


def run(name, path, label_col="y"):
    df = pd.read_csv(path)
    df = df.dropna(subset=["approval_year", label_col, "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df[label_col] = df[label_col].astype(int)
    df = df.reset_index(drop=True)

    X = featurize(df["smiles"].tolist())
    y = df[label_col].values
    tr = df["approval_year"].values < CUTOFF
    te = ~tr

    log("=" * 64)
    log(f"{name}")
    log("=" * 64)
    log(
        f"train N={tr.sum()}, positive {y[tr].mean():.1%} | "
        f"held out N={te.sum()}, positive {y[te].mean():.1%}"
    )

    # time split
    m = make_model().fit(X[tr], y[tr])
    p_t = m.predict_proba(X[te])[:, 1]
    r_t, bins_t = assess(y[te], p_t, "temporal")

    # random split (repeated at the same size)
    rand_rows = []
    for i in range(N_RAND):
        rg = np.random.default_rng(SEED + i)
        idx = rg.permutation(len(y))
        ti, ri = idx[: te.sum()], idx[te.sum() :]
        if len(np.unique(y[ti])) < 2:
            continue
        mm = make_model().fit(X[ri], y[ri])
        pp = mm.predict_proba(X[ti])[:, 1]
        rand_rows.append(assess(y[ti], pp, "random")[0])
    rdf = pd.DataFrame(rand_rows)
    r_r = {k: rdf[k].mean() for k in rdf.columns if k != "setting"}
    r_r["setting"] = "random"

    # ------------------------------------------------------ output
    log("\n[headline measures]")
    log(f"{'':22s} {'random':>10s} {'time split':>10s} {'difference':>10s}")
    for k, fmt, better in [
        ("AUROC", "{:.4f}", "higher is"),
        ("Brier", "{:.4f}", "lower is"),
        ("ECE", "{:.4f}", "lower is"),
        ("MCE", "{:.4f}", "lower is"),
        ("calib_slope", "{:.4f}", "closer to 1 is"),
        ("calib_intercept", "{:.4f}", "closer to 0 is"),
        ("BalAcc@0.5", "{:.4f}", "higher is"),
        ("MCC@0.5", "{:.4f}", "higher is"),
    ]:
        log(
            f"  {k:20s} {fmt.format(r_r[k]):>10s} {fmt.format(r_t[k]):>10s} "
            f"{r_t[k]-r_r[k]:+10.4f}   ({better} better)"
        )

    log("\n[probability bias]")
    log(
        f"  observed prevalence  random {r_r['prevalence']:.3f} | "
        f"time split {r_t['prevalence']:.3f}"
    )
    log(
        f"  mean prediction      random {r_r['mean_pred']:.3f} | "
        f"time split {r_t['mean_pred']:.3f}"
    )
    log(
        f"  bias (pred - obs)    random {r_r['mean_pred']-r_r['prevalence']:+.3f} | "
        f"time split {r_t['mean_pred']-r_t['prevalence']:+.3f}"
    )

    log("\n[effect of the threshold shift]")
    log(f"  optimal threshold (Youden's J): {r_t['best_thr']:.3f} (default 0.5)")
    log(
        f"  BalAcc  at 0.5 {r_t['BalAcc@0.5']:.4f} -> "
        f"at the optimum {r_t['BalAcc@best']:.4f} "
        f"({r_t['BalAcc@best']-r_t['BalAcc@0.5']:+.4f})"
    )
    log(
        f"  MCC     at 0.5 {r_t['MCC@0.5']:.4f} -> "
        f"at the optimum {r_t['MCC@best']:.4f} "
        f"({r_t['MCC@best']-r_t['MCC@0.5']:+.4f})"
    )

    log("\n[calibration by confidence band (time split)]")
    log(f"  {'band':12s} {'n':>5s} {'predicted':>8s} {'observed':>8s} {'gap':>8s}")
    for _, b in bins_t.iterrows():
        log(
            f"  {b['bin']:12s} {int(b['n']):5d} {b['pred']:8.3f} "
            f"{b['actual']:8.3f} {b['gap']:+8.3f}"
        )
    log()

    out = pd.DataFrame([r_r, r_t])
    out.insert(0, "dataset", name)
    return out


def main():
    results = []
    p1 = PROC / "dilirank2_with_year.csv"
    p2 = PROC / "dictrank_processed.csv"

    if p1.exists():
        results.append(run("DILIrank (hepatotoxicity)", p1))
    if p2.exists():
        results.append(run("DICTrank (cardiotoxicity)", p2))

    if results:
        allr = pd.concat(results, ignore_index=True)
        allr.to_csv(RES / "calibration_results.csv", index=False)

        log("=" * 64)
        log("summary")
        log("=" * 64)
        for ds in allr["dataset"].unique():
            s = allr[allr.dataset == ds]
            r = s[s.setting == "random"].iloc[0]
            t = s[s.setting == "temporal"].iloc[0]
            log(f"\n{ds}")
            log(
                f"  AUROC falls        {r['AUROC']:.3f} -> {t['AUROC']:.3f} "
                f"({t['AUROC']-r['AUROC']:+.3f})"
            )
            log(
                f"  ECE worsens        {r['ECE']:.3f} -> {t['ECE']:.3f} "
                f"({t['ECE']-r['ECE']:+.3f}, "
                f"{t['ECE']/r['ECE']:.1f}x)"
            )
            log(f"  calibration slope  {r['calib_slope']:.3f} -> " f"{t['calib_slope']:.3f}")
            log(
                f"  MCC@0.5 falls      {r['MCC@0.5']:.3f} -> {t['MCC@0.5']:.3f} "
                f"({t['MCC@0.5']-r['MCC@0.5']:+.3f})"
            )

        (RES / "calibration_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
        log(f"\nsaved: {RES/'calibration_results.csv'}")
        log(f"      {RES/'calibration_summary.txt'}")


if __name__ == "__main__":
    main()
