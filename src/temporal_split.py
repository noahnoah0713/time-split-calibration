"""
DILIrank 2.0 time-split experiment.

The question: how well does a model trained on drugs approved up to 2009
              predict drugs newly approved from 2010?

Confounders controlled: the class balance reverses between the training set
              (65% positive) and the held-out set (31% positive), so
              (a) AUROC is the primary measure, being prevalence-invariant
              (b) the held-out set is also resampled to the training rate
              (c) a random-split control is matched on size and on rate

Usage:
    python src/temporal_split.py

Output:
    results/temporal_results.csv
    results/temporal_detail.csv
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, DataStructs
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

SEED = 42
CUTOFF = 2010  # 2010 onwards = the held-out set
N_BOOT = 1000
N_REPEAT = 20  # repeats for the resampling and the random control

rng = np.random.default_rng(SEED)


def featurize(smiles_list):
    fps, desc = [], []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        fps.append(
            np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048), dtype=np.int8)
        )
        desc.append(
            [
                Descriptors.MolWt(mol),
                Descriptors.MolLogP(mol),
                Descriptors.TPSA(mol),
                Descriptors.NumHDonors(mol),
                Descriptors.NumHAcceptors(mol),
                Descriptors.NumRotatableBonds(mol),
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


def evaluate(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return {
        "AUROC": roc_auc_score(y, p),
        "AUPRC": average_precision_score(y, p),
        "BalAcc": balanced_accuracy_score(y, pred),
        "MCC": matthews_corrcoef(y, pred),
        "F1": f1_score(y, pred, zero_division=0),
    }


def boot_ci(y, p, n=N_BOOT):
    """Bootstrap 95% confidence interval for AUROC."""
    vals = []
    idx = np.arange(len(y))
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[s])) < 2:
            continue
        vals.append(roc_auc_score(y[s], p[s]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def tanimoto_stats(train_smi, test_smi):
    """Nearest-neighbour similarity to the training set for each held-out molecule."""
    tr = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048) for s in train_smi]
    out = []
    for s in test_smi:
        fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048)
        out.append(max(DataStructs.BulkTanimotoSimilarity(fp, tr)))
    return np.array(out)


def main():
    df = pd.read_csv(PROC / "dilirank2_with_year.csv")
    df = df.dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    print(f"compounds analysed: {len(df)} (approval year, SMILES and label all present)\n")

    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values

    tr_m = yr < CUTOFF
    te_m = ~tr_m
    Xtr, ytr = X[tr_m], y[tr_m]
    Xte, yte = X[te_m], y[te_m]

    print(f"train (to {CUTOFF-1}): N={len(ytr)}, positive {ytr.mean():.1%}")
    print(f"held out ({CUTOFF} on): N={len(yte)}, positive {yte.mean():.1%}\n")

    rows = []

    # ---------------------------------------------------- 1. time split (the main run)
    print("--- 1. time split ---")
    model = make_model().fit(Xtr, ytr)
    prob = model.predict_proba(Xte)[:, 1]
    r = evaluate(yte, prob)
    lo, hi = boot_ci(yte, prob)
    print(f"  AUROC {r['AUROC']:.3f}  [95% CI {lo:.3f}-{hi:.3f}]")
    print(f"  MCC   {r['MCC']:.3f} | BalAcc {r['BalAcc']:.3f} | AUPRC {r['AUPRC']:.3f}")
    rows.append(
        {
            **r,
            "setting": "temporal",
            "n_test": len(yte),
            "pos_rate": float(yte.mean()),
            "auroc_lo": lo,
            "auroc_hi": hi,
        }
    )

    # -------------------------------- 2. held-out set resampled to the training rate
    print(f"\n--- 2. held-out set resampled to the training rate ({ytr.mean():.1%}) ---")
    pos_i = np.where(yte == 1)[0]
    neg_i = np.where(yte == 0)[0]
    target = ytr.mean()
    n_pos = len(pos_i)
    n_neg_needed = int(round(n_pos * (1 - target) / target))
    accs = []
    if n_neg_needed <= len(neg_i):
        for _ in range(N_REPEAT):
            sel = np.concatenate([pos_i, rng.choice(neg_i, n_neg_needed, replace=False)])
            accs.append(evaluate(yte[sel], prob[sel]))
        m = {k: np.mean([a[k] for a in accs]) for k in accs[0]}
        s = {k: np.std([a[k] for a in accs]) for k in accs[0]}
        print(
            f"  AUROC {m['AUROC']:.3f} ± {s['AUROC']:.3f}  "
            f"(n={n_pos + n_neg_needed}, positive {target:.1%})"
        )
        print(f"  MCC   {m['MCC']:.3f} ± {s['MCC']:.3f} | BalAcc {m['BalAcc']:.3f}")
        rows.append(
            {
                **m,
                "setting": "temporal_rebalanced",
                "n_test": n_pos + n_neg_needed,
                "pos_rate": target,
                "auroc_lo": None,
                "auroc_hi": None,
            }
        )
    else:
        print("  too few negatives, skipped")

    # ------------------------- 3. random control (the same size as the time split)
    print(f"\n--- 3. random-split control (same size n={len(yte)}, {N_REPEAT} repeats) ---")
    accs = []
    for i in range(N_REPEAT):
        r_ = np.random.default_rng(SEED + i)
        idx = r_.permutation(len(y))
        te_i, tr_i = idx[: len(yte)], idx[len(yte) :]
        if len(np.unique(y[te_i])) < 2:
            continue
        m_ = make_model().fit(X[tr_i], y[tr_i])
        p_ = m_.predict_proba(X[te_i])[:, 1]
        accs.append(evaluate(y[te_i], p_))
    m = {k: np.mean([a[k] for a in accs]) for k in accs[0]}
    s = {k: np.std([a[k] for a in accs]) for k in accs[0]}
    print(f"  AUROC {m['AUROC']:.3f} ± {s['AUROC']:.3f}")
    print(f"  MCC   {m['MCC']:.3f} ± {s['MCC']:.3f} | BalAcc {m['BalAcc']:.3f}")
    rows.append(
        {
            **m,
            "setting": "random_matched",
            "n_test": len(yte),
            "pos_rate": float(y.mean()),
            "auroc_lo": None,
            "auroc_hi": None,
        }
    )

    # ---------------------------------------------------- 4. chemical-space shift
    print("\n--- 4. chemical-space shift ---")
    sim = tanimoto_stats(df.loc[tr_m, "smiles"].tolist(), df.loc[te_m, "smiles"].tolist())
    print(
        f"  nearest-neighbour Tanimoto to the training set: median {np.median(sim):.3f}, "
        f"mean {sim.mean():.3f}"
    )
    print(
        f"  similarity < 0.4 (extrapolation): {(sim < 0.4).sum()}/{len(sim)} "
        f"({(sim < 0.4).mean():.1%})"
    )

    # performance by similarity band
    print("\n  AUROC by similarity band:")
    for lo_, hi_ in [(0, 0.3), (0.3, 0.4), (0.4, 0.6), (0.6, 1.01)]:
        m_ = (sim >= lo_) & (sim < hi_)
        if m_.sum() >= 20 and len(np.unique(yte[m_])) == 2:
            print(
                f"    [{lo_:.1f}-{hi_:.1f}) n={m_.sum():3d}  "
                f"AUROC {roc_auc_score(yte[m_], prob[m_]):.3f}"
            )
        elif m_.sum() > 0:
            print(f"    [{lo_:.1f}-{hi_:.1f}) n={m_.sum():3d}  (too few)")

    # ---------------------------------------------------- save and summarise
    out = pd.DataFrame(rows)
    out.to_csv(RES / "temporal_results.csv", index=False)

    det = df.loc[te_m, ["LTKBID", "CompoundName", "approval_year", "y"]].copy()
    det["prob"] = prob
    det["nn_tanimoto"] = sim
    det.to_csv(RES / "temporal_detail.csv", index=False)

    print("\n" + "=" * 58)
    print("the comparison that matters")
    print("=" * 58)
    t = out[out.setting == "temporal"].iloc[0]
    rnd = out[out.setting == "random_matched"].iloc[0]
    print(f"  random split  AUROC {rnd['AUROC']:.3f}")
    print(
        f"  time split    AUROC {t['AUROC']:.3f}  " f"[CI {t['auroc_lo']:.3f}-{t['auroc_hi']:.3f}]"
    )
    print(f"  gap (dAUROC)        {rnd['AUROC'] - t['AUROC']:+.3f}")
    if "temporal_rebalanced" in set(out.setting):
        rb = out[out.setting == "temporal_rebalanced"].iloc[0]
        print(f"\n  time-split AUROC after matching the rate {rb['AUROC']:.3f}")
        print(
            f"  -> difference before and after {rb['AUROC'] - t['AUROC']:+.3f} "
            f"(the part attributable to class balance)"
        )

    print(f"\nsaved: {RES / 'temporal_results.csv'}")
    print(f"      {RES / 'temporal_detail.csv'}")


if __name__ == "__main__":
    main()
