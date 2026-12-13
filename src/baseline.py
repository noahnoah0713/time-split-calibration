"""
DILIrank 2.0 - the first pass.
- SMILES standardisation (salts stripped, neutralised, duplicates removed)
- ECFP4 fingerprints plus RDKit descriptors
- random 5-fold CV against Bemis-Murcko scaffold 5-fold CV

Usage:
    python src/baseline.py

Outputs:
    data/processed/dilirank2_clean.csv     the standardised data
    results/baseline_results.csv           the performance summary
    results/baseline_per_fold.csv          one row per fold
"""

import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

SEED = 42
N_FOLDS = 5


# ------------------------------------------------------------ standardisation
def standardize(smi: str):
    """Strip the salts and return the largest organic fragment."""
    if not isinstance(smi, str) or not smi:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if not frags:
        return None
    # The fragment with the most atoms among those that hold a carbon. With no
    # carbon fragment at all the compound is inorganic, a metal complex or a
    # radiodiagnostic, and is dropped. An earlier version took the largest
    # fragment regardless, which turned ferumoxytol into [O-2] and cisplatin
    # into [Cl][Pt][Cl] - structures a Morgan fingerprint cannot speak about.
    organic = [f for f in frags if any(a.GetSymbol() == "C" for a in f.GetAtoms())]
    if not organic:
        return None
    best = max(organic, key=lambda m: m.GetNumHeavyAtoms())
    try:
        return Chem.MolToSmiles(best)
    except Exception:
        return None


def featurize(smiles_list):
    """ECFP4 (2048 bits) plus six physicochemical descriptors."""
    fps, desc = [], []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        fps.append(np.array(fp, dtype=np.int8))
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


def scaffold_of(smi: str) -> str:
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smiles=smi, includeChirality=False)
    except Exception:
        return ""


def scaffold_folds(smiles_list, n_folds=N_FOLDS):
    """Assign scaffold groups largest first into the smallest fold (the DeepChem way)."""
    groups = defaultdict(list)
    for i, smi in enumerate(smiles_list):
        groups[scaffold_of(smi)].append(i)
    ordered = sorted(groups.values(), key=len, reverse=True)
    folds = [[] for _ in range(n_folds)]
    for grp in ordered:
        folds.sort(key=len)
        folds[0].extend(grp)
    return folds


# ------------------------------------------------------------------ evaluation
def evaluate(y_true, y_prob, thr=0.5):
    y_pred = (y_prob >= thr).astype(int)
    return {
        "AUROC": roc_auc_score(y_true, y_prob),
        "AUPRC": average_precision_score(y_true, y_prob),
        "BalAcc": balanced_accuracy_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "Acc": accuracy_score(y_true, y_pred),
    }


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


def run_cv(X, y, folds, name):
    rows = []
    for k, test_idx in enumerate(folds, 1):
        test_idx = np.array(test_idx)
        train_idx = np.setdiff1d(np.arange(len(y)), test_idx)
        if len(np.unique(y[test_idx])) < 2:
            print(f"  [{name}] fold {k}: one class only - skipped")
            continue
        m = make_model().fit(X[train_idx], y[train_idx])
        prob = m.predict_proba(X[test_idx])[:, 1]
        r = evaluate(y[test_idx], prob)
        r.update(split=name, fold=k, n_test=len(test_idx), pos_rate=float(y[test_idx].mean()))
        rows.append(r)
        print(
            f"  [{name}] fold {k}: AUROC {r['AUROC']:.3f} | "
            f"MCC {r['MCC']:.3f} | n={len(test_idx)}"
        )
    return rows


# ------------------------------------------------------------------ main
def main():
    df = pd.read_csv(PROC / "dilirank2_with_smiles.csv")
    print(f"input: {len(df)} rows")

    # keep only the rows with a binary label and a SMILES
    df = df.dropna(subset=["y", "smiles_raw"]).copy()
    print(f"with a binary label and a SMILES: {len(df)} rows")

    # standardisation
    df["smiles"] = df["smiles_raw"].apply(standardize)
    df = df.dropna(subset=["smiles"])
    print(f"passed standardisation: {len(df)} rows")

    # deduplicate on the InChIKey skeleton (first 14 characters)
    df["ikey14"] = df["smiles"].apply(
        lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] if Chem.MolFromSmiles(s) else None
    )
    before = len(df)
    df = df.drop_duplicates(subset=["ikey14"], keep="first")
    print(f"deduplicated: {before} -> {len(df)} rows ({before - len(df)} removed)")

    df = df.reset_index(drop=True)
    y = df["y"].astype(int).values
    print(
        f"\nfinal dataset: N={len(df)}, "
        f"positive={y.sum()} ({y.mean():.1%}), negative={len(y)-y.sum()}"
    )

    df.to_csv(PROC / "dilirank2_clean.csv", index=False)

    print("\nextracting features...")
    X = featurize(df["smiles"].tolist())
    print(f"feature matrix: {X.shape}")

    # scaffold counts
    scafs = df["smiles"].apply(scaffold_of)
    print(
        f"unique scaffolds: {scafs.nunique()} "
        f"(appearing once: {(scafs.value_counts() == 1).sum()})"
    )

    all_rows = []

    print("\n--- random 5-fold CV ---")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rand_folds = [te for _, te in skf.split(X, y)]
    all_rows += run_cv(X, y, rand_folds, "random")

    print("\n--- scaffold 5-fold CV ---")
    scaf_folds = scaffold_folds(df["smiles"].tolist(), N_FOLDS)
    all_rows += run_cv(X, y, scaf_folds, "scaffold")

    per_fold = pd.DataFrame(all_rows)
    per_fold.to_csv(RES / "baseline_per_fold.csv", index=False)

    metrics = ["AUROC", "AUPRC", "BalAcc", "MCC", "F1", "Acc"]
    summary = per_fold.groupby("split")[metrics].agg(["mean", "std"]).round(3)
    summary.to_csv(RES / "baseline_results.csv")

    print("\n" + "=" * 60)
    print("summary (mean +/- standard deviation)")
    print("=" * 60)
    for split in ["random", "scaffold"]:
        sub = per_fold[per_fold.split == split]
        if len(sub) == 0:
            continue
        print(f"\n[{split}]")
        for m in metrics:
            print(f"  {m:8s} {sub[m].mean():.3f} ± {sub[m].std():.3f}")

    if {"random", "scaffold"} <= set(per_fold.split):
        print("\n" + "-" * 60)
        print("gap between the designs (random - scaffold)")
        for m in metrics:
            d = (
                per_fold[per_fold.split == "random"][m].mean()
                - per_fold[per_fold.split == "scaffold"][m].mean()
            )
            print(f"  {m:8s} {d:+.3f}")

    print(f"\nsaved: {RES / 'baseline_results.csv'}")
    print(f"      {RES / 'baseline_per_fold.csv'}")


if __name__ == "__main__":
    main()
