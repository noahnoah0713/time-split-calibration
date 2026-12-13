"""
Split strategies side by side (for Fig 1a): random 5-fold CV, scaffold 5-fold
CV and the time split.

Why this is separate from baseline.py:
  baseline.py cross-validates the 870 DILIrank compounds from before approval
  years were matched, and does not touch DICTrank at all. So the 'random' bar
  of Fig 1a (CV on 870) and the 'time split' bar (806) came from different
  data, and the DICTrank random bar came from somewhere else again (the null
  mean of the permutation test).

  This script evaluates all three splits with one procedure, on the set that
  the time split actually used for both datasets (DILIrank 806, DICTrank 953).
  The three bars of Fig 1a therefore come from the same compounds, the same
  model and the same features.

Usage:
    python src/baseline_cv.py

Output:
    results/baseline_cv_per_fold.csv   per fold, plus the time-split rows
    results/baseline_cv_summary.txt
"""

import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

SEED, CUTOFF = 42, 2010
N_FOLDS = 5
N_BINS = 10
N_BOOT = 1000

rng = np.random.default_rng(SEED)
log_lines = []


def log(m=""):
    print(m)
    log_lines.append(str(m))


# --------------------------------------------- features (as in the main analysis)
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


def ece(y, p, n_bins=N_BINS):
    edges = np.linspace(0, 1, n_bins + 1)
    tot = 0.0
    for i in range(n_bins):
        hi = p <= 1 if i == n_bins - 1 else p < edges[i + 1]
        m = (p >= edges[i]) & hi
        if m.sum():
            tot += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
    return tot


def boot_ci_auc(y, p, n=N_BOOT):
    vals = []
    idx = np.arange(len(y))
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[s])) < 2:
            continue
        vals.append(roc_auc_score(y[s], p[s]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# --------------------------------------------- scaffolds (as in baseline.py)
def scaffold_of(smi):
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smiles=smi, includeChirality=False)
    except Exception:
        return ""


def scaffold_folds(smiles_list, n_folds=N_FOLDS):
    groups = defaultdict(list)
    for i, smi in enumerate(smiles_list):
        groups[scaffold_of(smi)].append(i)
    ordered = sorted(groups.values(), key=len, reverse=True)
    folds = [[] for _ in range(n_folds)]
    for grp in ordered:
        folds.sort(key=len)
        folds[0].extend(grp)
    return folds


def load(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    return df.reset_index(drop=True)


def run_cv(X, y, folds, dataset, split):
    rows = []
    for k, test_idx in enumerate(folds, 1):
        test_idx = np.array(test_idx)
        train_idx = np.setdiff1d(np.arange(len(y)), test_idx)
        if len(np.unique(y[test_idx])) < 2:
            log(f"    [{split}] fold {k}: one class only - skipped")
            continue
        m = make_model().fit(X[train_idx], y[train_idx])
        p = m.predict_proba(X[test_idx])[:, 1]
        rows.append(
            {
                "dataset": dataset,
                "split": split,
                "fold": k,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "pos_rate": float(y[test_idx].mean()),
                "AUROC": roc_auc_score(y[test_idx], p),
                "ECE": ece(y[test_idx], p),
                "auroc_lo": np.nan,
                "auroc_hi": np.nan,
            }
        )
    return rows


def run_dataset(name, path):
    if not path.exists():
        log(f"  {name} skipped: {path.name} missing")
        return []
    df = load(path)
    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values

    log("=" * 68)
    log(f"{name}   ({len(df)} compounds - the set the time split used)")
    log("=" * 68)

    scafs = pd.Series([scaffold_of(s) for s in df["smiles"]])
    log(f"  {scafs.nunique()} distinct scaffolds ({(scafs.value_counts()==1).sum()} seen once)")

    rows = []

    # 1) random 5-fold
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rows += run_cv(X, y, [te for _, te in skf.split(X, y)], name, "random_cv")

    # 2) scaffold 5-fold
    rows += run_cv(X, y, scaffold_folds(df["smiles"].tolist()), name, "scaffold_cv")

    # 3) time split (one split, bootstrap CI)
    tr, te = yr < CUTOFF, yr >= CUTOFF
    m = make_model().fit(X[tr], y[tr])
    p = m.predict_proba(X[te])[:, 1]
    lo, hi = boot_ci_auc(y[te], p)
    rows.append(
        {
            "dataset": name,
            "split": "temporal",
            "fold": np.nan,
            "n_train": int(tr.sum()),
            "n_test": int(te.sum()),
            "pos_rate": float(y[te].mean()),
            "AUROC": roc_auc_score(y[te], p),
            "ECE": ece(y[te], p),
            "auroc_lo": lo,
            "auroc_hi": hi,
        }
    )

    d = pd.DataFrame(rows)
    log(f"\n  {'split':14s} {'AUROC':>16s} {'ECE':>16s}")
    log("  " + "-" * 48)
    for sp in ["random_cv", "scaffold_cv", "temporal"]:
        s = d[d.split == sp]
        if not len(s):
            continue
        if sp == "temporal":
            r = s.iloc[0]
            log(f"  {sp:14s} {r.AUROC:8.4f} [{r.auroc_lo:.3f}-{r.auroc_hi:.3f}] " f"{r.ECE:10.4f}")
        else:
            log(
                f"  {sp:14s} {s.AUROC.mean():8.4f} ± {s.AUROC.std(ddof=1):.4f}   "
                f"{s.ECE.mean():8.4f} ± {s.ECE.std(ddof=1):.4f}"
            )
    log()
    return rows


def main():
    log("Split strategies, both datasets under one procedure")
    log("(random 5-fold CV / Bemis-Murcko scaffold 5-fold CV / time split)\n")

    rows = []
    rows += run_dataset("DILIrank", PROC / "dilirank2_with_year.csv")
    rows += run_dataset("DICTrank", PROC / "dictrank_processed.csv")

    if not rows:
        log("data file missing")
        return

    out = pd.DataFrame(rows)
    out.to_csv(RES / "baseline_cv_per_fold.csv", index=False)

    log("=" * 68)
    log("summary (the values that go into Fig 1a)")
    log("=" * 68)
    log(f"{'dataset':12s} {'split':14s} {'AUROC':>10s} {'+-SD/CI':>18s}")
    for ds in out.dataset.unique():
        for sp in ["random_cv", "scaffold_cv", "temporal"]:
            s = out[(out.dataset == ds) & (out.split == sp)]
            if not len(s):
                continue
            if sp == "temporal":
                r = s.iloc[0]
                log(
                    f"{ds:12s} {sp:14s} {r.AUROC:10.4f} "
                    f"{'[' + format(r.auroc_lo, '.3f') + '-' + format(r.auroc_hi, '.3f') + ']':>18s}"
                )
            else:
                log(
                    f"{ds:12s} {sp:14s} {s.AUROC.mean():10.4f} "
                    f"{'±' + format(s.AUROC.std(ddof=1), '.4f'):>18s}"
                )

    (RES / "baseline_cv_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'baseline_cv_per_fold.csv'}")
    log(f"      {RES/'baseline_cv_summary.txt'}")


if __name__ == "__main__":
    main()
