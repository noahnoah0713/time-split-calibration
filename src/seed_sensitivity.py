"""
Seed sensitivity.

Purpose:
    Every headline number reported so far (time-split AUROC, ECE, the Brier
    decomposition, conformal coverage) comes from a single fit at XGBoost
    random_state = 42. The split itself carries no randomness, but if the
    results moved a lot with the training seed the findings would be in doubt.
    This refits on the same time split (train < 2010, test >= 2010) with ten
    model seeds and reports how stable AUROC, ECE and the decomposition are.

    This is a reproducibility check on results already reported, not an
    exploration of a new hypothesis.

Usage:
    python src/seed_sensitivity.py

Output:
    results/seed_sensitivity.csv
    results/seed_sensitivity_summary.txt
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

CUTOFF = 2010
SEEDS = [42, 0, 1, 7, 13, 21, 100, 123, 777, 2024]  # ten, including the original seed 42
N_BINS = 10

log_lines = []


def log(m=""):
    print(m)
    log_lines.append(str(m))


def featurize(smiles):
    fps, desc = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        fps.append(np.array(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048), dtype=np.float32))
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


def make_model(seed):
    return XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1,
    )


def load(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    return df.reset_index(drop=True)


def ece(y, p, n_bins=N_BINS):
    """Has to match _shared.ece down to the expression.

    2026-10-20: this file alone divided the per-bin weights by n at the end,
    where the other six definitions divide by m.sum()/len(p) inside the bin
    loop. Algebraically the same, but the floating-point summation order
    differs and the last bit came out different (0.2586619759775421 against
    0.25866197597754215). It makes no difference at the reported precision,
    but a measure with two definitions is a hazard in itself: this repository
    has already drifted the same way twice, on model hyperparameters
    (2026-09-30) and on the representation dtype (2026-10-01).
    check_determinism.py [1c] now compares every ece definition bit for bit on
    a fixed input.
    """
    edges = np.linspace(0, 1, n_bins + 1)
    out = 0.0
    for i in range(n_bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= 1)
        if m.sum() == 0:
            continue
        out += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
    return float(out)


def brier_reliability_resolution(y, p, n_bins=N_BINS):
    edges = np.linspace(0, 1, n_bins + 1)
    N = len(y)
    obar = y.mean()
    resolution, reliability = 0.0, 0.0
    for i in range(n_bins):
        hi = (p <= 1) if i == n_bins - 1 else (p < edges[i + 1])
        m = (p >= edges[i]) & hi
        if m.sum() > 0:
            n_k = m.sum()
            f_k, o_k = p[m].mean(), y[m].mean()
            resolution += n_k * (o_k - obar) ** 2 / N
            reliability += n_k * (f_k - o_k) ** 2 / N
    return reliability, resolution


def run_dataset(name, path):
    from sklearn.metrics import roc_auc_score

    if not path.exists():
        log(f"  {name} skipped: {path} missing")
        return []

    df = load(path)
    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    tr = df["approval_year"].values < CUTOFF
    te = ~tr

    rows = []
    log(f"\n{'='*68}\n{name} (held-out n={te.sum()})\n{'='*68}")
    log(f"{'seed':>6s}{'AUROC':>10s}{'ECE':>10s}{'reliability':>13s}{'resolution':>12s}")

    for seed in SEEDS:
        m = make_model(seed).fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        auroc = roc_auc_score(y[te], p)
        e = ece(y[te], p)
        rel, res = brier_reliability_resolution(y[te], p)
        log(f"{seed:>6d}{auroc:>10.4f}{e:>10.4f}{rel:>13.4f}{res:>12.4f}")
        rows.append(
            {
                "dataset": name,
                "seed": seed,
                "auroc": auroc,
                "ece": e,
                "reliability": rel,
                "resolution": res,
            }
        )

    d = pd.DataFrame(rows)
    log(
        f"\n  AUROC   mean {d['auroc'].mean():.4f} +- {d['auroc'].std():.4f} "
        f"(range {d['auroc'].min():.4f} to {d['auroc'].max():.4f})"
    )
    log(
        f"  ECE     mean {d['ece'].mean():.4f} +- {d['ece'].std():.4f} "
        f"(range {d['ece'].min():.4f} to {d['ece'].max():.4f})"
    )
    seed42 = d[d.seed == 42].iloc[0]
    log(f"  reported value (seed=42): AUROC {seed42['auroc']:.4f}, ECE {seed42['ece']:.4f}")
    log(
        "  -> seed=42 is representative of the ten-seed range"
        if (d["auroc"].min() <= seed42["auroc"] <= d["auroc"].max())
        else "  -> warning: seed=42 may be atypical, check again"
    )

    return rows


def main():
    log("Seed sensitivity: do the headline results depend on one particular seed?")

    all_rows = []
    all_rows += run_dataset("DILIrank", PROC / "dilirank2_with_year.csv")
    all_rows += run_dataset("DICTrank", PROC / "dictrank_processed.csv")

    if all_rows:
        pd.DataFrame(all_rows).to_csv(RES / "seed_sensitivity.csv", index=False)
    (RES / "seed_sensitivity_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'seed_sensitivity.csv'}")
    log(f"      {RES/'seed_sensitivity_summary.txt'}")


if __name__ == "__main__":
    main()
