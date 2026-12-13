"""
Sensitivity of ECE and the Brier decomposition to the number of bins.

Purpose:
    Every headline number reported so far (ECE, the reliability and resolution
    shares of the Murphy decomposition, the 88.7% / 90.7% of §14) was computed
    with N_BINS = 10 equal-width bins. The calibration literature has a
    standing objection that ECE-type measures are sensitive to the number of
    bins and to the binning scheme, equal width against equal frequency
    (Nixon et al. 2019 among others). A small held-out set (DILIrank n = 157)
    makes that worse.

    This is not an exploration of a new hypothesis. It is a robustness check
    that the reported measures do not hang on the choice of binning.

Method:
    Fit the time-split model once (seed = 42, the setting behind the reported
    values) and recompute ECE and the Brier decomposition on those same
    predicted probabilities while varying the bin count (5/10/15/20) and the
    scheme (equal width against equal frequency / quantile).

Usage:
    python src/ece_binning_sensitivity.py

Output:
    results/ece_binning_sensitivity.csv
    results/ece_binning_sensitivity_summary.txt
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

SEED, CUTOFF = 42, 2010
BIN_COUNTS = [5, 10, 15, 20]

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


def load(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    return df.reset_index(drop=True)


def bin_edges_equal_width(p, n_bins):
    return np.linspace(0, 1, n_bins + 1)


def bin_edges_equal_freq(p, n_bins):
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(p, qs)
    edges[0], edges[-1] = 0.0, 1.0
    return np.unique(edges)


def ece_and_decomp(y, p, edges):
    n_bins = len(edges) - 1
    N = len(y)
    obar = y.mean()
    ece_val, resolution, reliability = 0.0, 0.0, 0.0
    for i in range(n_bins):
        hi = (p <= 1) if i == n_bins - 1 else (p < edges[i + 1])
        m = (p >= edges[i]) & hi
        if m.sum() > 0:
            n_k = m.sum()
            f_k, o_k = p[m].mean(), y[m].mean()
            ece_val += n_k * abs(f_k - o_k) / N
            resolution += n_k * (o_k - obar) ** 2 / N
            reliability += n_k * (f_k - o_k) ** 2 / N
    return ece_val, reliability, resolution


def run_dataset(name, path):
    if not path.exists():
        log(f"  {name} skipped: {path} missing")
        return []

    df = load(path)
    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    tr = df["approval_year"].values < CUTOFF
    te = ~tr

    m = make_model().fit(X[tr], y[tr])
    p = m.predict_proba(X[te])[:, 1]
    y_te = y[te]

    rows = []
    log(f"\n{'='*72}\n{name} (held-out n={te.sum()})\n{'='*72}")
    log(f"{'scheme':>10s}{'bins':>8s}{'ECE':>10s}{'reliability':>13s}" f"{'resolution':>12s}")

    for scheme, edge_fn in [
        ("equal width", bin_edges_equal_width),
        ("equal frequency", bin_edges_equal_freq),
    ]:
        for nb in BIN_COUNTS:
            edges = edge_fn(p, nb)
            e, rel, res = ece_and_decomp(y_te, p, edges)
            # shares need a random control to be defined, so only the absolute
            # ECE, reliability and resolution are compared here
            log(f"{scheme:>10s}{nb:>8d}{e:>10.4f}{rel:>13.4f}{res:>12.4f}")
            rows.append(
                {
                    "dataset": name,
                    "scheme": scheme,
                    "n_bins": nb,
                    "ece": e,
                    "reliability": rel,
                    "resolution": res,
                }
            )

    d = pd.DataFrame(rows)
    log(
        f"\n  ECE range (5 to 20 bins, both schemes): "
        f"{d['ece'].min():.4f} ~ {d['ece'].max():.4f}"
    )
    log(f"  reliability range: {d['reliability'].min():.4f} to {d['reliability'].max():.4f}")
    log(f"  resolution range: {d['resolution'].min():.4f} to {d['resolution'].max():.4f}")
    base = d[(d.scheme == "equal width") & (d.n_bins == 10)].iloc[0]
    log(
        f"  reported value (equal width, 10 bins): ECE {base['ece']:.4f}, "
        f"reliability {base['reliability']:.4f}, resolution {base['resolution']:.4f}"
    )
    log(
        "  does reliability still dominate resolution: "
        + (
            "yes (reliability >> resolution under every binning)"
            if d["reliability"].min() > d["resolution"].max()
            else "no - the order can reverse with the binning, check this"
        )
    )

    return rows


def main():
    log("ECE and Brier decomposition: sensitivity to bin count and scheme")

    all_rows = []
    all_rows += run_dataset("DILIrank", PROC / "dilirank2_with_year.csv")
    all_rows += run_dataset("DICTrank", PROC / "dictrank_processed.csv")

    if all_rows:
        pd.DataFrame(all_rows).to_csv(RES / "ece_binning_sensitivity.csv", index=False)
    (RES / "ece_binning_sensitivity_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'ece_binning_sensitivity.csv'}")
    log(f"      {RES/'ece_binning_sensitivity_summary.txt'}")


if __name__ == "__main__":
    main()
