"""
Murphy decomposition of the Brier score - cut-off year sensitivity.

Purpose:
    §5 (robustness.py) found that the AUROC gap moves about with the cut-off
    year (0.010 to 0.098) while the ECE ratio stays put (1.8 to 3.3). This
    script asks the same question of the Brier decomposition: is the share of
    the loss carried by calibration stable across cut-offs?

    The method is the one in brier_decomposition.py, repeated at CUTOFF =
    2005, 2010 and 2015. It is a repetition of an existing analysis rather
    than a new one, which is why it lives in its own file.

Usage:
    python src/brier_decomposition_cutoff.py

Output:
    results/brier_decomposition_cutoff.csv
    results/brier_decomposition_cutoff_summary.txt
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

SEED = 42
CUTOFFS = [2005, 2010, 2015]
N_BINS = 10
N_REPEATS = 20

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


def bin_table(y, p, n_bins=N_BINS):
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        hi = (p <= 1) if i == n_bins - 1 else (p < edges[i + 1])
        m = (p >= edges[i]) & hi
        if m.sum() > 0:
            rows.append((p[m].mean(), y[m].mean(), int(m.sum())))
    return rows


def murphy_decomposition(bins):
    N = sum(n for _, _, n in bins)
    obar = sum(o * n for _, o, n in bins) / N
    uncertainty = obar * (1 - obar)
    resolution = sum(n * (o - obar) ** 2 for _, o, n in bins) / N
    reliability = sum(n * (f - o) ** 2 for f, o, n in bins) / N
    bs = uncertainty - resolution + reliability
    return dict(
        N=N,
        obar=obar,
        uncertainty=uncertainty,
        resolution=resolution,
        reliability=reliability,
        brier_approx=bs,
    )


def get_temporal_probs(df, cutoff, X, y):
    tr = df["approval_year"].values < cutoff
    te = ~tr
    if tr.sum() < 30 or te.sum() < 30:
        return None
    m = make_model().fit(X[tr], y[tr])
    p = m.predict_proba(X[te])[:, 1]
    return y[te], p


def get_random_splits(X, y, n_test):
    """N_REPEATS random splits, returning (y, p) for each one.

    As in brier_decomposition.py, each repeat is decomposed on its own and the
    decompositions are averaged rather than pooled. Measuring at the same
    sample size as the time split makes the small-sample upward bias of
    reliability act in the same direction on both sides.
    """
    out = []
    rng = np.random.default_rng(SEED)
    for i in range(N_REPEATS):
        idx = rng.permutation(len(y))
        te_idx, tr_idx = idx[:n_test], idx[n_test:]
        m = make_model().fit(X[tr_idx], y[tr_idx])
        p = m.predict_proba(X[te_idx])[:, 1]
        out.append((y[te_idx], p))
    return out


def run_dataset(name, path):
    if not path.exists():
        log(f"  {name} skipped: {path} missing")
        return []

    df = load(path)
    X = featurize(df["smiles"].tolist())
    y = df["y"].values

    rows = []
    log(f"\n{'='*72}\n{name}\n{'='*72}")
    log(
        f"{'cutoff':>6s}{'held-out n':>8s}{'random %(resolution)':>20s}"
        f"{'random %(reliability)':>20s}{'time %(resolution)':>18s}"
        f"{'time %(reliability)':>18s}"
    )

    for cutoff in CUTOFFS:
        res_t = get_temporal_probs(df, cutoff, X, y)
        if res_t is None:
            log(f"  cutoff {cutoff}: too few compounds, skipped")
            continue
        y_t, p_t = res_t
        splits = get_random_splits(X, y, n_test=len(y_t))

        dt = murphy_decomposition(bin_table(y_t, p_t))
        _per = [murphy_decomposition(bin_table(yy, pp)) for yy, pp in splits]
        dr = {
            k: float(np.mean([d[k] for d in _per]))
            for k in ("N", "obar", "uncertainty", "resolution", "reliability", "brier_approx")
        }

        d_resolution = dr["resolution"] - dt["resolution"]
        d_reliability = dt["reliability"] - dr["reliability"]
        total = d_resolution + d_reliability
        pct_res = 100 * d_resolution / total if total > 0 else np.nan
        pct_rel = 100 * d_reliability / total if total > 0 else np.nan

        log(f"{cutoff:>6d}{len(y_t):>8d}{pct_res:>20.1f}{pct_rel:>20.1f}" f"{'':>18s}{'':>18s}")
        log(
            f"  -> of the loss in Brier, reliability carries {pct_rel:.1f}%, "
            f"resolution carries {pct_res:.1f}% "
            f"(ratio {d_reliability/d_resolution if d_resolution>0 else float('inf'):.2f})"
        )

        rows.append(
            {
                "dataset": name,
                "cutoff": cutoff,
                "n_test": len(y_t),
                "resolution_random_mean": dr["resolution"],
                "resolution_temporal": dt["resolution"],
                "reliability_random_mean": dr["reliability"],
                "reliability_temporal": dt["reliability"],
                "brier_random_mean": dr["brier_approx"],
                "brier_temporal": dt["brier_approx"],
                "pct_from_resolution": pct_res,
                "pct_from_reliability": pct_rel,
            }
        )

    if rows:
        pcts = [r["pct_from_reliability"] for r in rows]
        log(
            f"\n  calibration share across cut-offs: {min(pcts):.1f}% to {max(pcts):.1f}% "
            f"(spread {max(pcts)-min(pcts):.1f} pp)"
        )

    return rows


def main():
    log(
        "Brier decomposition, cut-off sensitivity: is the calibration share stable across cut-offs?"
    )
    log(
        "Random baseline = decompose each split, then average (as in the main analysis of brier_decomposition.py)\n"
    )

    all_rows = []
    all_rows += run_dataset("DILIrank", PROC / "dilirank2_with_year.csv")
    all_rows += run_dataset("DICTrank", PROC / "dictrank_processed.csv")

    if all_rows:
        pd.DataFrame(all_rows).to_csv(RES / "brier_decomposition_cutoff.csv", index=False)
    (RES / "brier_decomposition_cutoff_summary.txt").write_text(
        "\n".join(log_lines), encoding="utf-8"
    )
    log(f"\nsaved: {RES/'brier_decomposition_cutoff.csv'}")
    log(f"      {RES/'brier_decomposition_cutoff_summary.txt'}")


if __name__ == "__main__":
    main()
