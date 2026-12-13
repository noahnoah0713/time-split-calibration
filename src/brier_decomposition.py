"""
Murphy decomposition of the Brier score (reliability - resolution + uncertainty).

Purpose:
    Put the claim of §4, that the calibration collapse is larger than the
    loss of discrimination, on the standard decomposition rather than on a
    rhetorical figure ("9% against 39%, more than fourfold").

        BS = reliability - resolution + uncertainty

    - uncertainty : the class uncertainty of the held-out set itself,
                    obar*(1-obar); nothing to do with the model
    - resolution  : how well the model separates different cases (higher is
                    better; the term that corresponds to discrimination)
    - reliability : how closely the predicted probabilities match the observed
                    frequencies (lower is better; the calibration term)

    The change in Brier between the time split and a random split (dBS) is
    split into the change in reliability and the change in resolution, and
    each is reported as a share of the loss.

Usage:
    python src/brier_decomposition.py

Output:
    results/brier_decomposition.csv
    results/brier_decomposition_summary.txt

Note:
    The ECFP4+desc / XGBoost combination is used, as in the other scripts
    (robustness.py and so on).

    The random baseline is computed two ways.

      (A) averaged per split  [the main analysis]
          Each of the N_REPEATS draws is decomposed at the same held-out size
          as the time split, and the terms are averaged. Reliability is
          biased upward by noise at small sample sizes, so a fair comparison
          measures both sides at the same size.

      (B) pooled              [sensitivity]
          All N_REPEATS draws are binned together. Only the random side then
          uses N_REPEATS times as many points, which lowers its reliability
          and overstates the calibration share.

    The calibration share carries a 95% interval from bootstrapping the
    held-out set (N_BOOT draws). That interval covers held-out sampling only
    and holds the random baseline fixed; the variation on the random side is
    reported separately as the standard deviation across splits.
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
N_BINS = 10
N_REPEATS = 20  # random split repeats (as in temporal_split.py)
N_BOOT = 2000  # bootstrap repeats for the interval on the share

log_lines = []


def log(m=""):
    print(m)
    log_lines.append(str(m))


# ------------------------------------------------------------- shared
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
    """Return a list of (f_k, o_k, n_k)."""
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


def get_temporal_probs(df):
    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    tr = df["approval_year"].values < CUTOFF
    te = ~tr
    m = make_model().fit(X[tr], y[tr])
    p = m.predict_proba(X[te])[:, 1]
    return y[te], p


def get_random_splits(df, n_test):
    """N_REPEATS random splits, returning (y, p) for each."""
    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    out = []
    rng = np.random.default_rng(SEED)
    for i in range(N_REPEATS):
        idx = rng.permutation(len(y))
        te_idx, tr_idx = idx[:n_test], idx[n_test:]
        m = make_model().fit(X[tr_idx], y[tr_idx])
        p = m.predict_proba(X[te_idx])[:, 1]
        out.append((y[te_idx], p))
    return out


def shares(rel_r, res_r, rel_t, res_t):
    """Calibration and discrimination shares (%). (nan, nan) if the denominator is <= 0."""
    d_rel = rel_t - rel_r  # the worsening in calibration
    d_res = res_r - res_t  # the loss of discrimination
    tot = d_rel + d_res
    if tot <= 0:
        return np.nan, np.nan, d_res, d_rel
    return 100 * d_rel / tot, 100 * d_res / tot, d_res, d_rel


def boot_share_ci(y_t, p_t, rel_r, res_r, n_boot=N_BOOT, seed=SEED):
    """Bootstrap the held-out set for a 95% interval on the calibration share.

    Note: the random baseline (rel_r, res_r) is held fixed, so this interval
    carries only the uncertainty of held-out sampling, not the uncertainty in
    the choice of random split. The latter is reported separately as the
    standard deviation across splits. State that range as it is in the paper.
    """
    rng = np.random.default_rng(seed)
    n = len(y_t)
    vals = []
    for _ in range(n_boot):
        s = rng.integers(0, n, n)
        d = murphy_decomposition(bin_table(y_t[s], p_t[s]))
        v = shares(rel_r, res_r, d["reliability"], d["resolution"])[0]
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < 100:
        return np.nan, np.nan, len(vals), np.nan
    over = float(np.mean(np.array(vals) > 100))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), len(vals), over)


def run_dataset(name, path):
    if not path.exists():
        log(f"  {name} skipped: {path} missing")
        return None

    df = load(path)
    y_t, p_t = get_temporal_probs(df)
    n_test = y_t.shape[0]
    splits = get_random_splits(df, n_test=n_test)

    dt = murphy_decomposition(bin_table(y_t, p_t))

    # (A) averaged per split - the main analysis
    per = [murphy_decomposition(bin_table(yy, pp)) for yy, pp in splits]
    dr_mean = {
        k: float(np.mean([d[k] for d in per]))
        for k in ("uncertainty", "resolution", "reliability", "brier_approx")
    }
    rel_sd = float(np.std([d["reliability"] for d in per], ddof=1))
    res_sd = float(np.std([d["resolution"] for d in per], ddof=1))

    # (B) pooled - sensitivity
    y_pool = np.concatenate([yy for yy, _ in splits])
    p_pool = np.concatenate([pp for _, pp in splits])
    dr_pool = murphy_decomposition(bin_table(y_pool, p_pool))

    pct_rel_A, pct_res_A, d_res_A, d_rel_A = shares(
        dr_mean["reliability"], dr_mean["resolution"], dt["reliability"], dt["resolution"]
    )
    pct_rel_B, pct_res_B, d_res_B, d_rel_B = shares(
        dr_pool["reliability"], dr_pool["resolution"], dt["reliability"], dt["resolution"]
    )

    lo, hi, n_ok, over100 = boot_share_ci(y_t, p_t, dr_mean["reliability"], dr_mean["resolution"])

    log(f"\n{'='*72}\n{name}   (held-out n={n_test})\n{'='*72}")
    log(f"{'':14s}{'random, split mean':>20s}{'time split':>14s}{'difference':>12s}")
    for k, label in [
        ("uncertainty", "uncertainty"),
        ("resolution", "resolution (discrimination, higher is better)"),
        ("reliability", "reliability (calibration, lower is better)"),
        ("brier_approx", "Brier (approx)"),
    ]:
        log(f"  {label:34s} {dr_mean[k]:>10.4f} {dt[k]:>14.4f} {dt[k]-dr_mean[k]:>+12.4f}")
    log(f"  (SD across random splits: reliability {rel_sd:.4f}, resolution {res_sd:.4f})")

    log("\n  [A] main analysis - against the mean over splits")
    ci = f"[95% CI {lo:.1f}-{hi:.1f}]" if np.isfinite(lo) else "[no CI]"
    log(f"      reliability share    {pct_rel_A:.1f}%  {ci}")
    log(f"      resolution share     {pct_res_A:.1f}%")
    if np.isfinite(over100) and over100 > 0:
        log(
            f"      (the share exceeds 100% in {over100:.1%} of the bootstrap draws - "
            f"resamples where discrimination actually improved, which is why the upper bound passes 100%.)"
        )
    if d_res_A > 0:
        log(f"      calibration/discrimination ratio {d_rel_A/d_res_A:.2f}")

    log(
        f"\n  [B] sensitivity - pooled over {N_REPEATS} draws (the random side has {N_REPEATS}x the points)"
    )
    log(f"      reliability {dr_pool['reliability']:.4f}  resolution {dr_pool['resolution']:.4f}")
    log(f"      calibration {pct_rel_B:.1f}%   discrimination {pct_res_B:.1f}%")
    log(f"      -> pooling reports the calibration share {pct_rel_B-pct_rel_A:+.1f} pp higher")

    return {
        "dataset": name,
        "N_temporal": dt["N"],
        "N_random_pooled": dr_pool["N"],
        "n_repeats": N_REPEATS,
        "resolution_temporal": dt["resolution"],
        "reliability_temporal": dt["reliability"],
        "brier_temporal": dt["brier_approx"],
        # (A) the main analysis
        "resolution_random_mean": dr_mean["resolution"],
        "reliability_random_mean": dr_mean["reliability"],
        "brier_random_mean": dr_mean["brier_approx"],
        "reliability_random_sd": rel_sd,
        "resolution_random_sd": res_sd,
        "d_resolution_A": d_res_A,
        "d_reliability_A": d_rel_A,
        "pct_from_reliability_A": pct_rel_A,
        "pct_from_resolution_A": pct_res_A,
        "pct_reliability_A_lo": lo,
        "pct_reliability_A_hi": hi,
        "n_boot_ok": n_ok,
        "frac_boot_over_100": over100,
        # (B) sensitivity
        "resolution_random_pooled": dr_pool["resolution"],
        "reliability_random_pooled": dr_pool["reliability"],
        "brier_random_pooled": dr_pool["brier_approx"],
        "pct_from_reliability_B": pct_rel_B,
        "pct_from_resolution_B": pct_res_B,
    }


def main():
    log(
        "Murphy decomposition of the Brier score: loss of discrimination against worsening calibration"
    )
    log(
        f"main analysis = mean over random splits (same sample size on both sides), sensitivity = pooled over {N_REPEATS}\n"
    )

    rows = []
    r1 = run_dataset("DILIrank", PROC / "dilirank2_with_year.csv")
    if r1:
        rows.append(r1)
    r2 = run_dataset("DICTrank", PROC / "dictrank_processed.csv")
    if r2:
        rows.append(r2)

    if rows:
        pd.DataFrame(rows).to_csv(RES / "brier_decomposition.csv", index=False)
    (RES / "brier_decomposition_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'brier_decomposition.csv'}")
    log(f"      {RES/'brier_decomposition_summary.txt'}")


if __name__ == "__main__":
    main()
