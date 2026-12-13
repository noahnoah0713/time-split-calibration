"""
[supplementary 2] Re-testing the confounding explanations with ECE as the outcome.

The problem:
  The claim of the paper is that what breaks under the time split is
  calibration rather than discrimination. Yet of the three confounding
  explanations, only prevalence has been tested on ECE.
    - prevalence shift  : tested on ECE by prevalence_control.py  (done)
    - label maturity    : censoring.py measures AUROC only        (not done)
    - chemical-space shift : stats_analysis.py measures AUROC only (not done)
  A referee asks directly whether label censoring explains the ECE collapse.

What this script fills in:
  A) the label-maturity controls repeated on ECE and reliability
       A1 truncating the held-out set on exposure (>=8, >=10, >=12 years)
       A2 truncating training and held-out together (a fair comparison)
     Each condition draws a fresh random-split control of the same size and
     reports an ECE ratio. (A different held-out size changes the random ECE
     too, so recomputing is essential.)
  B) ECE by chemical-space similarity band
       The held-out set is stratified by nearest-neighbour Tanimoto and ECE
       and reliability are reported per band. A per-band random control
       cannot be defined, so only the absolute values and the trend are read.
  C) ECE by approval-year window (a proxy for maturity)

Usage:
    python src/calibration_confounders.py [--reps N]

Output:
    results/calibration_confounders.csv
    results/calibration_confounders_summary.txt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from sklearn.metrics import brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _shared as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
RES.mkdir(exist_ok=True)
N_REP_DEFAULT = 20
REF_YEAR = {"DILIrank": 2025, "DICTrank": 2023}  # as in censoring.py
log = S.Log()


def rand_baseline(X, y, n_test, n_rep, target_rate=None):
    """Mean ECE/AUROC/rel/res over random splits of the same size (optionally the same positive rate)."""
    out = {k: [] for k in ("ece", "auroc", "reliability", "resolution", "uncertainty", "brier")}
    for i in range(n_rep):
        r = np.random.default_rng(S.SEED + i)
        idx = r.permutation(len(y))
        ti, ri = idx[:n_test], idx[n_test:]
        if target_rate is not None:
            ti = S.subsample_to_rate(y, ti, target_rate, r)
        if len(np.unique(y[ti])) < 2 or len(np.unique(y[ri])) < 2:
            continue
        m = S.make_model().fit(X[ri], y[ri])
        p = m.predict_proba(X[ti])[:, 1]
        d = S.decompose(y[ti], p)
        out["ece"].append(S.ece(y[ti], p))
        out["auroc"].append(roc_auc_score(y[ti], p))
        out["reliability"].append(d["reliability"])
        out["resolution"].append(d["resolution"])
        out["uncertainty"].append(d["uncertainty"])
        out["brier"].append(brier_score_loss(y[ti], p))
    return {k: float(np.mean(v)) if v else np.nan for k, v in out.items()}


def nn_similarity(smiles_tr, smiles_te):
    """Nearest-neighbour Tanimoto to the training set for each held-out compound."""

    def fp(s):
        return AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048)

    ftr = [fp(s) for s in smiles_tr]
    return np.array([max(DataStructs.BulkTanimotoSimilarity(fp(s), ftr)) for s in smiles_te])


def run(name, path, n_rep):
    df = S.load(path)
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values
    tr, te = S.temporal_masks(df)
    ref = REF_YEAR[name]

    log("=" * 78)
    log(f"{name}   train {tr.sum()} / held out {te.sum()}   label observation ends {ref}")
    log("=" * 78)

    m0 = S.make_model().fit(X[tr], y[tr])
    p_t = m0.predict_proba(X[te])[:, 1]
    yte, prob = y[te], p_t
    base_r = rand_baseline(X, y, int(te.sum()), n_rep)
    base_pm = rand_baseline(X, y, int(te.sum()), n_rep, target_rate=float(y[te].mean()))
    rows = []

    def emit(tag, group, yy, pp, rnd, extra=None, rnd_pm=None):
        d = S.decompose(yy, pp)
        e = S.ece(yy, pp)
        row = dict(
            dataset=name,
            group=group,
            condition=tag,
            n=len(yy),
            pos_rate=float(yy.mean()),
            ece=e,
            auroc=roc_auc_score(yy, pp) if len(np.unique(yy)) > 1 else np.nan,
            reliability=d["reliability"],
            resolution=d["resolution"],
            uncertainty=d["uncertainty"],
            brier=brier_score_loss(yy, pp),
            ece_random=rnd.get("ece", np.nan),
            auroc_random=rnd.get("auroc", np.nan),
            rel_random=rnd.get("reliability", np.nan),
            res_random=rnd.get("resolution", np.nan),
        )
        row["ece_ratio"] = (
            row["ece"] / row["ece_random"]
            if row["ece_random"] and np.isfinite(row["ece_random"])
            else np.nan
        )
        # a control matched on prevalence as well (size + positive rate => uncertainty matches too)
        rp = rnd_pm or {}
        row["ece_random_pm"] = rp.get("ece", np.nan)
        row["auroc_random_pm"] = rp.get("auroc", np.nan)
        row["rel_random_pm"] = rp.get("reliability", np.nan)
        row["res_random_pm"] = rp.get("resolution", np.nan)
        row["ece_ratio_pm"] = (
            row["ece"] / row["ece_random_pm"]
            if row["ece_random_pm"] and np.isfinite(row["ece_random_pm"])
            else np.nan
        )
        dRp = (
            row["reliability"] - row["rel_random_pm"]
            if np.isfinite(row["rel_random_pm"])
            else np.nan
        )
        dSp = (
            row["res_random_pm"] - row["resolution"]
            if np.isfinite(row["res_random_pm"])
            else np.nan
        )
        row["share_reliability_pm"] = (
            100 * dRp / (dRp + dSp) if np.isfinite(dRp) and (dRp + dSp) else np.nan
        )
        dR = row["reliability"] - row["rel_random"] if np.isfinite(row["rel_random"]) else np.nan
        dS = row["res_random"] - row["resolution"] if np.isfinite(row["res_random"]) else np.nan
        row["d_reliability"], row["d_resolution"] = dR, dS
        row["share_reliability"] = 100 * dR / (dR + dS) if np.isfinite(dR) and (dR + dS) else np.nan
        if extra:
            row.update(extra)
        rows.append(row)
        return row

    r0 = emit("T. time split (reference)", "reference", yte, prob, base_r, rnd_pm=base_pm)
    log(f"\n[baseline] time split  n={r0['n']}  positive {r0['pos_rate']:.1%}")
    log(
        f"   ECE {r0['ece']:.4f}  | size-matched random {r0['ece_random']:.4f} "
        f"(ratio {r0['ece_ratio']:.2f})  | size- and prevalence-matched random "
        f"{r0['ece_random_pm']:.4f} (ratio {r0['ece_ratio_pm']:.2f})"
    )
    log(f"   AUROC {r0['auroc']:.4f}")
    log(
        f"   reliability {r0['reliability']:.4f}  resolution {r0['resolution']:.4f}  "
        f"calibration share {r0['share_reliability']:.1f}%"
    )

    # ------------------------------------------------ A1 truncating the held-out set
    log("\n--- A1. truncating the held-out set on exposure (drugs with mature labels only) ---")
    log(
        "    an ECE ratio falling well below the baseline means label censoring contributes to the collapse"
    )
    for min_exp in (8, 10, 12):
        keep = te & (yr <= ref - min_exp)
        n = int(keep.sum())
        if n < 40 or len(np.unique(y[keep])) < 2:
            log(f"    >={min_exp} years: n={n} - too few")
            continue
        pk = m0.predict_proba(X[keep])[:, 1]
        rate_k = float(y[keep].mean())
        rnd = rand_baseline(X, y, n, n_rep)
        rnd_pm = rand_baseline(X, y, n, n_rep, target_rate=rate_k)
        r = emit(
            f"A1 exposure>={min_exp} years",
            "label maturity",
            y[keep],
            pk,
            rnd,
            {"min_exposure": min_exp},
            rnd_pm=rnd_pm,
        )
        log(
            f"    >={min_exp} years: n={n:3d} positive {r['pos_rate']:5.1%}  "
            f"ECE {r['ece']:.4f}  AUROC {r['auroc']:.4f}"
        )
        log(
            f"        size matched       random {r['ece_random']:.4f} "
            f"ratio {r['ece_ratio']:.2f}  calibration share {r['share_reliability']:5.1f}%  "
            f"[{r['ece_ratio']-r0['ece_ratio']:+.2f} against the baseline {r0['ece_ratio']:.2f}]"
        )
        log(
            f"        size+prevalence    random {r['ece_random_pm']:.4f} "
            f"ratio {r['ece_ratio_pm']:.2f}  calibration share "
            f"{r['share_reliability_pm']:5.1f}%  "
            f"[against the baseline {r0['ece_ratio_pm']:.2f}: "
            f"{r['ece_ratio_pm']-r0['ece_ratio_pm']:+.2f}]  <-- prevalence separated out"
        )

    # ------------------------------------------------ A2 truncating both sides
    log("\n--- A2. truncating training and held-out together (a fair comparison) ---")
    for min_exp in (10,):
        trm = tr & (yr <= ref - min_exp)
        tem = te & (yr <= ref - min_exp)
        n = int(tem.sum())
        if n < 40 or trm.sum() < 100 or len(np.unique(y[tem])) < 2:
            log(f"    >={min_exp} years: too few (train {trm.sum()}, held out {n})")
            continue
        mm = S.make_model().fit(X[trm], y[trm])
        pk = mm.predict_proba(X[tem])[:, 1]
        sub = trm | tem
        rate_k = float(y[tem].mean())
        rnd = rand_baseline(X[sub], y[sub], n, n_rep)
        rnd_pm = rand_baseline(X[sub], y[sub], n, n_rep, target_rate=rate_k)
        r = emit(
            f"A2 two-sided cut>={min_exp} years",
            "label maturity",
            y[tem],
            pk,
            rnd,
            {"min_exposure": min_exp},
            rnd_pm=rnd_pm,
        )
        log(
            f"    >={min_exp} years: train {trm.sum()} / held out {n} positive "
            f"{r['pos_rate']:5.1%}  ECE {r['ece']:.4f}  AUROC {r['auroc']:.4f}"
        )
        log(
            f"        size matched       random {r['ece_random']:.4f} "
            f"ratio {r['ece_ratio']:.2f}  calibration share {r['share_reliability']:5.1f}%"
        )
        log(
            f"        size+prevalence    random {r['ece_random_pm']:.4f} "
            f"ratio {r['ece_ratio_pm']:.2f}  calibration share "
            f"{r['share_reliability_pm']:5.1f}%  <-- prevalence separated out"
        )

    # ------------------------------------------------ B ECE by similarity band
    log("\n--- B. ECE by chemical-space similarity band (no per-band random control) ---")
    sim = nn_similarity(df.loc[tr, "smiles"].tolist(), df.loc[te, "smiles"].tolist())
    log(
        f"    held-out nearest-neighbour Tanimoto: median {np.median(sim):.4f}  mean {sim.mean():.4f}"
    )
    for lo, hi in [(0.0, 0.3), (0.3, 0.4), (0.4, 0.6), (0.6, 1.01)]:
        msk = (sim >= lo) & (sim < hi)
        n = int(msk.sum())
        if n < 20 or len(np.unique(yte[msk])) < 2:
            log(f"    [{lo:.1f}-{hi:.1f}) n={n:3d} - too few, not computed")
            continue
        r = emit(f"B similarity [{lo:.1f}-{hi:.1f})", "chemical space", yte[msk], prob[msk], {})
        log(
            f"    [{lo:.1f}-{hi:.1f}) n={n:3d} positive {r['pos_rate']:5.1%}  "
            f"ECE {r['ece']:.4f}  AUROC {r['auroc']:.4f}  "
            f"reliability {r['reliability']:.4f}"
        )
    hi_m = sim >= np.median(sim)
    for tag, msk in [("B similarity upper half", hi_m), ("B similarity lower half", ~hi_m)]:
        if len(np.unique(yte[msk])) < 2:
            continue
        r = emit(tag, "chemical space", yte[msk], prob[msk], {})
        log(
            f"    {tag}: n={r['n']:3d} ECE {r['ece']:.4f}  "
            f"AUROC {r['auroc']:.4f}  reliability {r['reliability']:.4f}"
        )

    # ------------------------------------------------ C ECE by year window
    log("\n--- C. ECE by approval-year window (a proxy for maturity) ---")
    yte_year = yr[te]
    for a, b in [(2010, 2013), (2014, 2017), (2018, 2026)]:
        msk = (yte_year >= a) & (yte_year <= b)
        n = int(msk.sum())
        if n < 20 or len(np.unique(yte[msk])) < 2:
            log(f"    {a}-{b}: n={n} - too few")
            continue
        r = emit(f"C {a}-{b}", "year window", yte[msk], prob[msk], {})
        log(
            f"    {a}-{b}: n={n:3d} positive {r['pos_rate']:5.1%}  "
            f"ECE {r['ece']:.4f}  AUROC {r['auroc']:.4f}  "
            f"reliability {r['reliability']:.4f}"
        )
    log("")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=N_REP_DEFAULT)
    a = ap.parse_args()
    log("Re-testing the confounding explanations on ECE")
    log(f"{a.reps} random control repeats, seed {S.SEED}, cut-off {S.CUTOFF}\n")
    out = []
    for nm, fn in S.DATASETS:
        p = PROC / fn
        if p.exists():
            out.append(run(nm, p, a.reps))
    if not out:
        log("no data")
        return
    df = pd.concat(out, ignore_index=True)
    df.to_csv(RES / "calibration_confounders.csv", index=False)

    log("=" * 78)
    log("how to judge")
    log("=" * 78)
    log("A1/A2 - an ECE ratio approaching 1 once label maturity is controlled means")
    log("        label censoring is the cause of the calibration collapse.")
    log("        A ratio close to the baseline means it does not explain it.")
    log("B/C   - a per-band random control cannot be defined, so there is no ratio.")
    log("        Only the absolute ECE and the reliability trend are read. A clearly")
    log("        lower ECE in the high-similarity bands means chemical-space shift contributes.")
    log("")
    log(
        f"{'dataset':9s} {'condition':22s} {'n':>5s} {'pos':>6s} {'ECE':>8s} "
        f"{'ratio(size)':>10s} {'ratio(+prev)':>12s} {'share(+prev)':>16s}"
    )
    log("-" * 78)

    def g(v, f="{:.2f}"):
        return f.format(v) if np.isfinite(v) else "-"

    for _, r in df.iterrows():
        log(
            f"{r.dataset:9s} {r.condition:22s} {r.n:5d} "
            f"{r.pos_rate:5.1%} {r.ece:8.4f} "
            f"{g(r.ece_ratio):>10s} {g(r.ece_ratio_pm):>12s} "
            f"{g(r.share_reliability_pm, '{:.1f}%'):>16s}"
        )
    log("")
    log("[how to read] 'ratio(+prev)' is the pure effect of controlling maturity. The")
    log(
        "              size-only ratio mixes two effects, because truncation changes the prevalence as well."
    )
    log.save(RES / "calibration_confounders_summary.txt")
    print(f"\nsaved: {RES/'calibration_confounders.csv'}")
    print(f"      {RES/'calibration_confounders_summary.txt'}")


if __name__ == "__main__":
    main()
