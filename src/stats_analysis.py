"""
DILIrank 2.0 time split - statistical tests and stratified analyses.

1) quotes the permutation test (computed by src/permutation_test.py)
2) AUROC difference between the high- and low-similarity subgroups
   (two-sample bootstrap)

   Note: an earlier version called this a DeLong test, which was wrong. The
   DeLong test compares the correlated AUROCs of two models on one sample.
   Here the held-out set is split at the median similarity into two
   non-overlapping subgroups, so DeLong's assumptions do not hold. The code
   always used a two-sample bootstrap and the reported p is a bootstrap p;
   only the name was wrong.
3) statistical tests of the similarity-performance relation (Spearman plus logistic)
4) performance by approval-year window
5) stratification by physicochemical property

Usage:
    python src/stats_analysis.py

Run first:
    python src/permutation_test.py      <- the single source for the permutation test

    This script used to run 200 permutations itself. The same test also sat
    in dictrank_pipeline.py, so the p-values of the two datasets came from
    different points in time, and 0/200 printed as "p = 0.0000". The
    computation moved into permutation_test.py alone and this script quotes
    its result.

Output:
    results/stats_summary.txt
    results/similarity_tests.csv     <- read by the multiple-comparison correction
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, Descriptors
from scipy import stats
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

SEED = 42
CUTOFF = 2010

rng = np.random.default_rng(SEED)
log_lines = []


def log(msg=""):
    print(msg)
    log_lines.append(str(msg))


def featurize(smiles):
    fps, desc = [], []
    for smi in smiles:
        m = Chem.MolFromSmiles(smi)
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


def model():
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


# ------------------------------------------------------------------ main
def main():
    df = pd.read_csv(PROC / "dilirank2_with_year.csv")
    df = df.dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)

    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values
    tr_m = yr < CUTOFF
    te_m = ~tr_m
    n_test = te_m.sum()

    sim_tests = []

    log("=" * 62)
    log("DILIrank 2.0 time split, statistical tests")
    log("=" * 62)
    log(f"{len(df)} in total | train {tr_m.sum()} | held out {n_test}")
    log()

    # the observed time-split performance
    m0 = model().fit(X[tr_m], y[tr_m])
    prob_t = m0.predict_proba(X[te_m])[:, 1]
    auc_t = roc_auc_score(y[te_m], prob_t)
    log(f"[observed] time-split AUROC = {auc_t:.4f}")

    # ---------------------------------------------- 1) permutation test (quoted)
    log()
    log("--- 1) permutation test (quoting src/permutation_test.py) ---")
    ppath = RES / "permutation_test.csv"
    if not ppath.exists():
        raise SystemExit(
            f"[stop] {ppath} does not exist.\n"
            f"        Run python src/permutation_test.py first.\n"
            f"        (That script runs both datasets at once and is the single"
            f" source for this test.)"
        )
    pt = pd.read_csv(ppath)
    row = pt[pt.dataset == "DILIrank"]
    if not len(row):
        raise SystemExit(f"[stop] {ppath} has no DILIrank row.")
    row = row.iloc[0]
    null_mean, null_sd = float(row.null_mean), float(row.null_sd)
    p_perm = float(row.p_permutation)
    if abs(float(row.auroc_temporal) - auc_t) > 5e-4:
        log(
            f"    [note] the time-split AUROC in permutation_test.csv "
            f"({row.auroc_temporal:.4f}) differs from the {auc_t:.4f} computed here. "
            f"Check that both scripts are looking at the same data."
        )
    log(f"    {int(row.n_perm_valid)} random splits (valid)")
    log(f"    null mean {null_mean:.4f} (SD {null_sd:.4f})")
    log(f"    2.5-97.5 percentile: {row.null_p2_5:.4f} - {row.null_p97_5:.4f}")
    log(f"    ΔAUROC = {null_mean - auc_t:+.4f}")
    log(
        f"    p (one-sided, Phipson-Smyth) = {p_perm:.4f}"
        f"   {'*significant*' if p_perm < 0.05 else '(not significant)'}"
    )

    # ------------------------------------- 2) high against low similarity (two-sample bootstrap)
    log()
    log(
        "--- 2) AUROC difference between the high- and low-similarity subgroups "
        "(two-sample bootstrap, 2000 draws) ---"
    )
    tr_fps = [
        AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048)
        for s in df.loc[tr_m, "smiles"]
    ]
    sim = np.array(
        [
            max(
                DataStructs.BulkTanimotoSimilarity(
                    AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048), tr_fps
                )
            )
            for s in df.loc[te_m, "smiles"]
        ]
    )

    yte = y[te_m]
    med = np.median(sim)
    hi, lo = sim >= med, sim < med
    if len(np.unique(yte[hi])) == 2 and len(np.unique(yte[lo])) == 2:
        a_hi = roc_auc_score(yte[hi], prob_t[hi])
        a_lo = roc_auc_score(yte[lo], prob_t[lo])
        log(f"    similarity >= {med:.3f} (n={hi.sum()}): AUROC {a_hi:.4f}")
        log(f"    similarity <  {med:.3f} (n={lo.sum()}): AUROC {a_lo:.4f}")
        log(f"    difference {a_hi - a_lo:+.4f}")
        # independent samples, so a bootstrap test
        diffs = []
        for _ in range(2000):
            ih = rng.choice(np.where(hi)[0], hi.sum(), replace=True)
            il = rng.choice(np.where(lo)[0], lo.sum(), replace=True)
            if len(np.unique(yte[ih])) == 2 and len(np.unique(yte[il])) == 2:
                diffs.append(
                    roc_auc_score(yte[ih], prob_t[ih]) - roc_auc_score(yte[il], prob_t[il])
                )
        diffs = np.array(diffs)
        p_d = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
        log(
            f"    bootstrap p = {p_d:.4f}"
            f"   {'*significant*' if p_d < 0.05 else '(not significant)'}"
        )
        sim_tests.append(
            {
                "dataset": "DILIrank",
                "family": "3_exploratory_subgroup",
                "test": "AUROC difference between the upper and lower similarity halves",
                "n_a": int(hi.sum()),
                "n_b": int(lo.sum()),
                "stat": float(a_hi - a_lo),
                "p": float(p_d),
            }
        )

    # ---------------------------------------------- 3) similarity against accuracy
    log()
    log("--- 3) the relation between similarity and predictive accuracy ---")
    correct_conf = np.where(yte == 1, prob_t, 1 - prob_t)  # probability of the true class
    rho, p_rho = stats.spearmanr(sim, correct_conf)
    log(
        f"    Spearman rho = {rho:+.4f}, p = {p_rho:.4g}"
        f"   {'*significant*' if p_rho < 0.05 else ''}"
    )
    sim_tests.append(
        {
            "dataset": "DILIrank",
            "family": "3_exploratory_subgroup",
            "test": "Spearman between similarity and the probability of the true class",
            "n_a": int(len(sim)),
            "n_b": 0,
            "stat": float(rho),
            "p": float(p_rho),
        }
    )
    log("    (positive = the more similar, the higher the probability of the true class)")

    # ---------------------------------------------- 4) by year window
    log()
    log("--- 4) performance by approval-year window ---")
    te_years = yr[te_m]
    for lo_y, hi_y in [(2010, 2013), (2014, 2017), (2018, 2022)]:
        m_ = (te_years >= lo_y) & (te_years <= hi_y)
        if m_.sum() >= 15 and len(np.unique(yte[m_])) == 2:
            log(
                f"    {lo_y}-{hi_y}: n={m_.sum():3d}, positive {yte[m_].mean():.0%}, "
                f"AUROC {roc_auc_score(yte[m_], prob_t[m_]):.4f}, "
                f"median similarity {np.median(sim[m_]):.3f}"
            )
        else:
            log(f"    {lo_y}-{hi_y}: n={m_.sum():3d} (too few)")

    # ---------------------------------------------- 5) by physicochemical property
    log()
    log("--- 5) stratified by physicochemical property (held-out) ---")
    te_smi = df.loc[te_m, "smiles"].tolist()
    mw = np.array([Descriptors.MolWt(Chem.MolFromSmiles(s)) for s in te_smi])
    logp = np.array([Descriptors.MolLogP(Chem.MolFromSmiles(s)) for s in te_smi])
    for nm, v in [("molecular weight", mw), ("logP", logp)]:
        thr = np.median(v)
        for tag, m_ in [(f"{nm} < {thr:.0f}", v < thr), (f"{nm} >= {thr:.0f}", v >= thr)]:
            if m_.sum() >= 20 and len(np.unique(yte[m_])) == 2:
                log(
                    f"    {tag:18s} n={m_.sum():3d}  "
                    f"AUROC {roc_auc_score(yte[m_], prob_t[m_]):.4f}"
                )

    # ---------------------------------------------- summary
    log()
    log("=" * 62)
    log("conclusion")
    log("=" * 62)
    log(f"  mean AUROC of the random splits : {null_mean:.4f}")
    log(f"  time-split AUROC                : {auc_t:.4f}")
    log(f"  gap                             : {null_mean - auc_t:+.4f}")
    log(f"  permutation p                   : {p_perm:.4f}  (permutation_test.py)")
    if p_perm < 0.05:
        log("  -> the loss of performance under the time split is statistically significant")
    else:
        log("  -> not significant. The sample size may be the limit")

    if sim_tests:
        pd.DataFrame(sim_tests).to_csv(RES / "similarity_tests.csv", index=False)

    (RES / "stats_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    print(f"\nsaved: {RES / 'stats_summary.txt'}")
    if sim_tests:
        print(f"      {RES / 'similarity_tests.csv'}")


if __name__ == "__main__":
    main()
