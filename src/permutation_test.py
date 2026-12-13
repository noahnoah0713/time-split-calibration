"""
Permutation test (the single source) - is the loss of performance under the
time split significant?

Why this is a separate script
-----------------------------
stats_analysis.py (DILIrank) and dictrank_pipeline.py (DICTrank) each used to
run 200 permutations of their own. That had three problems.

  1) p = 0/200 printed as "0.0000". A permutation p-value cannot be 0. No
     draw exceeding the observed value in a finite set of permutations means
     p is below 1/(N+1), not that p is 0. The bias-corrected estimator of
     Phipson & Smyth (2010) is used:

         p = (1 + #{null <= observed}) / (1 + N_valid)

     It is exactly unbiased and never 0.

  2) dictrank_pipeline.py rebuilds the processed CSVs, so it is off the
     re-run list after apply_structure_filter.py. The DICTrank p-value alone
     was therefore left at a pre-filter value. Running both datasets in one
     script removes that inconsistency.

  3) 200 was chosen for the cost of refitting XGBoost. With process
     parallelism and a resume cache, 1,000 draws run in a realistic time.

Design
------
  - The null distribution is the AUROC of N_PERM random splits at the *same
    held-out size* as the time split.
  - The seeds are SEED+i as before, so the first 200 draws reproduce the
    splits of the earlier runs.
  - Each XGBoost runs at n_jobs=1 across four processes. (On data this small,
    process parallelism beats thread parallelism.)
  - Progress is written to results/permutation_partial_<dataset>.csv as it
    goes. Re-running the same command after an interruption continues from
    where it stopped.

Usage
-----
    python src/permutation_test.py            # N_PERM=1000 (default)
    N_PERM=200 python src/permutation_test.py # a quick check

Output
------
    results/permutation_test.csv           <- the single source other scripts read
    results/permutation_test_summary.txt
    results/permutation_null_dilirank.csv
    results/permutation_null_dictrank.csv

Reference
---------
    Phipson B, Smyth GK. Permutation P-values should never be zero:
    calculating exact P-values when permutations are randomly drawn.
    Stat Appl Genet Mol Biol. 2010;9(1):Article39.
"""

import os

# Pin the thread count to 1 before running XGBoost (OpenMP) across processes.
#   (1) Forking a process that has already started the OpenMP runtime
#       deadlocks the child. A spawn context is used below, and the threads
#       are pinned as well.
#   (2) XGBoost's hist tree method gives the same result at any thread count
#       because deterministic_histogram defaults on, but pinning removes any
#       need to rely on that. The observed AUROC is checked against
#       baseline_cv_per_fold.csv right after the run to confirm it.
for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import multiprocessing as mp
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import json
import hashlib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

SEED, CUTOFF = 42, 2010
N_PERM = int(os.environ.get("N_PERM", "1000"))
N_WORKERS = int(os.environ.get("N_WORKERS", str(min(4, os.cpu_count() or 1))))
CHUNK = int(os.environ.get("CHUNK", "20"))  # save progress every this many draws

DATASETS = [
    ("DILIrank", "dilirank2_with_year.csv", "hepatotoxicity"),
    ("DICTrank", "dictrank_processed.csv", "cardiotoxicity"),
]

log_lines = []


def log(m=""):
    print(m, flush=True)
    log_lines.append(str(m))


# ------------------------------------------------------------ shared
def featurize(smiles):
    """ECFP4 (2048 bits) + six RDKit descriptors. As in the other scripts."""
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


def make_model(n_jobs=1):
    return XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=n_jobs,
    )


# ------------------------------------------------- worker (initialised once per process)
_G = {}


def _init(X, y, n_test):
    """Runs once per process, putting the feature matrix in the worker's globals."""
    _G["X"], _G["y"], _G["n_test"] = X, y, n_test


def _one_perm(i):
    """Held-out AUROC of the i-th random split. None if one class is missing."""
    X, y, n_test = _G["X"], _G["y"], _G["n_test"]
    r = np.random.default_rng(SEED + i)
    idx = r.permutation(len(y))
    te_i, tr_i = idx[:n_test], idx[n_test:]
    if len(np.unique(y[te_i])) < 2:
        return i, None
    mm = make_model(n_jobs=1).fit(X[tr_i], y[tr_i])
    return i, float(roc_auc_score(y[te_i], mm.predict_proba(X[te_i])[:, 1]))


# ------------------------------------------------------------ resume
def _fingerprint(df, n_test):
    """A fingerprint telling whether the resume cache came from the current data.

    The incident of 2026-09-21: the label-conflict filter changed the data
    (DICTrank n=932 -> 919) and a partial cache saved before the filter was
    picked up as it was, leaving the observed value post-filter and the null
    distribution pre-filter. A differing fingerprint discards the cache and
    starts again.
    """
    h = hashlib.sha1("\n".join(sorted(df["smiles"].astype(str))).encode("utf-8")).hexdigest()
    return {
        "n": int(len(df)),
        "n_pos": int(df["y"].sum()),
        "n_test": int(n_test),
        "smiles_sha1": h,
        "cutoff": int(CUTOFF),
        "seed": int(SEED),
    }


def load_partial(path, fp):
    meta = path.with_suffix(".meta.json")
    if not path.exists():
        return {}
    if not meta.exists():
        log(
            f"  [cache discarded] {path.name} has no fingerprint file. "
            f"There is no way to tell what data it came from, so it is dropped."
        )
        return {}
    old = json.loads(meta.read_text(encoding="utf-8"))
    if old != fp:
        diff = [k for k in fp if old.get(k) != fp[k]]
        log(
            f"  [cache discarded] the data changed (differing: {', '.join(diff)}). "
            f"The null distribution is recomputed from the start."
        )
        for k in diff:
            log(f"      {k}: cache {old.get(k)} -> now {fp[k]}")
        return {}
    return {
        int(r.i): (None if pd.isna(r.null_auroc) else float(r.null_auroc))
        for r in pd.read_csv(path).itertuples()
    }


def save_partial(path, done, fp):
    pd.DataFrame({"i": sorted(done), "null_auroc": [done[i] for i in sorted(done)]}).to_csv(
        path, index=False
    )
    path.with_suffix(".meta.json").write_text(
        json.dumps(fp, indent=2, sort_keys=True), encoding="utf-8"
    )


# ------------------------------------------------------------ one dataset
def run(name, filename, endpoint):
    path = PROC / filename
    if not path.exists():
        log(f"[skipped] {name}: {path} missing")
        return None

    df = pd.read_csv(path).dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)

    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    tr_m = df["approval_year"].values < CUTOFF
    te_m = ~tr_m
    n_test = int(te_m.sum())

    log("=" * 70)
    log(f"{name} ({endpoint})  n={len(df)}  train {tr_m.sum()} / held out {n_test}")
    log("=" * 70)

    # the observed value - fitted once under the same conditions as the other scripts (n_jobs=-1)
    m0 = make_model(n_jobs=1).fit(X[tr_m], y[tr_m])
    auc_t = float(roc_auc_score(y[te_m], m0.predict_proba(X[te_m])[:, 1]))
    log(f"  [observed] time-split AUROC = {auc_t:.4f}")

    # cross-check against baseline_cv_per_fold.csv where it exists
    cvp = RES / "baseline_cv_per_fold.csv"
    if cvp.exists():
        cv = pd.read_csv(cvp)
        s = cv[(cv.dataset == name) & (cv.split == "temporal")]
        if len(s):
            ref = float(s.iloc[0]["AUROC"])
            d = abs(ref - auc_t)
            mark = "same" if d < 5e-4 else f"difference {d:.4f} <-- needs checking"
            log(f"  [check] the temporal AUROC in baseline_cv_per_fold.csv " f"{ref:.4f}  ({mark})")

    part = RES / f"permutation_partial_{name.lower()}.csv"
    fp = _fingerprint(df, n_test)
    done = load_partial(part, fp)
    todo = [i for i in range(N_PERM) if i not in done]
    if done:
        log(f"  [resume] skipping the {len(done)} already done, running {len(todo)}")
    log(f"  {N_PERM} random splits ({N_WORKERS} processes, {len(todo)} remaining)")

    t0 = time.time()
    if todo:
        # spawn rather than fork. Forking after OpenMP has started deadlocks the
        # child, and spawn is the macOS default anyway.
        with ProcessPoolExecutor(
            max_workers=N_WORKERS,
            mp_context=mp.get_context("spawn"),
            initializer=_init,
            initargs=(X, y, n_test),
        ) as ex:
            for k, (i, a) in enumerate(ex.map(_one_perm, todo, chunksize=1), 1):
                done[i] = a
                if k % CHUNK == 0 or k == len(todo):
                    save_partial(part, done, fp)
                    el = time.time() - t0
                    eta = el / k * (len(todo) - k)
                    log(
                        f"    {k}/{len(todo)}   elapsed {el/60:.1f} min / "
                        f"about {eta/60:.1f} min left"
                    )

    null = np.array([v for v in done.values() if v is not None])
    n_valid = len(null)
    n_skip = len(done) - n_valid
    n_le = int((null <= auc_t).sum())
    p_phipson = (1 + n_le) / (1 + n_valid)
    p_raw = n_le / n_valid if n_valid else np.nan

    log(f"  null mean {null.mean():.4f} (SD {null.std(ddof=1):.4f})")
    log(
        f"  2.5-97.5 percentile: {np.percentile(null,2.5):.4f} - " f"{np.percentile(null,97.5):.4f}"
    )
    log(f"  ΔAUROC = {null.mean() - auc_t:+.4f}")
    log(
        f"  null draws at or below the observed value: {n_le}/{n_valid}"
        + (f"  ({n_skip} splits discarded for a missing class)" if n_skip else "")
    )
    log(f"  p (Phipson-Smyth) = {p_phipson:.4f}   <-- the value for the paper")
    log(f"  p (plain proportion) = {p_raw:.4f}")
    log(f"  {'*significant*' if p_phipson < 0.05 else '(not significant)'}")
    log(f"  took {(time.time()-t0)/60:.1f} min")
    log()

    pd.DataFrame({"null_auroc": null}).to_csv(
        RES / f"permutation_null_{name.lower()}.csv", index=False
    )

    return {
        "dataset": name,
        "endpoint": endpoint,
        "n": len(df),
        "n_train": int(tr_m.sum()),
        "n_test": n_test,
        "auroc_temporal": auc_t,
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)),
        "null_p2_5": float(np.percentile(null, 2.5)),
        "null_p97_5": float(np.percentile(null, 97.5)),
        "delta_auroc": float(null.mean() - auc_t),
        "n_perm_requested": N_PERM,
        "n_perm_valid": n_valid,
        "n_le_observed": n_le,
        "p_permutation": p_phipson,  # the value for the paper
        "p_raw_proportion": p_raw,
        "p_estimator": "Phipson-Smyth (1+r)/(1+n)",
    }


def main():
    log("Permutation test - time-split AUROC against random splits of the same size")
    log(f"N_PERM={N_PERM}, {N_WORKERS} processes, seed {SEED}, cut-off {CUTOFF}")
    log()

    rows = [r for r in (run(*d) for d in DATASETS) if r]
    if not rows:
        log("no dataset was run.")
        sys.exit(1)

    out = pd.DataFrame(rows)
    out.to_csv(RES / "permutation_test.csv", index=False)

    log("=" * 70)
    log("summary")
    log("=" * 70)
    for r in rows:
        log(
            f"  {r['dataset']:9s} time split {r['auroc_temporal']:.4f} against "
            f"random {r['null_mean']:.4f}  "
            f"Δ{r['delta_auroc']:+.4f}  p={r['p_permutation']:.4f}"
        )
    log()
    log("p is the Phipson-Smyth bias-corrected estimator (1+r)/(1+n) and so is never 0.")
    log(
        f"With no draw at or below the observed value the floor is p = 1/{N_PERM+1} "
        f"= {1/(N_PERM+1):.4f}."
    )

    (RES / "permutation_test_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'permutation_test.csv'}")
    log(f"      {RES/'permutation_test_summary.txt'}")


if __name__ == "__main__":
    main()
