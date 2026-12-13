"""
Permutation test of the era classifier - the version with more draws (2026-09-28).

Why this is needed
------------------
The era classifier of §13(a) (structure -> 'approved from 2010?') was tested
with 200 permutations in shift_quantification.py. Neither dataset produced a
single draw at or above the observed value, so p hit the floor of
1/201 = 0.004975. The z against the null SD is 5.4 (DILIrank) and 11.0
(DICTrank), so the real evidence passes five sigma while the printed value
is 0.0050. In the §15 stress test that pools all 22 tests of the document
into one family, two values stuck at the floor take the leading BH ranks
while entering weaker than they are.

So the permutations go up to 2,000. The floor drops to 1/2001 = 0.0005,
which is 4.5 times smaller than the strictest threshold in a single family
of 22 (alpha/m = 0.05/22 = 0.00227). This item therefore clears the
threshold under any family structure.

The experiment does not change the conclusion. It is already significant and
more draws can only strengthen it. What changes is whether the printed p
represents the strength of the evidence.

Implementation notes
--------------------
1. The observed AUC is computed at both n_jobs=1 and n_jobs=-1 and both are
   printed. The existing value (shift_quantification.csv) came from
   n_jobs=-1. The null distribution runs at n_jobs=1 in the workers, so the
   n_jobs=1 observed value is used for internal consistency. Any difference
   between the two is printed.
   (XGBoost hist is said to give the same result at any thread count, but
    that assumption is measured rather than relied on.)
2. The permutation seeds and the fold seed match
   matched_n_control.run_era (rng = default_rng(SEED+i), fold seed fixed at
   SEED). So the mean and SD of the first 100 null values have to match
   matched_n_era_permutation_quick100.csv, which is checked automatically.
3. Resume: results/era_partial_<ds>.csv + .meta.json. A differing
   fingerprint (changed data) discards the cache.

Run
---
    python src/era_permutation.py                 # 2,000 draws
    N_PERM=500 python src/era_permutation.py      # a quick check
    N_WORKERS=8 python src/era_permutation.py     # set the worker count
"""

import os

# Pin the thread count to 1 before running XGBoost (OpenMP) across processes.
# The same reasons as permutation_test.py: avoiding a fork deadlock and removing any dependence on the thread count.
for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import hashlib
import json
import multiprocessing as mp
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

SEED, CUTOFF, N_FOLDS = 42, 2010, 5
N_PERM = int(os.environ.get("N_PERM", "2000"))
N_WORKERS = int(os.environ.get("N_WORKERS", str(min(6, os.cpu_count() or 1))))
CHUNK = int(os.environ.get("CHUNK", "25"))

DATASETS = [("DILIrank", "dilirank2_with_year.csv"), ("DICTrank", "dictrank_processed.csv")]

log_lines = []


def log(m=""):
    print(m, flush=True)
    log_lines.append(str(m))


# ------------------------------------------------------------ shared (as in _shared)
def load(path):
    df = pd.read_csv(path).dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    return df.reset_index(drop=True)


def featurize(smiles):
    """ECFP4 (2048) + six RDKit descriptors - as in _shared.featurize."""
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


def make_model(n_jobs):
    """The hyperparameters of _shared.make_model, with n_jobs lifted to an argument."""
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


def cv_auc(X, labels, n_jobs=1, fold_seed=SEED):
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=fold_seed)
    oof = np.zeros(len(labels), dtype=float)
    for tri, tei in skf.split(X, labels):
        mm = make_model(n_jobs).fit(X[tri], labels[tri])
        oof[tei] = mm.predict_proba(X[tei])[:, 1]
    return float(roc_auc_score(labels, oof))


# ------------------------------------------------------------ worker
_G = {}


def _init(X, era):
    _G["X"], _G["era"] = X, era


def _one_perm(i):
    """5-fold CV AUC of the i-th permutation. The same seeds and fold seed as run_era."""
    X, era = _G["X"], _G["era"]
    r = np.random.default_rng(SEED + i)
    return i, cv_auc(X, r.permutation(era), n_jobs=1, fold_seed=SEED)


# ------------------------------------------------------------ resume cache
def _fingerprint(df):
    h = hashlib.sha1("\n".join(sorted(df["smiles"].astype(str))).encode("utf-8")).hexdigest()
    return {
        "n": int(len(df)),
        "n_post": int((df["approval_year"].values >= CUTOFF).sum()),
        "smiles_sha1": h,
        "cutoff": int(CUTOFF),
        "seed": int(SEED),
        "n_folds": int(N_FOLDS),
    }


def load_partial(path, fp):
    meta = path.with_suffix(".meta.json")
    if not path.exists():
        return {}
    if not meta.exists():
        log(
            f"  [cache discarded] {path.name} has no fingerprint - there is no way to"
            f" tell what data it came from, so it is dropped."
        )
        return {}
    old = json.loads(meta.read_text(encoding="utf-8"))
    if old != fp:
        diff = [k for k in fp if old.get(k) != fp[k]]
        log(f"  [cache discarded] the data changed (differing: {', '.join(diff)}).")
        for k in diff:
            log(f"      {k}: cache {old.get(k)} -> now {fp[k]}")
        return {}
    return {int(r.i): float(r.null_auc) for r in pd.read_csv(path).itertuples()}


def save_partial(path, done, fp):
    pd.DataFrame({"i": sorted(done), "null_auc": [done[i] for i in sorted(done)]}).to_csv(
        path, index=False
    )
    path.with_suffix(".meta.json").write_text(
        json.dumps(fp, indent=2, sort_keys=True), encoding="utf-8"
    )


# ------------------------------------------------------------ one dataset
def run(name, filename):
    path = PROC / filename
    if not path.exists():
        log(f"[skipped] {name}: {path} missing")
        return None

    df = load(path)
    X = featurize(df["smiles"].tolist())
    era = (df["approval_year"].values >= CUTOFF).astype(int)

    log("=" * 88)
    log(
        f"{name}   n={len(df)}   era positive (2010 on) {int(era.sum())} / "
        f"negative {int((1 - era).sum())}"
    )
    log("=" * 88)

    # --- the observed value, computed and kept at both thread settings
    t0 = time.time()
    obs1 = cv_auc(X, era, n_jobs=1)
    obs_all = cv_auc(X, era, n_jobs=-1)
    log(f"  [observed] 5-fold CV AUC   n_jobs=1 {obs1:.12f}")
    log(f"                          n_jobs=-1 {obs_all:.12f}")
    log(
        f"         difference between the two {abs(obs1 - obs_all):.2e}"
        f"  ({'same' if abs(obs1-obs_all) < 1e-12 else 'differs - see the check below'})"
    )
    log(f"         (the observed value took {time.time()-t0:.0f}s)")

    # --- checked against the existing record
    ref_path = RES / "shift_quantification.csv"
    ref = None
    if ref_path.exists():
        s = pd.read_csv(ref_path)
        s = s[s.dataset == name]
        if len(s):
            ref = float(s.iloc[0]["era_auc_full"])
            d1, da = abs(ref - obs1), abs(ref - obs_all)
            log(f"  [check] shift_quantification.csv era_auc_full = {ref:.12f}")
            log(f"         difference from n_jobs=1 {d1:.2e} / from n_jobs=-1 {da:.2e}")
            log(f"         -> {'same' if min(d1, da) < 5e-4 else 'differs - needs checking'}")

    # The null distribution runs at n_jobs=1 in the workers. For internal
    # consistency the observed value is taken from n_jobs=1 as well.
    obs = obs1
    log(
        f"  [adopted] the observed value used in the test = {obs:.12f} from n_jobs=1"
        f"  (the same conditions as the null distribution)"
    )

    part = RES / f"era_partial_{name.lower()}.csv"
    fp = _fingerprint(df)
    done = load_partial(part, fp)
    todo = [i for i in range(N_PERM) if i not in done]
    if done:
        log(f"  [resume] skipping the {len(done)} already done")
    log(f"  {N_PERM} permutations ({N_WORKERS} processes, {len(todo)} remaining)")

    t0 = time.time()
    if todo:
        with ProcessPoolExecutor(
            max_workers=N_WORKERS,
            mp_context=mp.get_context("spawn"),
            initializer=_init,
            initargs=(X, era),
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

    null = np.array([done[i] for i in sorted(done) if i < N_PERM])
    n = len(null)
    r_ge = int((null >= obs).sum())
    p = (1 + r_ge) / (1 + n)
    floor = 1 / (n + 1)
    z = (obs - null.mean()) / null.std(ddof=1) if null.std(ddof=1) else np.nan

    log(f"  null mean {null.mean():.4f} (SD {null.std(ddof=1):.4f})")
    log(
        f"  2.5-97.5 percentile {np.percentile(null,2.5):.4f}-"
        f"{np.percentile(null,97.5):.4f}   maximum {null.max():.4f}"
    )
    log(f"  at or above the observed value {r_ge}/{n}")
    log(
        f"  p (Phipson-Smyth) = {p:.6f}   floor 1/{n+1} = {floor:.6f}"
        f"   {'<- at the floor' if r_ge == 0 else '<- not at the floor'}"
    )
    log(f"  z against the null SD = {z:.1f}")
    log(
        f"  against the strictest threshold of a single family of 22, alpha/m = 0.05/22 = 0.002273: "
        f"{'passes' if p < 0.05/22 else 'does not pass'}"
    )

    # --- the first 100 checked against the quick100 record (seed reproducibility)
    q = RES / "matched_n_era_permutation_quick100.csv"
    if q.exists() and n >= 100:
        qq = pd.read_csv(q)
        qq = qq[qq.dataset == name]
        if len(qq):
            first = np.array([done[i] for i in range(100)])
            dm = abs(first.mean() - float(qq.iloc[0]["null_mean"]))
            ds = abs(first.std(ddof=0) - float(qq.iloc[0]["null_sd"]))
            log(
                f"  [check] the first 100 null values against the quick100 record: "
                f"mean difference {dm:.2e}, SD difference {ds:.2e}  "
                f"-> {'same' if max(dm, ds) < 1e-9 else 'differs'}"
            )

    log(f"  took {(time.time()-t0)/60:.1f} min")
    log()

    pd.DataFrame({"null_auc": null}).to_csv(
        RES / f"era_permutation_null_{name.lower()}.csv", index=False
    )

    return dict(
        dataset=name,
        n=len(df),
        n_post=int(era.sum()),
        era_auc=obs,
        era_auc_njobs_all=obs_all,
        era_auc_reference=ref,
        n_perm=n,
        null_mean=float(null.mean()),
        null_sd=float(null.std(ddof=1)),
        null_max=float(null.max()),
        null_p025=float(np.percentile(null, 2.5)),
        null_p975=float(np.percentile(null, 97.5)),
        n_ge=r_ge,
        p_phipson_smyth=p,
        p_floor=floor,
        z=z,
    )


def main():
    log("Permutation test of the era classifier - the version with more draws")
    log(
        f"N_PERM={N_PERM}, {N_WORKERS} workers, seed {SEED}, cut-off {CUTOFF}, "
        f"{N_FOLDS}-fold CV"
    )
    log(f"python {sys.version.split()[0]}   " f"numpy {np.__version__}   pandas {pd.__version__}")
    log()

    rows = [r for r in (run(n, f) for n, f in DATASETS) if r]
    if not rows:
        log("no results")
        return

    out = pd.DataFrame(rows)
    out.to_csv(RES / "era_permutation.csv", index=False)

    log("=" * 88)
    log("summary")
    log("=" * 88)
    log(
        f"{'dataset':10s} {'era AUC':>9s} {'null mean':>9s} {'SD':>7s} "
        f"{'at/above':>7s} {'p':>10s} {'floor':>9s} {'z':>6s}"
    )
    log("-" * 88)
    for r in rows:
        log(
            f"{r['dataset']:10s} {r['era_auc']:9.4f} {r['null_mean']:9.4f} "
            f"{r['null_sd']:7.4f} {str(r['n_ge'])+'/'+str(r['n_perm']):>7s} "
            f"{r['p_phipson_smyth']:10.6f} {r['p_floor']:9.6f} {r['z']:6.1f}"
        )
    log("-" * 88)
    log("[how to read] 'at/above' of 0 means p is the floor and the real p is smaller.")
    log("              Anything else means p is not at the floor and more draws")
    log("              converge near that value.")
    log()
    log(f"saved: {RES/'era_permutation.csv'}")
    log(f"      {RES/'era_permutation_summary.txt'}")
    log("      era_permutation_null_<dataset>.csv (the whole null distribution)")

    (RES / "era_permutation_summary.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
