"""
[supplementary 6] Measuring the temporal covariate shift directly.

The problem:
  The paper argues that the time split creates distribution shift but shows
  the size of that shift only through nearest-neighbour Tanimoto similarity, a
  proxy. The shift itself was never measured. The standard way is to fit a
  classifier that tells the training set from the held-out set and read its
  AUC (a domain classifier, or two-sample test). 0.5 means indistinguishable,
  so no shift; 1.0 means fully separable.

This script:
  1) Era classifier: predict 'belongs to the held-out set' from the same
     ECFP4+desc representation. Reports the 5-fold CV AUC and a p-value
     (Phipson-Smyth) against a permutation null (shuffled labels).
  2) The same procedure on random-split labels - a measured baseline for what
     no shift looks like.
  3) A summary of what changed, from the descriptors the era classifier leans
     on most (permutation importance).

Usage:
    python src/shift_quantification.py [--perm N]

Output:
    results/shift_quantification.csv
    results/shift_quantification_summary.txt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _shared as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
RES.mkdir(exist_ok=True)
N_PERM_DEFAULT = 200
N_FOLDS = 5
DESC_NAMES = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors", "NumRotatableBonds"]
log = S.Log()


def cv_auc(X, z, seed=S.SEED):
    """5-fold CV AUC for predicting the binary label z."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    oof = np.zeros(len(z), dtype=float)
    for tr_i, te_i in skf.split(X, z):
        m = S.make_model(seed).fit(X[tr_i], z[tr_i])
        oof[te_i] = m.predict_proba(X[te_i])[:, 1]
    return roc_auc_score(z, oof), oof


def run(name, path, n_perm):
    df = S.load(path)
    X = S.featurize(df["smiles"].tolist())
    tr, te = S.temporal_masks(df)
    z = te.astype(int)  # 1 = held-out (2010 onwards)

    log("=" * 80)
    log(f"{name}   n={len(df)}  train {tr.sum()} / held-out {te.sum()}")
    log("=" * 80)

    auc_era, oof = cv_auc(X, z)
    log("\n[1] era classifier (predicting '2010 or later' from structure)")
    log(f"    5-fold CV AUC = {auc_era:.4f}")
    log("    0.5 = indistinguishable (no shift) / 1.0 = fully separable")

    # permutation null: does shuffling the labels give the same AUC?
    null = []
    for i in range(n_perm):
        r = np.random.default_rng(S.SEED + 1000 + i)
        zp = r.permutation(z)
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=S.SEED)
        o = np.zeros(len(zp), dtype=float)
        for a, b in skf.split(X, zp):
            m = S.make_model().fit(X[a], zp[a])
            o[b] = m.predict_proba(X[b])[:, 1]
        null.append(roc_auc_score(zp, o))
    null = np.array(null)
    r_ge = int((null >= auc_era).sum())
    p = (1 + r_ge) / (1 + len(null))
    log(f"\n[2] permutation null, {len(null)} draws (era labels shuffled)")
    log(
        f"    mean {null.mean():.4f} (SD {null.std():.4f})  "
        f"2.5-97.5 percentile {np.percentile(null,2.5):.4f}-"
        f"{np.percentile(null,97.5):.4f}"
    )
    log(f"    at or above the observed value: {r_ge}/{len(null)}   " f"p (Phipson-Smyth) = {p:.4f}")

    # era classification from the six descriptors alone (the interpretable version)
    Xd = X[:, -6:]
    auc_desc, _ = cv_auc(Xd, z)
    log(f"\n[3] era classification from the six RDKit descriptors alone  AUC = {auc_desc:.4f}")
    log(
        f"    {'descriptor':18s} {'train median':>14s} {'held-out median':>14s} {'difference':>10s}"
    )
    desc_rows = []
    for j, nm in enumerate(DESC_NAMES):
        a, b = float(np.median(Xd[tr, j])), float(np.median(Xd[te, j]))
        log(f"    {nm:18s} {a:14.3f} {b:14.3f} {b-a:+10.3f}")
        desc_rows.append(
            dict(dataset=name, descriptor=nm, median_train=a, median_test=b, diff=b - a)
        )

    # the no-shift baseline: the same procedure on random-split labels
    log("\n[4] control - the same classifier on random-split labels of the same size")
    ctrl = []
    for i in range(5):
        r = np.random.default_rng(S.SEED + i)
        idx = r.permutation(len(z))
        zz = np.zeros(len(z), dtype=int)
        zz[idx[: int(te.sum())]] = 1
        ctrl.append(cv_auc(X, zz)[0])
    log(
        f"    mean era-classification AUC on random splits {np.mean(ctrl):.4f} "
        f"(range {min(ctrl):.4f}-{max(ctrl):.4f})"
    )
    log(
        f"    => the time split's {auc_era:.4f} is "
        f"{auc_era-np.mean(ctrl):+.4f} above the random baseline"
    )

    log("")
    return (
        pd.DataFrame(
            [
                dict(
                    dataset=name,
                    n=len(df),
                    n_train=int(tr.sum()),
                    n_test=int(te.sum()),
                    era_auc_full=auc_era,
                    era_auc_desc_only=auc_desc,
                    null_mean=float(null.mean()),
                    null_sd=float(null.std()),
                    null_p025=float(np.percentile(null, 2.5)),
                    null_p975=float(np.percentile(null, 97.5)),
                    n_ge_observed=r_ge,
                    n_perm=len(null),
                    p_phipson_smyth=p,
                    random_split_era_auc=float(np.mean(ctrl)),
                )
            ]
        ),
        pd.DataFrame(desc_rows),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=N_PERM_DEFAULT)
    a = ap.parse_args()
    log("Measuring the temporal covariate shift directly (era classifier)")
    log(f"{a.perm} permutations, {N_FOLDS}-fold CV, seed {S.SEED}, cut-off {S.CUTOFF}\n")
    main_rows, desc_rows = [], []
    for nm, fn in S.DATASETS:
        p = PROC / fn
        if p.exists():
            m, d = run(nm, p, a.perm)
            main_rows.append(m)
            desc_rows.append(d)
    if not main_rows:
        log("no data")
        return
    df = pd.concat(main_rows, ignore_index=True)
    df.to_csv(RES / "shift_quantification.csv", index=False)
    pd.concat(desc_rows, ignore_index=True).to_csv(
        RES / "shift_quantification_descriptors.csv", index=False
    )
    log("=" * 80)
    log("summary")
    log("=" * 80)
    log(f"{'dataset':10s} {'era AUC':>12s} {'desc only':>9s} " f"{'random base':>11s} {'p':>8s}")
    log("-" * 80)
    for _, r in df.iterrows():
        log(
            f"{r.dataset:10s} {r.era_auc_full:12.4f} {r.era_auc_desc_only:9.4f} "
            f"{r.random_split_era_auc:11.4f} {r.p_phipson_smyth:8.4f}"
        )
    log("")
    log("[how to read] An era-classification AUC far from 0.5 and above the random")
    log("              baseline is direct evidence that the distribution shift the")
    log("              time split creates is real at the level of structure. This")
    log("              replaces the Tanimoto similarity proxy.")
    log.save(RES / "shift_quantification_summary.txt")
    print(f"\nsaved: {RES/'shift_quantification.csv'}")
    print(f"      {RES/'shift_quantification_descriptors.csv'}")
    print(f"      {RES/'shift_quantification_summary.txt'}")


if __name__ == "__main__":
    main()
