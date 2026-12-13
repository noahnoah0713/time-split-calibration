"""
[supplementary 7] Sensitivity to the split-assignment seed - random CV and
scaffold CV.

The problem:
  seed_sensitivity.py varies only the ten model-training seeds. The
  randomness on the splitting side was never checked.
    - random_cv in baseline_cv.py uses one seed,
      StratifiedKFold(random_state=SEED).
    - scaffold_folds() has no seed at all. It is a deterministic greedy
      assignment: sort the scaffold groups by size and drop each into the
      smallest fold. So the §4 conclusion that scaffold CV gives an ECE close
      to random CV rests on that single assignment.

This script:
  A) repeats random_cv over ten seeds
  B) repeats scaffold_cv two ways
       B1 deterministic greedy (the current method, once, for reference)
       B2 randomised assignment: shuffle the scaffold group order and run the
          same greedy, over ten seeds. Group-level separation is preserved,
          so scaffold CV keeps its character and only the arbitrariness of
          the assignment is tested.
  AUROC and ECE are reported for each condition. The model seed is fixed at 42.

Usage:
    python src/split_seed_sensitivity.py [--seeds N]

Output:
    results/split_seed_sensitivity.csv
    results/split_seed_sensitivity_summary.txt
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _shared as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
RES.mkdir(exist_ok=True)
N_FOLDS = 5
SEEDS = [42, 0, 1, 7, 13, 21, 100, 123, 777, 2024]
log = S.Log()


def scaffold_of(smi):
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smiles=smi, includeChirality=False)
    except Exception:
        return ""


def scaffold_folds(smiles_list, n_folds=N_FOLDS, seed=None):
    """With seed=None this is the deterministic greedy of baseline_cv.py."""
    groups = defaultdict(list)
    for i, smi in enumerate(smiles_list):
        groups[scaffold_of(smi)].append(i)
    vals = list(groups.values())
    if seed is None:
        ordered = sorted(vals, key=len, reverse=True)
    else:
        r = np.random.default_rng(seed)
        r.shuffle(vals)
        ordered = vals  # random order, no sorting by size
    folds = [[] for _ in range(n_folds)]
    for grp in ordered:
        folds.sort(key=len)
        folds[0].extend(grp)
    return folds


def eval_folds(X, y, folds):
    oof = np.zeros(len(y), dtype=float)
    ok = np.zeros(len(y), dtype=bool)
    per = []
    for f in folds:
        te = np.array(sorted(f), dtype=int)
        if len(te) == 0:
            continue
        tr = np.setdiff1d(np.arange(len(y)), te)
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        m = S.make_model().fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        oof[te], ok[te] = p, True
        per.append((roc_auc_score(y[te], p), S.ece(y[te], p), len(te)))
    if not per:
        return None
    return dict(
        auroc_oof=roc_auc_score(y[ok], oof[ok]),
        ece_oof=S.ece(y[ok], oof[ok]),
        auroc_fold_mean=float(np.mean([a for a, _, _ in per])),
        auroc_fold_sd=float(np.std([a for a, _, _ in per])),
        ece_fold_mean=float(np.mean([e for _, e, _ in per])),
        ece_fold_sd=float(np.std([e for _, e, _ in per])),
        n_folds_used=len(per),
    )


def run(name, path, n_seeds):
    df = S.load(path)
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    smi = df["smiles"].tolist()
    seeds = SEEDS[:n_seeds]

    scafs = [scaffold_of(s) for s in smi]
    n_uniq = len(set(scafs))
    from collections import Counter

    single = sum(1 for _, c in Counter(scafs).items() if c == 1)

    log("=" * 86)
    log(
        f"{name}   n={len(df)}   distinct scaffolds {n_uniq} ({single} seen once, "
        f"{single/n_uniq:.1%})"
    )
    log("=" * 86)

    rows = []

    log(f"\n[A] random CV - StratifiedKFold over {len(seeds)} seeds")
    log(
        f"    {'seed':>6s} {'AUROC(oof)':>11s} {'ECE(oof)':>10s} "
        f"{'AUROC fold mean+-SD':>20s} {'ECE fold mean+-SD':>20s}"
    )
    for sd in seeds:
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=sd)
        folds = [list(te) for _, te in skf.split(X, y)]
        r = eval_folds(X, y, folds)
        if r is None:
            continue
        rows.append(dict(dataset=name, split="random_cv", seed=sd, **r))
        log(
            f"    {sd:6d} {r['auroc_oof']:11.4f} {r['ece_oof']:10.4f} "
            f"{r['auroc_fold_mean']:10.4f}±{r['auroc_fold_sd']:.4f} "
            f"{r['ece_fold_mean']:11.4f}±{r['ece_fold_sd']:.4f}"
        )

    log("\n[B1] scaffold CV - deterministic greedy (the current baseline_cv.py)")
    r = eval_folds(X, y, scaffold_folds(smi))
    if r:
        rows.append(dict(dataset=name, split="scaffold_cv_greedy", seed=np.nan, **r))
        log(
            f"    AUROC(oof) {r['auroc_oof']:.4f}  ECE(oof) {r['ece_oof']:.4f}  "
            f"AUROC fold {r['auroc_fold_mean']:.4f}±{r['auroc_fold_sd']:.4f}  "
            f"ECE fold {r['ece_fold_mean']:.4f}±{r['ece_fold_sd']:.4f}"
        )

    log(f"\n[B2] scaffold CV - group order randomised, {len(seeds)} seeds")
    log(
        f"    {'seed':>6s} {'AUROC(oof)':>11s} {'ECE(oof)':>10s} "
        f"{'AUROC fold mean+-SD':>20s} {'ECE fold mean+-SD':>20s}"
    )
    for sd in seeds:
        r = eval_folds(X, y, scaffold_folds(smi, seed=sd))
        if r is None:
            continue
        rows.append(dict(dataset=name, split="scaffold_cv_random", seed=sd, **r))
        log(
            f"    {sd:6d} {r['auroc_oof']:11.4f} {r['ece_oof']:10.4f} "
            f"{r['auroc_fold_mean']:10.4f}±{r['auroc_fold_sd']:.4f} "
            f"{r['ece_fold_mean']:11.4f}±{r['ece_fold_sd']:.4f}"
        )

    out = pd.DataFrame(rows)
    log(f"\n[summary] {name}")
    for sp in ["random_cv", "scaffold_cv_greedy", "scaffold_cv_random"]:
        s = out[out.split == sp]
        if not len(s):
            continue
        log(
            f"    {sp:20s} AUROC {s.auroc_oof.mean():.4f} "
            f"(range {s.auroc_oof.min():.4f}-{s.auroc_oof.max():.4f})  "
            f"ECE {s.ece_oof.mean():.4f} "
            f"(range {s.ece_oof.min():.4f}-{s.ece_oof.max():.4f})"
        )
    log("")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    a = ap.parse_args()
    log("Sensitivity to the split-assignment seed - random CV / scaffold CV")
    log(f"model seed fixed at {S.SEED}, {N_FOLDS}-fold\n")
    out = []
    for nm, fn in S.DATASETS:
        p = PROC / fn
        if p.exists():
            out.append(run(nm, p, a.seeds))
    if not out:
        log("no data")
        return
    df = pd.concat(out, ignore_index=True)
    df.to_csv(RES / "split_seed_sensitivity.csv", index=False)
    log("=" * 86)
    log("verdict")
    log("=" * 86)
    log("The §4 conclusion is that scaffold CV gives an ECE close to random CV and")
    log("that both sit far below the time split. Two things have to hold:")
    log("  (1) random CV ECE must not move much with the seed")
    log("  (2) scaffold CV ECE must not move much with the assignment method")
    log("      (greedy against randomised)")
    log("")
    for ds in df.dataset.unique():
        s = df[df.dataset == ds]
        rc = s[s.split == "random_cv"].ece_oof
        sg = s[s.split == "scaffold_cv_greedy"].ece_oof
        sr = s[s.split == "scaffold_cv_random"].ece_oof
        log(f"{ds}")
        log(
            f"  random CV ECE            {rc.mean():.4f} "
            f"(range {rc.min():.4f}-{rc.max():.4f}, spread {rc.max()-rc.min():.4f})"
        )
        if len(sg):
            log(f"  scaffold CV ECE greedy     {sg.iloc[0]:.4f}")
        log(
            f"  scaffold CV ECE randomised {sr.mean():.4f} "
            f"(range {sr.min():.4f}-{sr.max():.4f}, spread {sr.max()-sr.min():.4f})"
        )
        log(f"  => difference in ECE between the two splits {abs(sr.mean()-rc.mean()):.4f}")
        log("")
    log("If that difference is far smaller than the gap to the time-split ECE")
    log("(DILIrank 0.4384 / DICTrank 0.2702), the §4 conclusion does not depend on the assignment.")
    log.save(RES / "split_seed_sensitivity_summary.txt")
    print(f"\nsaved: {RES/'split_seed_sensitivity.csv'}")
    print(f"      {RES/'split_seed_sensitivity_summary.txt'}")


if __name__ == "__main__":
    main()
