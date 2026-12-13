"""
[supplementary 5] Sensitivity to the structure-identity key - InChIKey 14
characters against the full 27.

The problem:
  apply_label_conflict_filter.py and the upstream deduplication use the first
  14 characters of the InChIKey as the structure-identity key. Those 14 are a
  skeleton hash, so stereoisomers fold onto one molecule.
  label_audit_summary.txt reports 21 groups / 42 rows folded this way in
  DILIrank and 91 groups / 203 rows in DICTrank, and offers option (c),
  deduplicating on the full 27-character InChIKey. Toxicity can be
  stereospecific, so this choice needs a sensitivity analysis.

This script:
  1) counts how many of the groups folded on 14 characters really differ on
     the full 27 (that is, folded because of stereochemistry)
  2) rebuilds the analysis set with deduplication and the label-conflict
     filter applied on 27 characters, recomputes the headline time-split
     measures (AUROC / ECE / Brier decomposition) and compares them with the
     14-character results
  No data file is touched; everything is rebuilt in memory.

  [limitation - read this]
  The starting point, *_preconflict.csv, has already been deduplicated
  upstream on 14 characters. So all this script can undo is the residual
  conflict left after that, and the rows already gone upstream (21 in
  DILIrank, 112 in DICTrank) are not restored. A complete 27-character
  sensitivity analysis would have to re-enter the pipeline before
  deduplication, just after standardisation (882 rows for DILIrank, 1057 for
  DICTrank). Read these results as a lower bound.

Usage:
    python src/stereo_sensitivity.py [--reps N]

Output:
    results/stereo_sensitivity.csv
    results/stereo_sensitivity_summary.txt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.metrics import brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _shared as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
RES.mkdir(exist_ok=True)
# The file from before the filter: 14-character deduplication is already done
# upstream, so undoing the folding starts from preconflict (before the label-conflict filter).
SOURCES = [
    ("DILIrank", "dilirank2_with_year_preconflict.csv", "dilirank2_with_year.csv"),
    ("DICTrank", "dictrank_processed_preconflict.csv", "dictrank_processed.csv"),
]
log = S.Log()
_norm = rdMolStandardize.Normalizer()
_lfc = rdMolStandardize.LargestFragmentChooser()
_unc = rdMolStandardize.Uncharger()


def standardize(smi):
    """The same order as standardize() in baseline.py."""
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        m = _norm.normalize(m)
        m = _lfc.choose(m)
        m = _unc.uncharge(m)
        return m
    except Exception:
        return None


def keys(smi):
    m = standardize(smi)
    if m is None:
        return None, None
    try:
        k = Chem.MolToInchiKey(m)
    except Exception:
        return None, None
    return k[:14], k


def metrics(y, p):
    d = S.decompose(y, p)
    return dict(
        auroc=roc_auc_score(y, p),
        ece=S.ece(y, p),
        brier=brier_score_loss(y, p),
        reliability=d["reliability"],
        resolution=d["resolution"],
        uncertainty=d["uncertainty"],
    )


def analyse(df, tag, n_rep):
    """Time-split measures for one analysis set, against a size- and prevalence-matched random control."""
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    tr, te = S.temporal_masks(df)
    if tr.sum() < 100 or te.sum() < 40 or len(np.unique(y[te])) < 2:
        log(f"    {tag}: too few (train {tr.sum()}, held-out {te.sum()})")
        return None
    n_test, rate_t = int(te.sum()), float(y[te].mean())
    m = S.make_model().fit(X[tr], y[tr])
    p = m.predict_proba(X[te])[:, 1]
    t = metrics(y[te], p)

    acc = {k: [] for k in ("ece", "reliability", "resolution", "auroc")}
    for i in range(n_rep):
        r = np.random.default_rng(S.SEED + i)
        idx = r.permutation(len(y))
        ti, ri = idx[:n_test], idx[n_test:]
        ti = S.subsample_to_rate(y, ti, rate_t, r)
        if len(np.unique(y[ti])) < 2 or len(np.unique(y[ri])) < 2:
            continue
        mm = S.make_model().fit(X[ri], y[ri])
        pp = mm.predict_proba(X[ti])[:, 1]
        d = S.decompose(y[ti], pp)
        acc["ece"].append(S.ece(y[ti], pp))
        acc["auroc"].append(roc_auc_score(y[ti], pp))
        acc["reliability"].append(d["reliability"])
        acc["resolution"].append(d["resolution"])
    mean = {k: float(np.mean(v)) if v else np.nan for k, v in acc.items()}
    dR = t["reliability"] - mean["reliability"]
    dS = mean["resolution"] - t["resolution"]
    return dict(
        variant=tag,
        n=len(df),
        n_train=int(tr.sum()),
        n_test=n_test,
        pos_rate_test=rate_t,
        **t,
        ece_random_pm=mean["ece"],
        auroc_random=mean["auroc"],
        ece_ratio_pm=t["ece"] / mean["ece"] if mean["ece"] else np.nan,
        d_auroc=mean["auroc"] - t["auroc"],
        share_reliability=100 * dR / (dR + dS) if (dR + dS) else np.nan,
    )


def run(name, pre_path, cur_path, n_rep):
    pre = S.load(pre_path)
    cur = S.load(cur_path)
    log("=" * 84)
    log(f"{name}   {len(pre)} rows before the filter / {len(cur)} in the current analysis set")
    log("=" * 84)

    k = pre["smiles"].apply(keys)
    pre = pre.assign(k14=[a for a, _ in k], k27=[b for _, b in k])
    pre = pre.dropna(subset=["k14", "k27"]).reset_index(drop=True)

    g14 = pre.groupby("k14")
    folded = g14.filter(lambda d: len(d) > 1)
    n_grp14 = folded["k14"].nunique()
    stereo = folded.groupby("k14").filter(lambda d: d["k27"].nunique() > 1)
    n_grp_stereo = stereo["k14"].nunique()
    log(f"\n[1] groups sharing a 14-character key: {n_grp14} groups / {len(folded)} rows")
    log(
        f"    of those, groups that differ on 27 characters (stereoisomers and the like): "
        f"{n_grp_stereo} groups / {len(stereo)} rows"
    )
    if n_grp_stereo:
        ex = (
            stereo.groupby("k14")
            .agg(
                names=("CompoundName", lambda s: " | ".join(map(str, s))),
                ys=("y", lambda s: "/".join(map(str, s))),
            )
            .head(8)
        )
        for kk, r in ex.iterrows():
            log(f"      {kk}  y={r.ys}  {r.names[:88]}")
        if n_grp_stereo > 8:
            log(f"      ... and {n_grp_stereo-8} more")

    rows = []
    # the current (14-character) analysis set
    r = analyse(cur, "14 characters (the analysis set)", n_rep)
    if r:
        rows.append(dict(dataset=name, **r))

    # rebuilt on 27 characters: deduplicate on 27 and apply the label-conflict filter on 27
    d27 = pre.copy()
    conflict27 = d27.groupby("k27")["y"].nunique() > 1
    bad27 = set(conflict27[conflict27].index)
    d27 = d27[~d27["k27"].isin(bad27)]
    d27 = d27.drop_duplicates(subset="k27", keep="first").reset_index(drop=True)
    log(
        f"\n[2] rebuilt on 27 characters: {len(bad27)} conflicted groups removed, then "
        f"deduplicated -> {len(d27)} rows  (against {len(cur)} on 14 characters, "
        f"{len(d27)-len(cur):+d})"
    )
    r = analyse(d27, "27 characters (stereoisomers separated)", n_rep)
    if r:
        rows.append(dict(dataset=name, **r))

    out = pd.DataFrame(rows)
    if len(out) == 2:
        a, b = out.iloc[0], out.iloc[1]
        log("\n[3] comparison")
        log(f"    {'measure':18s} {'14 chars':>10s} {'27 chars':>10s} {'difference':>10s}")
        for f, lab in [
            ("n", "analysis set n"),
            ("n_test", "held-out n"),
            ("auroc", "time-split AUROC"),
            ("ece", "time-split ECE"),
            ("ece_ratio_pm", "ECE ratio (prevalence matched)"),
            ("d_auroc", "ΔAUROC"),
            ("share_reliability", "calibration share %"),
        ]:
            log(f"    {lab:18s} {a[f]:10.4f} {b[f]:10.4f} {b[f]-a[f]:+10.4f}")
    log("")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    log("Structure-identity key sensitivity - InChIKey 14 characters against 27")
    log(
        f"{a.reps} random control repeats (size and prevalence matched), seed {S.SEED}, "
        f"cut-off {S.CUTOFF}\n"
    )
    out = []
    for nm, pre, cur in SOURCES:
        pp, cp = PROC / pre, PROC / cur
        if pp.exists() and cp.exists():
            out.append(run(nm, pp, cp, a.reps))
        else:
            log(f"{nm}: file missing - skipped ({pre} / {cur})")
    out = [o for o in out if o is not None and len(o)]
    if not out:
        log("no results")
        return
    df = pd.concat(out, ignore_index=True)
    df.to_csv(RES / "stereo_sensitivity.csv", index=False)
    log("=" * 84)
    log("verdict")
    log("=" * 84)
    log("If the ECE ratio and the calibration share barely move on 27 characters,")
    log("merging stereoisomers did not manufacture the conclusion.")
    log("If they move a lot, the text has to give both values and justify the 14-character choice.")
    log.save(RES / "stereo_sensitivity_summary.txt")
    print(f"\nsaved: {RES/'stereo_sensitivity.csv'}")
    print(f"      {RES/'stereo_sensitivity_summary.txt'}")


if __name__ == "__main__":
    main()
