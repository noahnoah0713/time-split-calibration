"""Redo the subgroup analysis on calibration measures - §14 reports AUROC only.

Why this is needed
------------------
The claim of this paper is that what broke is calibration, not discrimination.
Yet the subgroup analyses (§14.1 ATC classes, §14.2 structural strata) report
AUROC alone. A referee will say so at once: if the argument is about
calibration but the subgroups are measured by discrimination, the question
'is the collapse concentrated in particular therapeutic or structural groups'
has no answer.

§21 (applicability) already produced controlled ECE ratios for Tanimoto
thirds and for new against seen scaffolds. The same machinery is applied here
to the ATC classes and the structural strata.

Design - the same as §21
------------------------
For each stratum

    observed = the ECE of the time-split model (trained before 2010) on that
               stratum
    control  = evaluation sets of the same size and positive rate drawn by
               random split, R repeats -> an ECE ratio and a Phipson-Smyth p
    interval = a 95% interval on the ratio by bootstrapping within the
               stratum (it does not carry the variation of the control
               resampling, so it is narrower than the truth)

Strata
------
    ATC        level-1 class (atc1 in atc_audit.csv), and L against the rest
    structure  true/false on the four criteria of §14.2:
               MW>500, aromatic rings>=4, N>=6, logP>=3

The too-few rule is that of §21 and §17.2: n < 40 or a minority class below
10. The largest ATC class in the DILIrank held-out set holds only 32
compounds, so nearly all of them drop out. That fact is what limitation 8
records, and this section confirms it on the calibration measures too.

How to read it
--------------
If the strata whose ratio exceeds 1 with an interval excluding 1 cluster in
particular therapeutic or structural groups, there is a prescription: do not
use the probabilities for those groups. If they are spread evenly, the
collapse is not a subgroup phenomenon.

Usage
-----
    python src/subgroup_calibration.py            # 30 control repeats
    python src/subgroup_calibration.py --reps 5

Output
------
    results/subgroup_calibration.csv
    results/subgroup_calibration_summary.txt
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared as S

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
log = S.Log()

MIN_N, MIN_MINOR = 40, 10
N_BOOT = 2000


def phipson_smyth(r, n):
    return (1.0 + r) / (1.0 + n)


def metrics(y, p):
    d = S.decompose(y, p)
    out = {
        "ece": S.ece(y, p),
        "rel": d["reliability"],
        "res": d["resolution"],
        "mean_pred": float(np.mean(p)),
        "obs_rate": float(np.mean(y)),
        "mean_resid": float(np.mean(np.asarray(y) - np.asarray(p))),
    }
    out["auroc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    try:
        out["slope"] = S.calib_slope(y, p)
    except Exception:
        out["slope"] = float("nan")
    return out


def boot_ratio(y, p, ctrl, seed=S.SEED):
    """The same method as boot_ratio in §21."""
    if ctrl != ctrl or ctrl == 0:
        return float("nan"), float("nan")
    r = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    n = len(y)
    v = []
    for _ in range(N_BOOT):
        i = r.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        v.append(S.ece(y[i], p[i]) / ctrl)
    if not v:
        return float("nan"), float("nan")
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def struct_feats(smi):
    """The definitions of §14.2 (atc_kegg.py)."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return {k: False for k in ("MW>500", "aromatic rings>=4", "N>=6", "logP>=3")}
    return {
        "MW>500": Descriptors.MolWt(m) > 500,
        "aromatic rings>=4": rdMolDescriptors.CalcNumAromaticRings(m) >= 4,
        "N>=6": sum(1 for a in m.GetAtoms() if a.GetSymbol() == "N") >= 6,
        "logP>=3": Descriptors.MolLogP(m) >= 3,
    }


def atc_map(name):
    """Compound name -> ATC level 1, from atc_audit.csv. Joins 100% (checked 10-20)."""
    p = os.path.join(RES, "atc_audit.csv")
    if not os.path.exists(p):
        return {}
    a = pd.read_csv(p)
    a = a[a.dataset == name]
    return dict(zip(a.compound.astype(str), a.atc1))


def enough(ys):
    if len(ys) < MIN_N:
        return False
    return int(min((ys == 1).sum(), (ys == 0).sum())) >= MIN_MINOR


def run(name, fn, reps):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    tr_m, te_m = S.temporal_masks(df)
    pre, post = np.where(tr_m)[0], np.where(te_m)[0]

    m = S.make_model().fit(X[pre], y[pre])
    p_post = m.predict_proba(X[post])[:, 1]
    y_post = y[post]

    amap = atc_map(name)
    atc1 = np.array(
        [amap.get(str(v), None) for v in df["CompoundName"].astype(str).values[post]], dtype=object
    )
    sf = [struct_feats(s) for s in df["smiles"].values[post]]

    log("=" * 126)
    log(
        "%s   train %d / held-out %d   overall ECE %.4f   ATC found %d/%d"
        % (
            name,
            len(pre),
            len(post),
            S.ece(y_post, p_post),
            int(sum(v is not None and v == v for v in atc1)),
            len(post),
        )
    )
    log("=" * 126)

    strata = []
    for code in sorted(set(v for v in atc1 if isinstance(v, str))):
        strata.append(("ATC %s" % code, atc1 == code))
    strata.append(("ATC L vs the rest: L", atc1 == "L"))
    strata.append(
        ("ATC L vs the rest: the rest", np.array([isinstance(v, str) and v != "L" for v in atc1]))
    )
    for k in ("MW>500", "aromatic rings>=4", "N>=6", "logP>=3"):
        v = np.array([d[k] for d in sf])
        strata.append(("structure %s true" % k, v))
        strata.append(("structure %s false" % k, ~v))

    log(
        "%-22s %6s %8s %8s %8s %9s %9s %8s %-16s %9s %9s"
        % (
            "stratum",
            "n",
            "pos rate",
            "AUROC",
            "ECE",
            "mean resid",
            "ctrl ECE",
            "ratio",
            "ratio 95%CI",
            "valid repeats",
            "p",
        )
    )
    log("-" * 126)
    rows = []
    for tag, mask in strata:
        idx = np.where(mask)[0]
        ys, ps = y_post[idx], p_post[idx]
        if not enough(ys):
            log(
                "%-22s %6d  too few (minority class %d) - not computed"
                % (tag, len(ys), int(min((ys == 1).sum(), (ys == 0).sum())) if len(ys) else 0)
            )
            rows.append(
                dict(
                    dataset=name,
                    stratum=tag,
                    n=len(ys),
                    pos_rate=float(ys.mean()) if len(ys) else np.nan,
                    underpowered=True,
                )
            )
            continue
        obs = metrics(ys, ps)
        n_s, r_s = len(ys), float(ys.mean())
        E = []
        for i in range(reps):
            r = np.random.default_rng(S.SEED + 41000 + i)
            ti = r.permutation(len(y))[:n_s]
            ti = S.subsample_to_rate(y, ti, r_s, r)
            ri = np.setdiff1d(np.arange(len(y)), ti)
            if len(np.unique(y[ti])) < 2 or len(ri) < 100:
                continue
            mm = S.make_model().fit(X[ri], y[ri])
            E.append(S.ece(y[ti], mm.predict_proba(X[ti])[:, 1]))
        if E:
            E = np.array(E)
            n_ge = int((E >= obs["ece"]).sum())
            pv = phipson_smyth(n_ge, len(E))
            ce = float(E.mean())
            ratio = obs["ece"] / ce
        else:
            pv = ratio = ce = float("nan")
            n_ge = 0
        rlo, rhi = boot_ratio(ys, ps, ce)
        log(
            "%-22s %6d %8.4f %8.4f %8.4f %+9.4f %9.4f %8.2f [%6.2f, %6.2f] %9s %9.4f"
            % (
                tag,
                n_s,
                r_s,
                obs["auroc"],
                obs["ece"],
                obs["mean_resid"],
                ce,
                ratio,
                rlo,
                rhi,
                "%d/%d" % (n_ge, len(E) if len(E) else 0),
                pv,
            )
        )
        rows.append(
            dict(
                dataset=name,
                stratum=tag,
                n=n_s,
                pos_rate=r_s,
                ctrl_ece=ce,
                ece_ratio=ratio,
                ratio_lo=rlo,
                ratio_hi=rhi,
                n_rep_valid=len(E) if len(E) else 0,
                n_ge=n_ge,
                p_phipson_smyth=pv,
                underpowered=False,
                **obs
            )
        )
    log("")
    return rows


def judge(d):
    log("=" * 126)
    log("verdict")
    log("=" * 126)
    log("[how to read] If the strata whose ratio exceeds 1 with an interval excluding 1")
    log("              cluster in particular therapeutic or structural groups, there is a")
    log("              prescription. Spread evenly, the collapse is not a subgroup")
    log(
        "              phenomenon. Where the AUROC and ECE orderings differ, §14 cannot be read on AUROC alone."
    )
    log("")
    ok = d[~d.underpowered.astype(bool)]
    up = d[d.underpowered.astype(bool)]
    log("  %d strata computed / %d dropped as too few" % (len(ok), len(up)))
    for ds in d.dataset.unique():
        g = ok[ok.dataset == ds]
        gu = up[up.dataset == ds]
        if not len(g):
            log("  %s - no stratum can be computed (all too few). Limitation 8 stands." % ds)
            continue
        ex = g[(g.ratio_lo > 1) | (g.ratio_hi < 1)]
        log("")
        log("  %s - %d strata computed, %d too few" % (ds, len(g), len(gu)))
        log(
            "     %d/%d strata whose interval excludes 1%s"
            % (
                len(ex),
                len(g),
                (
                    (
                        " — %s"
                        % ", ".join("%s(%.2f)" % (r.stratum, r.ece_ratio) for _, r in ex.iterrows())
                    )
                    if len(ex)
                    else ""
                ),
            )
        )
        _a = g.loc[g.auroc.idxmin()]
        _e = g.loc[g.ece_ratio.idxmax()]
        log("     lowest AUROC: %s (%.4f)" % (_a.stratum, _a.auroc))
        log("     largest ECE ratio: %s (%.2f)" % (_e.stratum, _e.ece_ratio))
        log(
            "     → %s"
            % (
                "the same stratum - reading by AUROC gives the same conclusion"
                if _a.stratum == _e.stratum
                else "**a different stratum - reading §14 by AUROC alone misses the stratum "
                "where calibration broke most.**"
            )
        )
    log("")
    log("saved: %s" % os.path.join(RES, "subgroup_calibration.csv"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    a = ap.parse_args()
    log("Subgroup analysis on calibration measures - §14 reports AUROC only")
    log(
        "%d random control repeats per stratum, matched on size and positive rate. Seed %d"
        % (a.reps, S.SEED)
    )
    log("too-few rule: n < %d or minority class < %d" % (MIN_N, MIN_MINOR))
    log("")
    rows = []
    for name, fn in S.DATASETS:
        rows += run(name, fn, a.reps)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "subgroup_calibration.csv"), index=False)
    judge(d)
    log.save(Path(RES) / "subgroup_calibration_summary.txt")


if __name__ == "__main__":
    main()
