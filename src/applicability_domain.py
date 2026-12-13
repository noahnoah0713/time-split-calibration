"""Applicability domain - is the unexplained part concentrated in unfamiliar molecules?

Why this is needed (what remains of Major 3)
--------------------------------------------
§16, §18 and §19 explained much of the excess ECE through prevalence, size
and concept shift. The remaining question is where it is concentrated. One
hypothesis a referee is bound to propose: perhaps the molecules approved
from 2010 are chemically unfamiliar to the training set. If so there is a
prescription - do not predict for unfamiliar molecules (an AD filter).

§14 already reported ECE stratified by nearest-neighbour Tanimoto. That
table cannot carry a conclusion, for two reasons.

  (1) There is no per-band random control (as the §14 summary admits).
  (2) The positive rate differs by band - 35.9% / 17.4% / 24.1% in
      DILIrank. §19 showed ECE is a function of the gap between training
      and held-out prevalence, so most of the difference between bands may
      be prevalence confounding.

So a random control matched on size and positive rate is attached to each
band. Only then does 'this band is intrinsically hard' separate from 'the
time split ruined this band'. It applies the ladder of §16 band by band.

Design
------
  stratification 1 : thirds of the nearest-neighbour Tanimoto to the training set
  stratification 2 : was the Bemis-Murcko scaffold seen in the training set,
                     or is it new - never computed anywhere until now.

  In each stratum:
    observed = the ECE of the time-split model (trained pre-2010) on that stratum
    control  = random splits drawing a held-out set of the same size and
               positive rate, R repeats -> an ECE ratio and a Phipson-Smyth p

  The underpowered rule is n < 40 or a minority class below 10 (as in §17.2).

Also - what an AD filter is actually worth
------------------------------------------
'Do not predict for the least familiar x%' is run for x = 0 to 50%, with the
ECE, AUROC and coverage of what remains. A control that discards the same
number at random sits beside it. If the two agree, the AD filter did not
pick out the hard molecules; it simply reduced the sample. Nothing is
refitted in this part.

Expectation
-----------
The raw numbers of §14 were worse in the upper half of similarity (0.4700
against 0.4227), so a negative result is likely. A negative result is still
worth having - it closes the AD hypothesis with a controlled design and
shows how the prevalence confounding of §19 distorted the §14 table.

Usage
-----
    python src/applicability_domain.py              # 30 control repeats
    python src/applicability_domain.py --reps 5     # a quick check

Output
------
    results/applicability_domain.csv
    results/applicability_domain_filter.csv
    results/applicability_domain_summary.txt
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared as S

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
log = S.Log()

MIN_N, MIN_MINOR = 40, 10  # the underpowered rule of §17.2
DROPS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
N_BOOT = 2000  # for the interval on the ratio (no refitting)


def boot_ratio(y, p, ctrl, n_boot=N_BOOT, seed=S.SEED):
    """A 95% interval on the ECE ratio by resampling within the stratum.

    The control mean is held fixed and only the observed side is resampled,
    so this interval carries the held-out sampling error alone and not the
    variation of the control resampling - it is therefore narrower than the
    truth. State that as it is in the text.
    """
    boot_ratio.auroc = None  # cleared first, so no value from the previous stratum survives
    if ctrl != ctrl or ctrl == 0:
        return float("nan"), float("nan"), None
    r = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    n = len(y)
    v, au = [], []
    for _ in range(n_boot):
        i = r.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        v.append(S.ece(y[i], p[i]) / ctrl)
        au.append(float(roc_auc_score(y[i], p[i])))
    if not v:
        return float("nan"), float("nan"), None
    a = np.sort(np.array(v))
    boot_ratio.auroc = np.array(au)  # the AUROC distribution of the same resample
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)), a


def phipson_smyth(r, n):
    return (1.0 + r) / (1.0 + n)


def metrics(y, p):
    d = S.decompose(y, p)
    out = {
        "ece": S.ece(y, p),
        "rel": d["reliability"],
        "res": d["resolution"],
        "mean_resid": float(np.mean(np.asarray(y) - np.asarray(p))),
    }
    out["auroc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    try:
        out["slope"] = S.calib_slope(y, p)
    except Exception:
        out["slope"] = float("nan")
    return out


def nn_similarity(smiles_tr, smiles_te):
    """The implementation of §14 (calibration_confounders.py), kept identical so the values match."""

    def fp(s):
        return AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048)

    ftr = [fp(s) for s in smiles_tr]
    return np.array([max(DataStructs.BulkTanimotoSimilarity(fp(s), ftr)) for s in smiles_te])


def scaffold_of(smi):
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smiles=smi, includeChirality=False)
    except Exception:
        return ""


def enough(y_sub):
    if len(y_sub) < MIN_N:
        return False
    k = int(min((y_sub == 1).sum(), (y_sub == 0).sum()))
    return k >= MIN_MINOR


def run(name, fn, reps):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    smi = df["smiles"].values
    tr_m, te_m = S.temporal_masks(df)
    pre, post = np.where(tr_m)[0], np.where(te_m)[0]

    # the time-split model is fitted once - every stratum shares these predictions
    m = S.make_model().fit(X[pre], y[pre])
    p_post = m.predict_proba(X[post])[:, 1]
    y_post = y[post]

    sim = nn_similarity(smi[pre].tolist(), smi[post].tolist())
    sc_tr = set(scaffold_of(s) for s in smi[pre])
    seen = np.array([scaffold_of(s) in sc_tr for s in smi[post]])

    log("=" * 108)
    log("%s   train pre-2010 %d / held out post-2010 %d" % (name, len(pre), len(post)))
    log("  nearest-neighbour Tanimoto: median %.4f mean %.4f" % (np.median(sim), sim.mean()))
    log(
        "  %d molecules (%.1f%%) whose scaffold was in the training set / %d (%.1f%%) new"
        % (int(seen.sum()), 100.0 * seen.mean(), int((~seen).sum()), 100.0 * (~seen).mean())
    )
    log("  overall ECE %.4f (the §8 value)" % S.ece(y_post, p_post))
    log("=" * 108)

    # the tertile boundaries
    q1, q2 = np.quantile(sim, [1.0 / 3, 2.0 / 3])
    strata = [
        ("Tanimoto low third", sim <= q1),
        ("Tanimoto middle third", (sim > q1) & (sim <= q2)),
        ("Tanimoto high third", sim > q2),
        ("scaffold seen", seen),
        ("scaffold new", ~seen),
    ]

    log(
        "%-20s %6s %8s %8s %8s %8s %9s %8s %-14s %8s %9s"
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
    log("-" * 124)
    rows, boot, bootA = [], {}, {}
    for tag, mask in strata:
        idx = np.where(mask)[0]
        ys, ps = y_post[idx], p_post[idx]
        if not enough(ys):
            log(
                "%-20s %6d  underpowered (minority class %d) - not computed"
                % (tag, len(ys), int(min((ys == 1).sum(), (ys == 0).sum())))
            )
            rows.append(
                {
                    "dataset": name,
                    "stratum": tag,
                    "n": len(ys),
                    "pos_rate": float(ys.mean()) if len(ys) else np.nan,
                    "underpowered": True,
                }
            )
            continue
        obs = metrics(ys, ps)
        n_s, r_s = len(ys), float(ys.mean())

        # a random control matched on size and positive rate
        E = []
        for i in range(reps):
            r = np.random.default_rng(S.SEED + 30000 + i)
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
            ratio = obs["ece"] / float(E.mean())
            ce = float(E.mean())
        else:
            pv = ratio = ce = float("nan")
            n_ge = 0
        rlo, rhi, rdist = boot_ratio(ys, ps, ce)
        boot[tag] = rdist
        bootA[tag] = getattr(boot_ratio, "auroc", None)
        log(
            "%-20s %6d %8.4f %8.4f %8.4f %+8.4f %9.4f %8.2f [%.2f, %.2f] %8s %9.4f"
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
            {
                "dataset": name,
                "stratum": tag,
                "n": n_s,
                "pos_rate": r_s,
                "ctrl_ece": ce,
                "ece_ratio": ratio,
                "ratio_lo": rlo,
                "ratio_hi": rhi,
                "n_rep_valid": len(E) if len(E) else 0,
                "n_ge": n_ge,
                "p_phipson_smyth": pv,
                "underpowered": False,
                **obs,
            }
        )
    lo_d, hi_d = boot.get("Tanimoto low third"), boot.get("Tanimoto high third")
    grad = (np.nan, np.nan, np.nan)
    if lo_d is not None and hi_d is not None:
        k = min(len(lo_d), len(hi_d))
        rr = np.random.default_rng(S.SEED + 777)
        d = lo_d[rr.permutation(len(lo_d))[:k]] - hi_d[rr.permutation(len(hi_d))[:k]]
        d = np.sort(d)
        grad = (float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
        _incl0 = grad[1] <= 0.0 <= grad[2]
        log("")
        log("  similarity slope - do calibration and discrimination move together?")
        log("    [calibration] lowest-third ratio minus highest-third ratio")
        log(
            "      mean %+.2f  95%% CI [%+.2f, %+.2f]  -> %s"
            % (
                grad[0],
                grad[1],
                grad[2],
                (
                    "includes 0 - no slope can be claimed"
                    if _incl0
                    else "excludes 0 - there is a slope"
                ),
            )
        )
        la, ha = bootA.get("Tanimoto low third"), bootA.get("Tanimoto high third")
        if la is not None and ha is not None:
            k2 = min(len(la), len(ha))
            r2 = np.random.default_rng(S.SEED + 888)
            da = ha[r2.permutation(len(ha))[:k2]] - la[r2.permutation(len(la))[:k2]]
            da = np.sort(da)
            agrad = (
                float(np.mean(da)),
                float(np.percentile(da, 2.5)),
                float(np.percentile(da, 97.5)),
            )
            _ai = agrad[1] <= 0.0 <= agrad[2]
            log("    [discrimination] highest-third AUROC minus lowest-third AUROC")
            log(
                "      mean %+.4f  95%% CI [%+.4f, %+.4f]  -> %s"
                % (
                    agrad[0],
                    agrad[1],
                    agrad[2],
                    "includes 0" if _ai else "excludes 0 - there is a difference",
                )
            )
            # Concluding that two effects differ because one is significant and the other
            # is not is a common error (Gelman & Stern 2006). The two intervals are also
            # on different scales and cannot be compared directly. So only what was
            # observed is recorded, together with what the calibration interval allows.
            if (not _ai) and _incl0:
                _wide = max(abs(grad[1]), abs(grad[2]))
                log(
                    "    -> the discrimination slope excludes 0 and the calibration slope does not."
                )
                log("       That alone does not support 'the two effects differ' - the contrast")
                log("       between significant and not significant is not a test of a difference")
                log("       (Gelman & Stern), and the two quantities are on different scales.")
                log("       The calibration interval allows a slope of up to %.2f, so" % _wide)
                log("       'calibration is unrelated to similarity' is **not established.**")
                log("       What can be said: discrimination varies with similarity, and no")
                log("       variation in the calibration ratio was detected in this sample.")
            rows.append(
                {
                    "dataset": name,
                    "stratum": "discrimination slope (upper minus lower AUROC)",
                    "n": np.nan,
                    "ece_ratio": agrad[0],
                    "ratio_lo": agrad[1],
                    "ratio_hi": agrad[2],
                    "underpowered": False,
                }
            )
        log("    [note] this interval carries held-out resampling only. The variation of")
        log("           the control resampling is absent, so it is **narrower than the truth.**")
    rows.append(
        {
            "dataset": name,
            "stratum": "similarity slope (lower minus upper)",
            "n": np.nan,
            "ece_ratio": grad[0],
            "ratio_lo": grad[1],
            "ratio_hi": grad[2],
            "underpowered": False,
        }
    )
    log("")

    # ---------------- the AD filter - no refitting --------------------------
    log("AD filter - what is recovered by discarding the least familiar x% (no refitting)")
    log(
        "  %-8s %8s %8s %8s %8s %12s %12s"
        % ("discarded", "coverage", "n left", "ECE", "AUROC", "random-discard ECE", "difference")
    )
    log("  " + "-" * 72)
    order = np.argsort(sim)  # least familiar first
    frows = []
    for x in DROPS:
        k = int(round(x * len(sim)))
        keep = order[k:] if k else order
        ys, ps = y_post[keep], p_post[keep]
        if not enough(ys):
            log("  %-8s underpowered - skipped" % ("%.0f%%" % (x * 100)))
            continue
        e_ad, a_ad = S.ece(ys, ps), (
            float(roc_auc_score(ys, ps)) if len(np.unique(ys)) > 1 else np.nan
        )
        # the control discards the same number at random (predictions fixed, no refitting)
        rr = np.random.default_rng(S.SEED + 40000)
        ev = []
        for _ in range(200):
            kp = rr.permutation(len(sim))[k:] if k else np.arange(len(sim))
            if len(np.unique(y_post[kp])) < 2:
                continue
            ev.append(S.ece(y_post[kp], p_post[kp]))
        e_rand = float(np.mean(ev)) if ev else float("nan")
        log(
            "  %-8s %8.3f %8d %8.4f %8.4f %12.4f %+12.4f"
            % (
                "%.0f%%" % (x * 100),
                len(keep) / len(sim),
                len(keep),
                e_ad,
                a_ad,
                e_rand,
                e_ad - e_rand,
            )
        )
        frows.append(
            {
                "dataset": name,
                "drop_frac": x,
                "coverage": len(keep) / len(sim),
                "n_keep": len(keep),
                "ece_ad": e_ad,
                "auroc_ad": a_ad,
                "ece_random_drop": e_rand,
                "delta": e_ad - e_rand,
            }
        )
    log("")
    log("  [how to read] If 'ECE' and 'random-discard ECE' agree, the AD filter did not")
    log("            pick out the hard molecules; it simply reduced the sample. The")
    log("            difference has to be clearly negative for the filter to be worth anything.")
    log("")
    return rows, frows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    a = ap.parse_args()
    log(
        "Applicability domain - is the unexplained part concentrated in unfamiliar molecules (what remains of Major 3)"
    )
    log(
        "%d control repeats per stratum, seed %d. The control matches the stratum's size and positive rate."
        % (a.reps, S.SEED)
    )
    log("")
    R, F = [], []
    for name, fn in S.DATASETS:
        rr, ff = run(name, fn, a.reps)
        R += rr
        F += ff
    pd.DataFrame(R).to_csv(
        os.path.join(RES, "applicability_domain.csv"), index=False, encoding="utf-8"
    )
    pd.DataFrame(F).to_csv(
        os.path.join(RES, "applicability_domain_filter.csv"), index=False, encoding="utf-8"
    )

    log("=" * 108)
    log("verdict")
    log("=" * 108)
    log("[how to read] Read the **ratio** per stratum. A larger ratio in the less")
    log("          similar strata supports the applicability-domain hypothesis.")
    log("          Similar ratios across strata mean the time split's calibration")
    log("          collapse is **global** rather than chemical unfamiliarity - in")
    log(
        "          which case the AD filter is no prescription and the ECE differences between the §14 bands were prevalence confounding."
    )
    log("")
    d_ = pd.DataFrame(R)
    for ds in d_.dataset.unique():
        # the slope rows are not strata, so they are left out of the per-stratum list
        g = d_[
            (d_.dataset == ds)
            & (~d_.underpowered)
            & (
                ~d_.stratum.isin(
                    [
                        "similarity slope (lower minus upper)",
                        "discrimination slope (upper minus lower AUROC)",
                    ]
                )
            )
        ]
        if not len(g):
            log("  %s - every stratum underpowered" % ds)
            continue
        log("  %s" % ds)
        for _, r in g.iterrows():
            log(
                "    %-20s positive rate %.4f  ECE %.4f  ratio %.2f  p %.4f"
                % (r.stratum, r.pos_rate, r.ece, r.ece_ratio, r.p_phipson_smyth)
            )
        for _lab, _key, _fmt in (
            ("calibration slope (ratio)", "similarity slope (lower minus upper)", "%+.2f"),
            (
                "discrimination slope (AUROC)",
                "discrimination slope (upper minus lower AUROC)",
                "%+.4f",
            ),
        ):
            gr = d_[(d_.dataset == ds) & (d_.stratum == _key)]
            if not len(gr) or gr.iloc[0].ece_ratio != gr.iloc[0].ece_ratio:
                continue
            r0 = gr.iloc[0]
            inc = r0.ratio_lo <= 0.0 <= r0.ratio_hi
            log(
                ("    → %s " + _fmt + " [" + _fmt + ", " + _fmt + "] — %s")
                % (
                    _lab,
                    r0.ece_ratio,
                    r0.ratio_lo,
                    r0.ratio_hi,
                    "**cannot be claimed** (includes 0)" if inc else "**a difference**",
                )
            )
        log("")
    log("saved: %s" % os.path.join(RES, "applicability_domain.csv"))
    log("      %s" % os.path.join(RES, "applicability_domain_filter.csv"))
    log("      %s" % os.path.join(RES, "applicability_domain_summary.txt"))
    log.save(Path(RES) / "applicability_domain_summary.txt")


if __name__ == "__main__":
    main()
