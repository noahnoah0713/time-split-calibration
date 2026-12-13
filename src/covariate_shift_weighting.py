"""Correcting for covariate shift - does density-ratio weighting from a domain classifier work?

Why this is needed (one named prescription was still untried)
-------------------------------------------------------------
The paper tries four prescriptions - post-hoc recalibration (§10), prior
estimation (§10.2), recency weighting (§20) and class weighting during
training (§23). The first prescription in the distribution-shift literature
is missing: importance-weighted ERM under covariate shift. A sweep of the
repository finds no script using a density ratio, a propensity or an
importance weight (checked 2026-10-19).

What makes that more awkward is that the material for those weights is
already in §13.1. The era classifier tells 'approved from 2010?' from
structure alone at AUC 0.6835 / 0.7917, and its probability is the density
ratio estimate:

    w(x) = p_post(x) / p_pre(x)  proportional to  P(post|x) / (1 - P(post|x))

If a referee writes 'why was domain adaptation not tried', there is nothing
to answer with. This script fills that gap.

How this differs from the recency weighting of §20
--------------------------------------------------
Recency weighting weights along one axis, the approval year. Importance
weighting weights on the whole molecular structure - it concentrates weight
on the molecules that look like they belong in the held-out set. A compound
from the same year gets more weight if its structure leans to the future.
They are different prescriptions.

Does it use the held-out labels - no
------------------------------------
The era classifier never touches the label y. It uses only which era a
molecule belongs to, which is known at deployment (the molecules to be
scored are in hand). So, unlike D in §10 or W1 in §23, this prescription is
deployable in principle - subject to having collected the structures of the
future molecules (it is transductive). That condition belongs in the text.

Weighting is not free
---------------------
A density ratio has heavy tails. When the weight concentrates on a few
molecules the effective sample collapses, so every arm reports
n_eff = (sum w)^2 / sum w^2 and arms at different clipping levels sit side
by side. The clipping level is chosen by the honest protocol of §20, inside
the training set alone: the training set is split by time again, fitted on
the earlier part and selected on the later. The held-out set plays no part
in the selection.

Usage
-----
    python src/covariate_shift_weighting.py              # 50 control repeats
    python src/covariate_shift_weighting.py --reps 200   # the repeat count of §8

Output
------
    results/covariate_shift_weighting.csv
    results/covariate_shift_weighting_summary.txt
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared as S

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
log = S.Log()

N_FOLD = 5
INNER_CUT = 2000  # the year that splits the training set internally (the thinking of §20)
CAPS = [None, 20.0, 10.0, 5.0, 2.0]  # density-ratio clipping levels
TOL = 5e-4


def era_oof_prob(X, era, seed=S.SEED):
    """Out-of-fold probability for the era label (0=before, 1=after). The label y is not used."""
    p = np.zeros(len(era), dtype=float)
    skf = StratifiedKFold(n_splits=N_FOLD, shuffle=True, random_state=seed)
    for tri, tei in skf.split(X, era):
        m = S.make_model().fit(X[tri], era[tri])
        p[tei] = m.predict_proba(X[tei])[:, 1]
    return p


def dens_ratio(p_post, cap):
    """w = P(post|x)/(1-P(post|x)), clipped at cap where one is given."""
    q = np.clip(p_post, S.EPS, 1 - S.EPS)
    w = q / (1.0 - q)
    if cap is not None:
        w = np.minimum(w, cap)
    w = w / w.mean()  # normalised to mean 1 (the scale is meaningless)
    return w


def n_eff(w):
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / np.sum(w**2))


def score(y, p):
    d = S.decompose(y, p)
    return {
        "auroc": float(roc_auc_score(y, p)),
        "ece": S.ece(y, p),
        "slope": S.calib_slope(y, p),
        "brier": float(np.mean((np.asarray(y) - p) ** 2)),
        "rel": d["reliability"],
        "res": d["resolution"],
        "mean_pred": float(np.mean(p)),
    }


def run(name, fn, reps, ref_pc, ref_ep):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values
    tr_m, te_m = S.temporal_masks(df)
    tr, te = np.where(tr_m)[0], np.where(te_m)[0]
    rate_tr, rate_te = float(y[tr].mean()), float(y[te].mean())

    # ---- the era classifier (the label y is not used) ----
    era = te_m.astype(int)
    p_post = era_oof_prob(X, era)
    era_auc = float(roc_auc_score(era, p_post))

    log("=" * 126)
    log(
        "%s   train %d (positive rate %.4f) / held out %d (%.4f)   %d control repeats"
        % (name, len(tr), rate_tr, len(te), rate_te, reps)
    )
    log("  era classifier OOF AUC %.4f" % era_auc)
    if ref_ep is not None:
        q = ref_ep[ref_ep.dataset == name]
        if len(q):
            log(
                "  %.4f away from the era AUC of §13.1, %.4f - the cross-validation folds "
                "differ, so they need not agree (only that it is the same task and model)."
                % (float(q.era_auc.iloc[0]), era_auc - float(q.era_auc.iloc[0]))
            )
    log("=" * 126)

    # ---- the baseline: no weighting (= §8) ----
    p_base = S.make_model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    s0 = score(y[te], p_base)
    if ref_pc is not None:
        q = ref_pc[(ref_pc.dataset.str.startswith(name)) & (ref_pc.setting.str.startswith("T"))]
        if len(q):
            d0 = abs(float(q.ECE.iloc[0]) - s0["ece"])
            log(
                "  difference from the §8 time-split ECE %.2e -> %s"
                % (d0, "same" if d0 < TOL else "**differs - stopping**")
            )
            assert d0 < TOL, "failed to reproduce §8"

    rows = [
        dict(
            s0,
            dataset=name,
            arm="W0. no weighting (= §8)",
            cap=np.nan,
            n_eff=float(len(tr)),
            w_max=1.0,
            kind="outer",
        )
    ]

    log("")
    log(
        "%-26s %9s %9s %9s %9s %9s %9s %9s"
        % ("arm", "cap", "effective n", "max w", "AUROC", "ECE", "slope", "resolution")
    )
    log("-" * 126)
    log(
        "%-26s %9s %9.1f %9.2f %9.4f %9.4f %9.4f %9.4f"
        % (
            "W0. no weighting (= §8)",
            "—",
            float(len(tr)),
            1.0,
            s0["auroc"],
            s0["ece"],
            s0["slope"],
            s0["res"],
        )
    )

    for cap in CAPS:
        w = dens_ratio(p_post[tr], cap)
        m = S.make_model().fit(X[tr], y[tr], sample_weight=w)
        s = score(y[te], m.predict_proba(X[te])[:, 1])
        lab = (
            "IW. density ratio (no clipping)"
            if cap is None
            else "IW. density ratio clipped at %g" % cap
        )
        rows.append(
            dict(
                s,
                dataset=name,
                arm=lab,
                cap=(np.nan if cap is None else float(cap)),
                n_eff=n_eff(w),
                w_max=float(w.max()),
                kind="outer",
            )
        )
        log(
            "%-26s %9s %9.1f %9.2f %9.4f %9.4f %9.4f %9.4f"
            % (
                lab,
                "—" if cap is None else "%g" % cap,
                n_eff(w),
                float(w.max()),
                s["auroc"],
                s["ece"],
                s["slope"],
                s["res"],
            )
        )

    # ---- the honest protocol: the clipping level is chosen inside the training set ----
    log("")
    log(
        "honest selection - the training set is split again at %d (the held-out set is not used)"
        % INNER_CUT
    )
    i_fit = tr[yr[tr] < INNER_CUT]
    i_sel = tr[yr[tr] >= INNER_CUT]
    if len(i_fit) < 50 or len(i_sel) < 30 or len(np.unique(y[i_sel])) < 2:
        log("  the inner split is too small - honest selection skipped")
        best_cap, best_lab = None, "honest selection not possible"
    else:
        i_era = np.zeros(len(y), dtype=int)
        i_era[i_sel] = 1
        sub = np.concatenate([i_fit, i_sel])
        i_p = np.zeros(len(y), dtype=float)
        i_p[sub] = era_oof_prob(X[sub], i_era[sub])
        log(
            "  inner fit %d (to %d) / inner selection %d (%d-%d), inner era AUC %.4f"
            % (
                len(i_fit),
                int(yr[i_fit].max()),
                len(i_sel),
                int(yr[i_sel].min()),
                int(yr[i_sel].max()),
                float(roc_auc_score(i_era[sub], i_p[sub])),
            )
        )
        log("  %-26s %9s %9s %9s %9s" % ("arm", "cap", "effective n", "inner ECE", "inner AUROC"))
        best = None
        for cap in CAPS:
            w = dens_ratio(i_p[i_fit], cap)
            m = S.make_model().fit(X[i_fit], y[i_fit], sample_weight=w)
            s = score(y[i_sel], m.predict_proba(X[i_sel])[:, 1])
            lab = (
                "IW. density ratio (no clipping)"
                if cap is None
                else "IW. density ratio clipped at %g" % cap
            )
            rows.append(
                dict(
                    s,
                    dataset=name,
                    arm="inner " + lab,
                    cap=(np.nan if cap is None else float(cap)),
                    n_eff=n_eff(w),
                    w_max=float(w.max()),
                    kind="inner",
                )
            )
            log(
                "  %-26s %9s %9.1f %9.4f %9.4f"
                % (lab, "—" if cap is None else "%g" % cap, n_eff(w), s["ece"], s["auroc"])
            )
            if best is None or s["ece"] < best[1]:
                best = (cap, s["ece"], lab)
        best_cap, best_lab = best[0], best[2]
        log("  -> honest selection: **%s** (inner ECE %.4f)" % (best_lab, best[1]))

    # ---- the ratio for the chosen arm ----
    sel = [
        r
        for r in rows
        if r["kind"] == "outer"
        and r["arm"] == (best_lab if best_cap is not None else "IW. density ratio (no clipping)")
    ]
    ctrl_rows = []
    if sel:
        for tag, mt, mr in (("R1", False, False), ("R3", True, True)):
            E, _cauc = [], []
            for i in range(reps):
                r = np.random.default_rng(S.SEED + i)
                perm = r.permutation(len(y))
                ti, ri = perm[: len(te)], perm[len(te) :]
                if mt:
                    ti = S.subsample_to_rate(y, ti, rate_te, r)
                if mr:
                    ri = S.subsample_to_rate(y, ri, rate_tr, r)
                if len(np.unique(y[ti])) < 2 or len(np.unique(y[ri])) < 2:
                    continue
                if len(ti) < 30 or len(ri) < 100:
                    continue
                # the same prescription is applied to the control - seeing its effect fairly
                # means running the same procedure on the control side.
                e2 = np.zeros(len(y), dtype=int)
                e2[ti] = 1
                s2 = np.concatenate([ri, ti])
                pp2 = np.zeros(len(y), dtype=float)
                pp2[s2] = era_oof_prob(X[s2], e2[s2])
                _cauc.append(float(roc_auc_score(e2[s2], pp2[s2])))
                w2 = dens_ratio(pp2[ri], best_cap)
                mm = S.make_model().fit(X[ri], y[ri], sample_weight=w2)
                E.append(S.ece(y[ti], mm.predict_proba(X[ti])[:, 1]))
            c = float(np.mean(E)) if E else float("nan")
            ctrl_rows.append(
                {
                    "dataset": name,
                    "arm": sel[0]["arm"],
                    "control": tag,
                    "ctrl_ece": c,
                    "n_rep_valid": len(E),
                    "ctrl_era_auc": (float(np.mean(_cauc)) if _cauc else float("nan")),
                    "ratio": (sel[0]["ece"] / c if c == c and c > 0 else float("nan")),
                }
            )
        log("")
        log("  the ratio of the chosen arm (the same prescription was applied to the control)")
        for cr in ctrl_rows:
            log(
                "    %-4s control ECE %.4f (%d valid repeats) -> ratio %.2f  "
                "[control era AUC %.4f - these are random splits, so it should sit near 0.5, "
                "and then the weights are close to 1 and the prescription does nothing]"
                % (
                    cr["control"],
                    cr["ctrl_ece"],
                    cr["n_rep_valid"],
                    cr["ratio"],
                    cr["ctrl_era_auc"],
                )
            )
    log("")
    return rows, ctrl_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=50)
    a = ap.parse_args()
    log(
        "Correcting for covariate shift - does density-ratio weighting from a domain classifier work?"
    )
    log(
        "w(x) = P(post|x)/(1-P(post|x)), normalised to mean 1, clipped at %s"
        % ", ".join("nothing" if c is None else "%g" % c for c in CAPS)
    )
    log(
        "The era classifier does not use the label y - this prescription is deployable in principle"
    )
    log("(subject to having collected the structures of the future molecules).")
    log("%d control repeats, seed %d" % (a.reps, S.SEED))
    log("")

    def rd(n):
        p = os.path.join(RES, n)
        return pd.read_csv(p) if os.path.exists(p) else None

    pc, ep = rd("prevalence_control.csv"), rd("era_permutation.csv")
    rows, ctrl = [], []
    for name, fn in S.DATASETS:
        x, c = run(name, fn, a.reps, pc, ep)
        rows += x
        ctrl += c
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "covariate_shift_weighting.csv"), index=False, encoding="utf-8")
    if ctrl:
        pd.DataFrame(ctrl).to_csv(
            os.path.join(RES, "covariate_shift_weighting_ctrl.csv"), index=False, encoding="utf-8"
        )

    log("=" * 126)
    log("verdict")
    log("=" * 126)
    log("[how to read] A lower ECE with the resolution collapsing alongside is not a")
    log("              prescription - flattening the predictions lowers ECE (the trap of §20).")
    log(
        "              Read the effective n too: a density ratio has heavy tails and eats the sample."
    )
    log("")
    for d, g in out[out.kind == "outer"].groupby("dataset", sort=False):
        w0 = g[g.arm.str.startswith("W0")].iloc[0]
        iw = g[g.arm.str.startswith("IW")]
        best = iw.loc[iw.ece.idxmin()]
        log("  %s" % d)
        log(
            "    no weighting  ECE %.4f / AUROC %.4f / resolution %.4f / effective n %.0f"
            % (w0.ece, w0.auroc, w0.res, w0.n_eff)
        )
        log(
            "    best IW       ECE %.4f (%s) / AUROC %.4f / resolution %.4f / effective n %.0f"
            % (best.ece, best.arm, best.auroc, best.res, best.n_eff)
        )
        log(
            "    ECE change %+.4f, resolution change %+.4f, effective n %.0f -> %.0f (%.0f%% lost)"
            % (
                best.ece - w0.ece,
                best.res - w0.res,
                w0.n_eff,
                best.n_eff,
                100.0 * (1 - best.n_eff / w0.n_eff),
            )
        )
        if best.ece < w0.ece and best.res >= w0.res * 0.8:
            log("    -> **ECE fell and the resolution held. A candidate prescription.**")
        elif best.ece < w0.ece:
            log("    -> ECE fell but the resolution collapsed with it. The trap of §20.")
        else:
            log("    -> **no clipping level lowers ECE. Not a prescription.**")
        log("")
    log("saved: %s" % os.path.join(RES, "covariate_shift_weighting.csv"))
    log.save(Path(RES) / "covariate_shift_weighting_summary.txt")


if __name__ == "__main__":
    main()
