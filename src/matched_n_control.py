"""
Prevalence control matched on sample size, with more permutations (2026-09-28).

Why this is needed
------------------
§7 states the design principle: the random split is decomposed at the same
held-out size as the time split, so both columns sit on the same sample size.
But R2 and R3 in §7.1 and §8 shrink the control's n while subsampling to
match prevalence:

    DILIrank  control n=92   against time split n=156
    DICTrank  control n=189  against time split n=267

ECE, reliability and resolution are all biased upward by small per-bin counts.
For the squared terms the bias is exactly delta = sum_b (n_b/N).o_b(1-o_b)/n_b,
which is the quantity bin_noise() computes below; ECE is an absolute deviation,
so its own bias is about the square root of that. The bias has two consequences:

  (1) The permutation p is invalid. The observed value comes from n=156 and
      the 200 null draws from n=92. The two distributions differ even when
      the null is true, so this p is not a p for 'no difference'.
  (2) The calibration share is biased. d_rel = rel_T - rel_C is biased down
      by (delta_T - delta_C) and d_res up by the same amount; the
      denominator cancels, so the share alone is biased down by
      |d_delta|/denominator. The headline 80.6% / 53.6% is therefore likely
      to be reported lower than it is.

The fix
-------
Subsample the time-split held-out set, without replacement, to the control's
n. The held-out set already sits at the target prevalence (30.8% / 61.4%), so
a stratified subsample preserves it. Both sides then share an n, the bias
cancels and the permutation p becomes valid.

The permutation count goes from 200 to 2000 at the same time. At 200 the
floor on p is 1/201 = 0.0050, which prints five-sigma evidence (the era
classifier of §13) and p about 0.03 evidence (DICTrank R3 in §8) as the same
number.

The experiments
---------------
  M1. R1/R2/R3 x {the old way, the n-matched way} - ECE ratio and p
  M2. R1/R2/R3 x n-matched - the calibration share of the Brier
      decomposition (two-term and three-term denominators)
  M3. 2000 permutations of the era classifier (§13(a) recomputed)

Usage
-----
    python src/matched_n_control.py --skip-era      # M1 and M2 only, about 25 min  <- start here
    python src/matched_n_control.py --perm 1000     # with M3, 4-5 hours (use nohup)
    python src/matched_n_control.py --quick         # reps 30 / perm 100, a plumbing check (2-3 min)

Each M3 permutation needs five 5-fold XGBoost fits, so 1000 of them takes
over two hours per dataset. M1 and M2 are what corrects the headline numbers,
so run those first with --skip-era and leave M3 for overnight.

Output
------
    results/matched_n_control.csv
    results/matched_n_control_summary.txt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _shared as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
log = S.Log()


# ------------------------------------------------------------ stratified subsample
def stratified_subsample(y, idx, n_target, rng):
    """Draw n_target from idx without replacement, preserving the positive rate as far as possible."""
    pos = idx[y[idx] == 1]
    neg = idx[y[idx] == 0]
    rate = len(pos) / len(idx)
    n_pos = int(round(n_target * rate))
    n_pos = max(1, min(n_pos, len(pos)))
    n_neg = n_target - n_pos
    if n_neg > len(neg):
        n_neg = len(neg)
        n_pos = n_target - n_neg
    if n_pos < 1 or n_neg < 1:
        return None
    return np.concatenate(
        [rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)]
    )


def bin_noise(y, p, n_bins=S.N_BINS):
    """Bias of the squared bin terms, delta = sum_b n_b/N . o_b(1-o_b)/n_b.

    Exact for reliability and resolution. ECE is an absolute deviation, so its
    own bias is about the square root of this, not this.
    """
    edges = np.linspace(0, 1, n_bins + 1)
    N = len(p)
    tot = 0.0
    for i in range(n_bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= 1)
        if m.sum() == 0:
            continue
        o = y[m].mean()
        tot += o * (1 - o) / N
    return float(tot)


# ------------------------------------------------------------ M1 + M2
def run_prevalence(name, path, reps):
    df = S.load(DATA / path)
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    tr, te = S.temporal_masks(df)
    te_idx = np.where(te)[0]
    n_test = len(te_idx)
    rate_t = float(y[te].mean())
    rate_tr = float(y[tr].mean())

    log("=" * 100)
    log(f"{name}   train {int(tr.sum())} / held-out {n_test}")
    log(f"  held-out positive rate {rate_t:.4f}  training positive rate {rate_tr:.4f}")
    log("=" * 100)

    m = S.make_model().fit(X[tr], y[tr])
    p_te_full = m.predict_proba(X[te])[:, 1]
    ece_T_full = S.ece(y[te], p_te_full)
    dec_T_full = S.decompose(y[te], p_te_full)
    log(
        f"\n  [T, whole] n={n_test}  ECE {ece_T_full:.4f}  "
        f"AUROC {roc_auc_score(y[te], p_te_full):.4f}  "
        f"rel {dec_T_full['reliability']:.4f}  res {dec_T_full['resolution']:.4f}  "
        f"bin noise delta {bin_noise(y[te], p_te_full):.4f}"
    )

    rows = []
    for base, target_te, target_tr in (
        ("R1", None, None),
        ("R2", rate_t, None),
        ("R3", rate_t, rate_tr),
    ):
        # --- 200 control repeats ---
        ece_c, rel_c, res_c, unc_c, n_c, auc_c, dlt_c = [], [], [], [], [], [], []
        for i in range(reps):
            r = np.random.default_rng(S.SEED + i)
            perm = r.permutation(len(y))
            ti, ri = perm[:n_test], perm[n_test:]
            if target_te is not None:
                ti = S.subsample_to_rate(y, ti, target_te, r)
            if target_tr is not None:
                ri = S.subsample_to_rate(y, ri, target_tr, r)
            if len(np.unique(y[ti])) < 2 or len(np.unique(y[ri])) < 2:
                continue
            mm = S.make_model().fit(X[ri], y[ri])
            pp = mm.predict_proba(X[ti])[:, 1]
            d = S.decompose(y[ti], pp)
            ece_c.append(S.ece(y[ti], pp))
            rel_c.append(d["reliability"])
            res_c.append(d["resolution"])
            unc_c.append(d["uncertainty"])
            n_c.append(len(ti))
            auc_c.append(roc_auc_score(y[ti], pp))
            dlt_c.append(bin_noise(y[ti], pp))
        n_ctrl = int(round(float(np.mean(n_c))))

        # --- the observed side: (a) the whole n, (b) subsampled to the control's n ---
        ece_Tm, rel_Tm, res_Tm, unc_Tm, dlt_Tm = [], [], [], [], []
        if n_ctrl < n_test:
            for i in range(reps):
                r = np.random.default_rng(10_000 + S.SEED + i)
                si = stratified_subsample(y, te_idx, n_ctrl, r)
                if si is None or len(np.unique(y[si])) < 2:
                    continue
                ps = p_te_full[np.searchsorted(te_idx, si)]
                d = S.decompose(y[si], ps)
                ece_Tm.append(S.ece(y[si], ps))
                rel_Tm.append(d["reliability"])
                res_Tm.append(d["resolution"])
                unc_Tm.append(d["uncertainty"])
                dlt_Tm.append(bin_noise(y[si], ps))
        else:
            ece_Tm = [ece_T_full]
            rel_Tm = [dec_T_full["reliability"]]
            res_Tm = [dec_T_full["resolution"]]
            unc_Tm = [dec_T_full["uncertainty"]]
            dlt_Tm = [bin_noise(y[te], p_te_full)]

        def share(dr, ds):
            return 100 * dr / (dr + ds) if (dr + ds) else np.nan

        # the old way (observed at the whole n, control at the reduced n)
        dR_old = dec_T_full["reliability"] - float(np.mean(rel_c))
        dS_old = float(np.mean(res_c)) - dec_T_full["resolution"]
        ratio_old = ece_T_full / float(np.mean(ece_c))
        r_ge_old = int(sum(1 for e in ece_c if e >= ece_T_full))
        p_old = (1 + r_ge_old) / (1 + len(ece_c))

        # the n-matched way (both at n_ctrl)
        ece_Tm_mean = float(np.mean(ece_Tm))
        dR_new = float(np.mean(rel_Tm)) - float(np.mean(rel_c))
        dS_new = float(np.mean(res_c)) - float(np.mean(res_Tm))
        ratio_new = ece_Tm_mean / float(np.mean(ece_c))
        # p: the median of the subsampled observed distribution is used as the observed value (conservative)
        obs_med = float(np.median(ece_Tm))
        r_ge_new = int(sum(1 for e in ece_c if e >= obs_med))
        p_new = (1 + r_ge_new) / (1 + len(ece_c))

        log(f"\n[{base}]  {len(ece_c)}/{reps} valid   control n={n_ctrl}")
        log(
            f"    control      ECE {np.mean(ece_c):.4f} +- {np.std(ece_c):.4f}"
            f"   rel {np.mean(rel_c):.4f}  res {np.mean(res_c):.4f}"
            f"   δ {np.mean(dlt_c):.4f}"
        )
        log(
            f"    [old]     observed n={n_test}  ECE {ece_T_full:.4f}"
            f"   ratio {ratio_old:.2f}   p {p_old:.4f}"
            f"   calibration share {share(dR_old, dS_old):.1f}%"
        )
        log(
            f"    [matched] observed n={n_ctrl}   ECE {ece_Tm_mean:.4f} (median {obs_med:.4f})"
            f"   ratio {ratio_new:.2f}   p {p_new:.4f}"
            f"   calibration share {share(dR_new, dS_new):.1f}%"
            f"   δ {np.mean(dlt_Tm):.4f}"
        )
        log(
            f"    delta difference (observed - control) old {bin_noise(y[te],p_te_full)-np.mean(dlt_c):+.4f}"
            f"  -> matched {np.mean(dlt_Tm)-np.mean(dlt_c):+.4f}"
        )

        rows.append(
            dict(
                dataset=name,
                baseline=base,
                n_rep=len(ece_c),
                n_test_temporal=n_test,
                n_ctrl=n_ctrl,
                ece_ctrl=float(np.mean(ece_c)),
                ece_ctrl_sd=float(np.std(ece_c)),
                rel_ctrl=float(np.mean(rel_c)),
                res_ctrl=float(np.mean(res_c)),
                unc_ctrl=float(np.mean(unc_c)),
                delta_ctrl=float(np.mean(dlt_c)),
                ece_T_full=ece_T_full,
                ratio_old=ratio_old,
                p_old=p_old,
                share_old=share(dR_old, dS_old),
                ece_T_matched=ece_Tm_mean,
                ece_T_matched_med=obs_med,
                ratio_new=ratio_new,
                p_new=p_new,
                share_new=share(dR_new, dS_new),
                rel_T_matched=float(np.mean(rel_Tm)),
                res_T_matched=float(np.mean(res_Tm)),
                delta_T_matched=float(np.mean(dlt_Tm)),
                d_rel_old=dR_old,
                d_res_old=dS_old,
                d_rel_new=dR_new,
                d_res_new=dS_new,
            )
        )
    return rows


# ------------------------------------------------------------ M3 more era-classifier permutations
def run_era(name, path, n_perm):
    from sklearn.model_selection import StratifiedKFold

    df = S.load(DATA / path)
    X = S.featurize(df["smiles"].tolist())
    era = (df["approval_year"].values >= S.CUTOFF).astype(int)

    def cv_auc(labels, seed=S.SEED):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(len(labels))
        for tri, tei in skf.split(X, labels):
            mm = S.make_model().fit(X[tri], labels[tri])
            oof[tei] = mm.predict_proba(X[tei])[:, 1]
        return roc_auc_score(labels, oof)

    obs = cv_auc(era)
    log("=" * 100)
    log(f"{name}  era classifier, {n_perm} permutations   observed AUC {obs:.4f}")
    log("=" * 100)
    null = []
    for i in range(n_perm):
        r = np.random.default_rng(S.SEED + i)
        null.append(cv_auc(r.permutation(era), seed=S.SEED))
        if (i + 1) % max(1, n_perm // 10) == 0:
            log(f"    {i+1}/{n_perm}  null mean {np.mean(null):.4f}")
    null = np.array(null)
    r_ge = int((null >= obs).sum())
    p = (1 + r_ge) / (1 + len(null))
    log(
        f"  null mean {null.mean():.4f} (SD {null.std():.4f})  "
        f"2.5–97.5 {np.percentile(null,2.5):.4f}–{np.percentile(null,97.5):.4f}"
    )
    log(
        f"  at or above the observed value {r_ge}/{len(null)}   p (Phipson-Smyth) = {p:.6f}"
        f"   floor 1/{len(null)+1} = {1/(len(null)+1):.6f}"
    )
    z = (obs - null.mean()) / null.std() if null.std() else np.nan
    log(f"  z against the null SD = {z:.1f}")
    return dict(
        dataset=name,
        era_auc=obs,
        n_perm=len(null),
        null_mean=float(null.mean()),
        null_sd=float(null.std()),
        n_ge=r_ge,
        p=p,
        p_floor=1 / (len(null) + 1),
        z=z,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--perm", type=int, default=1000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument(
        "--skip-era",
        action="store_true",
        help="M3 (era classifier permutations) skipped. M1 and M2 finish in about 25 minutes.",
    )
    a = ap.parse_args()
    if a.quick:
        a.reps, a.perm = 30, 100

    log("Prevalence control matched on sample size, with more permutations")
    log(
        f"{a.reps} control repeats, {a.perm} era-classifier permutations, seed {S.SEED}, cut-off {S.CUTOFF}"
    )
    log("")

    rows = []
    for nm, f in S.DATASETS:
        rows += run_prevalence(nm, f, a.reps)
        log("")
    pd.DataFrame(rows).to_csv(RES / "matched_n_control.csv", index=False)

    era = []
    if not a.skip_era:
        for nm, f in S.DATASETS:
            era.append(run_era(nm, f, a.perm))
            log("")
        pd.DataFrame(era).to_csv(RES / "matched_n_era_permutation.csv", index=False)

    log("=" * 100)
    log("verdict")
    log("=" * 100)
    log("")
    log(
        f"{'dataset':10s} {'control':5s} {'ratio (old)':>10s} {'ratio (match)':>10s}"
        f" {'p (old)':>9s} {'p (match)':>9s} {'share (old)':>10s} {'share (match)':>10s}"
    )
    log("-" * 100)
    for r in rows:
        log(
            f"{r['dataset']:10s} {r['baseline']:5s} {r['ratio_old']:10.2f} {r['ratio_new']:10.2f}"
            f" {r['p_old']:9.4f} {r['p_new']:9.4f}"
            f" {r['share_old']:9.1f}% {r['share_new']:9.1f}%"
        )
    log("")
    log("[how to read] The 'match' columns put both sides at the same n. A share that")
    log("              rises under 'match' means the earlier headline (80.6% / 53.6%)")
    log("              was biased down by the difference in sample size. The ratio can")
    log(
        "              fall instead, since the control ECE is no longer inflated by a small n. Both are expected."
    )
    if era:
        log("")
        for e in era:
            log(
                f"{e['dataset']:10s} era classifier AUC {e['era_auc']:.4f}  "
                f"p {e['p']:.6f} (floor {e['p_floor']:.6f})  z {e['z']:.1f}"
            )
        log("  A p that has come off the floor leaves room in the §15 FDR correction.")
    log("")
    log(f"saved: {RES/'matched_n_control.csv'}")
    if era:
        log(f"      {RES/'matched_n_era_permutation.csv'}")
    log(f"      {RES/'matched_n_control_summary.txt'}")
    log.save(RES / "matched_n_control_summary.txt")


if __name__ == "__main__":
    main()
