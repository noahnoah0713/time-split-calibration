"""
Recompute the headline results on non-overlapping subsets (2026-09-28).

Why this is needed
------------------
§18, 'methodological choices', says:

    The two datasets share most of their compounds. (...) 'reproduced in
    two datasets' is not a reproduction in two independent samples but a
    confirmation in the same chemical space with the endpoint changed. A
    real independent check would recompute the headline results on
    non-overlapping subsets - which was not done.

This script does that. Keeping only the molecules absent from the other
dataset by InChIKey14, it recomputes the headline results (AUROC, ECE and
the Murphy decomposition). The two estimates then share no molecule at all,
so the reproduction becomes one in independent samples.

Three designs
-------------
V1  fully disjoint    : exclusive molecules on both sides. No molecule
                        shared between the datasets appears in training or
                        in the held-out set. The strongest independence and
                        the smallest n.
V2  held-out disjoint : the whole training set (<2010) with only the
                        held-out set exclusive. No training sample is lost
                        and the molecules used for evaluation do not overlap.
V3  held-out shared   : the control for V2. The whole training set, with a
                        held-out set of shared molecules. The difference
                        between V2 and V3 is whether the overlap produced
                        the result. (V2 and V3 use the same model and differ
                        only in which molecules are evaluated.)
V1c reduced training  : the confounding control for V1. V1 mixes the effect
                        of using exclusive molecules with the effect of a
                        smaller training sample. V1c draws the same number
                        (180 / 199) at random from the whole training set,
                        applies it to the same held-out set and averages
                        over N_SHRINK draws. V1 about V1c means V1's loss is
                        simply the smaller training sample; V1 below V1c
                        means something further is going on with the
                        exclusive molecules.

Each design gets a random-split control (R1) at the same (training n,
held-out n) over reps repeats, giving an ECE ratio and a Phipson-Smyth p.

Handling the small samples honestly
-----------------------------------
The exclusive DILIrank held-out set holds 21 molecules (6 positive, 15
negative). Computing ECE over 10 bins puts about two per bin and the number
means nothing. So:
  - the held-out n and the positive/negative counts are always printed
  - ECE and AUROC carry a bootstrap 2.5-97.5 interval
  - a row with n_test < MIN_N (=40) or a minority class below 10 is marked
    'underpowered' and must not be used in a conclusion.
That the sample is too small is itself a result - the numbers are kept
rather than deleted.

Run
---
    python src/disjoint_subset.py              # reps 200 (default)
    python src/disjoint_subset.py --reps 30    # a check
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _shared as S

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

MIN_N = 40  # below this, the row is marked underpowered
MIN_MINORITY = 10  # a minority class below this marks the row underpowered
N_BOOT = 2000
N_SHRINK = 20  # repeats of the V1c reduced-training control

log = S.Log()


def boot_ci(y, p, fn, n_boot=N_BOOT, seed=S.SEED):
    """A 2.5-97.5 bootstrap interval on the observed sample. Resamples with one class only are discarded."""
    r = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = r.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        try:
            vals.append(fn(y[idx], p[idx]))
        except Exception:
            continue
    if len(vals) < 100:
        return (np.nan, np.nan, len(vals))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), len(vals))


def evaluate(X, y, tr_idx, te_idx):
    """Fit on the training indices and measure on the held-out ones. The measures are the _shared implementations."""
    m = S.make_model().fit(X[tr_idx], y[tr_idx])
    p = m.predict_proba(X[te_idx])[:, 1]
    yt = y[te_idx]
    d = S.decompose(yt, p)
    return dict(
        auroc=float(roc_auc_score(yt, p)),
        ece=S.ece(yt, p),
        slope=S.calib_slope(yt, p),
        rel=d["reliability"],
        res=d["resolution"],
        unc=d["uncertainty"],
        p_hat=p,
        y_true=yt,
    )


def random_control(X, y, n_train, n_test, reps):
    """A random-split control at the same (training n, held-out n). No time information is used."""
    eces, aucs, rels, ress = [], [], [], []
    N = len(y)
    for i in range(reps):
        r = np.random.default_rng(S.SEED + i)
        perm = r.permutation(N)
        te_i, tr_i = perm[:n_test], perm[n_test : n_test + n_train]
        if len(np.unique(y[te_i])) < 2 or len(np.unique(y[tr_i])) < 2:
            continue
        m = S.make_model().fit(X[tr_i], y[tr_i])
        pp = m.predict_proba(X[te_i])[:, 1]
        d = S.decompose(y[te_i], pp)
        eces.append(S.ece(y[te_i], pp))
        aucs.append(float(roc_auc_score(y[te_i], pp)))
        rels.append(d["reliability"])
        ress.append(d["resolution"])
    return (np.array(eces), np.array(aucs), np.array(rels), np.array(ress))


def flag(n_test, n_pos, n_neg):
    if n_test < MIN_N or min(n_pos, n_neg) < MIN_MINORITY:
        return "underpowered"
    return ""


def run_shrunk(name, X, y, tr_mask, te_idx, n_train_cap, reps):
    """V1c - draw n_train_cap at random from the whole training set and evaluate the same held-out set.

    The confounding control that isolates V1's 'the training sample is
    small' effect. Averaged over N_SHRINK draws; the control (R1) is at the
    same (training n, held-out n) as V1, so the same function is reused.
    """
    pool = np.where(tr_mask)[0]
    n_pos = int(y[te_idx].sum())
    n_neg = len(te_idx) - n_pos
    fl = flag(len(te_idx), n_pos, n_neg)
    log(
        f"\n  --- V1c. reduced-training control ({n_train_cap} drawn at random from the whole training set, "
        f"averaged over {N_SHRINK})"
    )
    log(
        f"      train n={n_train_cap} (of {len(pool)})   "
        f"held out n={len(te_idx)} ({n_pos} positive / {n_neg} negative)"
        + (f"   <-- {fl}" if fl else "")
    )

    A, E, R, S_, SL = [], [], [], [], []
    for i in range(N_SHRINK):
        r = np.random.default_rng(20_000 + S.SEED + i)
        tri = r.choice(pool, n_train_cap, replace=False)
        if len(np.unique(y[tri])) < 2:
            continue
        m = S.make_model().fit(X[tri], y[tri])
        pp = m.predict_proba(X[te_idx])[:, 1]
        d = S.decompose(y[te_idx], pp)
        A.append(float(roc_auc_score(y[te_idx], pp)))
        E.append(S.ece(y[te_idx], pp))
        R.append(d["reliability"])
        S_.append(d["resolution"])
        SL.append(S.calib_slope(y[te_idx], pp))
    if not A:
        log("      cannot be computed")
        return None
    A, E, R, S_ = map(np.array, (A, E, R, S_))
    log(
        f"      time split  AUROC {A.mean():.4f} +- {A.std(ddof=1):.4f}   "
        f"ECE {E.mean():.4f} ± {E.std(ddof=1):.4f}   "
        f"calibration slope {np.mean(SL):.4f}"
    )
    log(f"                rel {R.mean():.4f}  res {S_.mean():.4f}")

    ec, ac, rc, sc = random_control(X, y, n_train_cap, len(te_idx), reps)
    if len(ec) == 0:
        log("      the control cannot be computed")
        return None
    ratio = E.mean() / ec.mean()
    r_ge = int((ec >= E.mean()).sum())
    pv = (1 + r_ge) / (1 + len(ec))
    d_rel = R.mean() - rc.mean()
    d_res = sc.mean() - S_.mean()
    share = 100 * d_rel / (d_rel + d_res) if (d_rel + d_res) else np.nan
    log(
        f"      random control {len(ec)} repeats   AUROC {ac.mean():.4f}   "
        f"ECE {ec.mean():.4f} ± {ec.std(ddof=1):.4f}"
    )
    log(
        f"      dAUROC {ac.mean()-A.mean():+.4f}   ECE ratio {ratio:.2f}   "
        f"at or above {r_ge}/{len(ec)}   p {pv:.4f}"
    )
    log(f"      Brier calibration share {share:.1f}%  " f"(Δrel {d_rel:+.4f} / Δres {d_res:+.4f})")
    return dict(
        dataset=name,
        variant="V1c",
        desc=f"reduced-training control ({n_train_cap} drawn at random, averaged over {N_SHRINK})",
        n_train=n_train_cap,
        n_test=len(te_idx),
        n_test_pos=n_pos,
        n_test_neg=n_neg,
        pos_rate_train=float(np.nan),
        pos_rate_test=float(y[te_idx].mean()),
        auroc=float(A.mean()),
        auroc_lo=float(A.min()),
        auroc_hi=float(A.max()),
        ece=float(E.mean()),
        ece_lo=float(E.min()),
        ece_hi=float(E.max()),
        slope=float(np.mean(SL)),
        rel=float(R.mean()),
        res=float(S_.mean()),
        unc=float(np.nan),
        ctrl_reps=len(ec),
        ctrl_auroc=float(ac.mean()),
        ctrl_ece=float(ec.mean()),
        ctrl_ece_sd=float(ec.std(ddof=1)),
        ctrl_rel=float(rc.mean()),
        ctrl_res=float(sc.mean()),
        delta_auroc=float(ac.mean() - A.mean()),
        ece_ratio=float(ratio),
        n_ge=r_ge,
        p_phipson_smyth=pv,
        d_rel=float(d_rel),
        d_res=float(d_res),
        share_calib=float(share),
        underpowered=bool(fl),
    )


def run_one(name, X, y, tr_mask, te_mask, variant, desc, sel_te, reps):
    """Compute one variant. sel_te is the boolean mask of the held-out set."""
    tr_idx = np.where(tr_mask)[0]
    te_idx = np.where(te_mask & sel_te)[0]
    n_pos = int(y[te_idx].sum())
    n_neg = len(te_idx) - n_pos
    fl = flag(len(te_idx), n_pos, n_neg)

    log(f"\n  --- {variant}. {desc}")
    log(
        f"      train n={len(tr_idx)} ({y[tr_idx].mean()*100:.1f}% positive)   "
        f"held out n={len(te_idx)} ({n_pos} positive / {n_neg} negative, "
        f"{y[te_idx].mean()*100:.1f}%)" + (f"   <-- {fl}" if fl else "")
    )
    if len(te_idx) < 10 or min(n_pos, n_neg) < 2:
        log("      cannot be computed (the held-out set is too small or has one class only)")
        return None

    ev = evaluate(X, y, tr_idx, te_idx)
    a_lo, a_hi, _ = boot_ci(ev["y_true"], ev["p_hat"], lambda yy, pp: float(roc_auc_score(yy, pp)))
    e_lo, e_hi, _ = boot_ci(ev["y_true"], ev["p_hat"], lambda yy, pp: S.ece(yy, pp))
    log(
        f"      time split  AUROC {ev['auroc']:.4f} [{a_lo:.3f}-{a_hi:.3f}]   "
        f"ECE {ev['ece']:.4f} [{e_lo:.3f}–{e_hi:.3f}]   "
        f"calibration slope {ev['slope']:.4f}"
    )
    log(f"                rel {ev['rel']:.4f}  res {ev['res']:.4f}  " f"unc {ev['unc']:.4f}")

    ec, ac, rc, sc = random_control(X, y, len(tr_idx), len(te_idx), reps)
    if len(ec) == 0:
        log("      the control cannot be computed")
        return None
    ratio = ev["ece"] / ec.mean()
    r_ge = int((ec >= ev["ece"]).sum())
    p = (1 + r_ge) / (1 + len(ec))
    d_rel = ev["rel"] - rc.mean()
    d_res = sc.mean() - ev["res"]
    share = 100 * d_rel / (d_rel + d_res) if (d_rel + d_res) else np.nan
    log(
        f"      random control {len(ec)} repeats   AUROC {ac.mean():.4f}   "
        f"ECE {ec.mean():.4f} ± {ec.std(ddof=1):.4f}"
    )
    log(
        f"      ΔAUROC {ac.mean()-ev['auroc']:+.4f}   "
        f"ECE ratio {ratio:.2f}   at or above {r_ge}/{len(ec)}   p {p:.4f}"
    )
    log(f"      Brier calibration share {share:.1f}%  " f"(Δrel {d_rel:+.4f} / Δres {d_res:+.4f})")

    return dict(
        dataset=name,
        variant=variant,
        desc=desc,
        n_train=len(tr_idx),
        n_test=len(te_idx),
        n_test_pos=n_pos,
        n_test_neg=n_neg,
        pos_rate_train=float(y[tr_idx].mean()),
        pos_rate_test=float(y[te_idx].mean()),
        auroc=ev["auroc"],
        auroc_lo=a_lo,
        auroc_hi=a_hi,
        ece=ev["ece"],
        ece_lo=e_lo,
        ece_hi=e_hi,
        slope=ev["slope"],
        rel=ev["rel"],
        res=ev["res"],
        unc=ev["unc"],
        ctrl_reps=len(ec),
        ctrl_auroc=float(ac.mean()),
        ctrl_ece=float(ec.mean()),
        ctrl_ece_sd=float(ec.std(ddof=1)),
        ctrl_rel=float(rc.mean()),
        ctrl_res=float(sc.mean()),
        delta_auroc=float(ac.mean() - ev["auroc"]),
        ece_ratio=float(ratio),
        n_ge=r_ge,
        p_phipson_smyth=p,
        d_rel=float(d_rel),
        d_res=float(d_res),
        share_calib=float(share),
        underpowered=bool(fl),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    args = ap.parse_args()

    log("Recomputing the headline results on non-overlapping subsets")
    log(
        f"{args.reps} random control repeats, seed {S.SEED}, cut-off {S.CUTOFF}, "
        f"{N_BOOT} bootstrap draws"
    )
    log(f"underpowered when held-out n < {MIN_N} or the minority class < {MIN_MINORITY}")

    frames = {n: S.load(DATA / f) for n, f in S.DATASETS}
    keys = {n: set(d["ikey14"].dropna()) for n, d in frames.items()}
    names = [n for n, _ in S.DATASETS]
    shared = keys[names[0]] & keys[names[1]]

    log("\n" + "=" * 96)
    log("compound overlap (first 14 characters of the InChIKey, the current analysis sets)")
    log("=" * 96)
    for n in names:
        log(
            f"  {n:10s} n={len(frames[n])}   shared {len(shared)} "
            f"= {len(shared)/len(frames[n])*100:.1f}%   "
            f"exclusive {len(frames[n]) - frames[n]['ikey14'].isin(shared).sum()}"
        )

    rows = []
    for name in names:
        df = frames[name]
        X = S.featurize(df["smiles"].tolist())
        y = df["y"].values
        tr_mask, te_mask = S.temporal_masks(df)
        is_shared = df["ikey14"].isin(shared).values
        excl = ~is_shared

        log("\n" + "=" * 96)
        log(
            f"{name}   n={len(df)}   train {int(tr_mask.sum())} / " f"held out {int(te_mask.sum())}"
        )
        log(
            f"  {int(excl.sum())} exclusive molecules "
            f"(train {int((tr_mask & excl).sum())} / "
            f"held out {int((te_mask & excl).sum())})"
        )
        log("=" * 96)

        # V1 fully disjoint - the training set is exclusive molecules too
        r = run_one(
            name,
            X,
            y,
            tr_mask & excl,
            te_mask,
            "V1",
            "fully disjoint (train and held-out both exclusive)",
            excl,
            args.reps,
        )
        if r:
            rows.append(r)
        # V1c reduced-training control - isolating V1's 'small sample' effect
        r = run_shrunk(
            name, X, y, tr_mask, np.where(te_mask & excl)[0], int((tr_mask & excl).sum()), args.reps
        )
        if r:
            rows.append(r)
        # V2 held-out disjoint - the whole training set
        r = run_one(
            name,
            X,
            y,
            tr_mask,
            te_mask,
            "V2",
            "held-out disjoint only (full training set)",
            excl,
            args.reps,
        )
        if r:
            rows.append(r)
        # V3 held-out shared - the control for V2
        r = run_one(
            name,
            X,
            y,
            tr_mask,
            te_mask,
            "V3",
            "held-out shared compounds (control for V2)",
            is_shared,
            args.reps,
        )
        if r:
            rows.append(r)
        # V0 everything - reproducing the reported values
        r = run_one(
            name,
            X,
            y,
            tr_mask,
            te_mask,
            "V0",
            "whole held-out set (reproducing the reported value)",
            np.ones(len(df), dtype=bool),
            args.reps,
        )
        if r:
            rows.append(r)

    if not rows:
        log("\nno results")
        return
    out = pd.DataFrame(rows)
    out.to_csv(RES / "disjoint_subset.csv", index=False)

    log("\n" + "=" * 96)
    log("summary")
    log("=" * 96)
    log(
        f"{'dataset':9s} {'design':4s} {'held n':>6s} {'pos/neg':>9s} "
        f"{'AUROC':>7s} {'ECE':>7s} {'ratio':>6s} {'p':>7s} {'share':>7s} note"
    )
    log("-" * 96)
    for r in rows:
        log(
            f"{r['dataset']:9s} {r['variant']:4s} {r['n_test']:6d} "
            f"{str(r['n_test_pos'])+'/'+str(r['n_test_neg']):>9s} "
            f"{r['auroc']:7.4f} {r['ece']:7.4f} {r['ece_ratio']:6.2f} "
            f"{r['p_phipson_smyth']:7.4f} {r['share_calib']:6.1f}% "
            f"{'underpowered' if r['underpowered'] else ''}"
        )
    log("-" * 96)
    log("[how to read]")
    log("  V0 has to match the reported values (§8, §7.1) - it checks the implementation.")
    log("  V2 against V3 is the key: the same model is applied to the same dataset's")
    log("  held-out set, with only the evaluated molecules split into 'exclusive' and")
    log("  'shared'. Similar ratios and shares mean the overlap did not produce the conclusion.")
    log(
        "  V1 separates the training set as well and gives the strongest independence, at a small n."
    )
    log("  Read V1 beside V1c: similar means V1's loss comes from the smaller training")
    log("  sample; V1 worse means something further is going on with the exclusive molecules.")
    log(
        "  Do not use the numbers on an 'underpowered' row in a conclusion - the n and the interval width are the answer."
    )
    log()
    log(f"saved: {RES/'disjoint_subset.csv'}")
    log(f"      {RES/'disjoint_subset_summary.txt'}")
    log.save(RES / "disjoint_subset_summary.txt")


if __name__ == "__main__":
    main()
