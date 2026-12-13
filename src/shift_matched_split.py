"""§13.5 - does calibration break under a non-temporal split carrying the
same amount of shift?

Why this is needed
------------------
§13.1 measured directly that the time split creates distribution shift at the
level of structure (era classifier AUC 0.6835 / 0.7917). §13.3 returned a
negative result: the size of that shift does not explain the size of the
calibration collapse. So 'then what does cause the collapse' is left open,
and that is the first place a referee will push.

This experiment fills the gap. Several splits that create shift of the same
size without using time are constructed, and the collapse is measured on the
same scale (ECE ratio against a control).

  - Similar shift and similar collapse -> the cause is the distribution shift
    itself. Time is then one axis among several that create shift, and the
    conclusion generalises beyond the time split (the paper's claim widens).
  - Similar shift but only the time split collapsing -> something is specific
    to the time axis (changing labelling practice, changing indications).
    Together with the negative result of §13.3 that strengthens the statement
    that this does not reduce to the amount of shift.

Either way there is something to report, which is why the design is fixed
before the results are seen.

The splits (every held-out set is matched to the time split's size)
-------------------------------------------------------------------
  T   time split           approval year 2010 (the reference)
  X1  high molecular weight   the n_test largest by MolWt become held out
  X2  high logP               the n_test largest by MolLogP
  X3  fingerprint cluster     whole ECFP4 k-means clusters held out, up to n_test
  R   random                  the reference with almost no shift

Shift is measured as in §13.1: the 5-fold CV AUC of predicting 'is this
molecule on the held-out side', with the same representation and the same
model. Applied to T it returns the era classifier's value.

Each split carries a random control matched to that split's own held-out
prevalence (the design of R2 in §8), so the ECE ratios can be compared across
splits without contamination by differences in prevalence.

Usage
-----
    python src/shift_matched_split.py                # 50 control repeats
    python src/shift_matched_split.py --reps 200     # the real run
    python src/shift_matched_split.py --reps 5       # a five-minute check

Output
------
    results/shift_matched_split.csv
    results/shift_matched_split_summary.txt
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared as S

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
N_FOLD = 5
log = S.Log()


def phipson_smyth(n_ge, n_valid):
    return (1.0 + n_ge) / (1.0 + n_valid)


def shift_auc(X, is_test):
    """5-fold CV AUC for predicting 'on the held-out side'. The method of §13.1."""
    lab = is_test.astype(int)
    if len(np.unique(lab)) < 2:
        return np.nan
    skf = StratifiedKFold(n_splits=N_FOLD, shuffle=True, random_state=S.SEED)
    oof = np.zeros(len(lab))
    for tr, va in skf.split(X, lab):
        m = S.make_model().fit(X[tr], lab[tr])
        oof[va] = m.predict_proba(X[va])[:, 1]
    return float(roc_auc_score(lab, oof))


def evaluate(X, y, tr, te):
    m = S.make_model().fit(X[tr], y[tr])
    p = m.predict_proba(X[te])[:, 1]
    d = S.decompose(y[te], p)
    return {
        "auroc": roc_auc_score(y[te], p),
        "ece": S.ece(y[te], p),
        "slope": S.calib_slope(y[te], p),
        "rel": d["reliability"],
        "res": d["resolution"],
    }


def cluster_holdout(X, n_test, k):
    """Hold out whole ECFP k-means clusters, filling as close to n_test as possible."""
    km = KMeans(n_clusters=k, random_state=S.SEED, n_init=10).fit(X)
    lab = km.labels_
    sizes = sorted(((int((lab == c).sum()), int(c)) for c in range(k)), reverse=True)
    chosen, tot = [], 0
    for sz, c in sizes:  # largest clusters first, without passing n_test
        if tot + sz <= n_test:
            chosen.append(c)
            tot += sz
    for sz, c in reversed(sizes):  # if still short, add the smallest ones
        # (adding the largest would overshoot n_test badly)
        if c in chosen:
            continue
        if tot >= n_test:
            break
        chosen.append(c)
        tot += sz
    te = np.isin(lab, chosen)
    return te, tot, k


def controls(X, y, n_test, rate_t, obs, reps):
    """A random control matched to that split's held-out prevalence (the R2 design of §8)."""
    E, A, REL, RES_, N = [], [], [], [], []
    for i in range(reps):
        r = np.random.default_rng(S.SEED + i)
        idx = r.permutation(len(y))
        ti, ri = idx[:n_test], idx[n_test:]
        ti = S.subsample_to_rate(y, ti, rate_t, r)
        if len(np.unique(y[ti])) < 2 or len(np.unique(y[ri])) < 2:
            continue
        if len(ti) < 30 or len(ri) < 100:
            continue
        e = evaluate(X, y, ri, ti)
        E.append(e["ece"])
        A.append(e["auroc"])
        REL.append(e["rel"])
        RES_.append(e["res"])
        N.append(len(ti))
    if not E:
        return None
    E = np.array(E)
    n_ge = int((E >= obs["ece"]).sum())
    d_rel = obs["rel"] - float(np.mean(REL))
    d_res = float(np.mean(RES_)) - obs["res"]
    share = d_rel / (d_rel + d_res) * 100 if (d_rel + d_res) != 0 else np.nan
    return {
        "ctrl_n": int(np.mean(N)),
        "ctrl_ece": float(E.mean()),
        "ctrl_ece_sd": float(E.std(ddof=1)) if len(E) > 1 else np.nan,
        "ctrl_auroc": float(np.mean(A)),
        "n_rep_valid": len(E),
        "n_ge": n_ge,
        "p_phipson_smyth": phipson_smyth(n_ge, len(E)),
        "ece_ratio": obs["ece"] / float(E.mean()),
        "share_rel": share,
    }


def run(name, fn, reps):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    tr_t, te_t = S.temporal_masks(df)
    n_test = int(te_t.sum())

    mols = [Chem.MolFromSmiles(s) for s in df["smiles"]]
    mw = np.array([Descriptors.MolWt(m) for m in mols])
    lp = np.array([Descriptors.MolLogP(m) for m in mols])

    def top_mask(v, n):
        te = np.zeros(len(v), dtype=bool)
        te[np.argsort(-v, kind="stable")[:n]] = True
        return te

    # the number of clusters for X3: chosen so the mean cluster is about n_test/5.
    k = max(5, int(round(len(y) / max(n_test / 5.0, 1.0))))
    te_cl, cl_n, k_used = cluster_holdout(X, n_test, k)

    rng = np.random.default_rng(S.SEED)
    te_rand = np.zeros(len(y), dtype=bool)
    te_rand[rng.permutation(len(y))[:n_test]] = True

    splits = [
        ("T. time split (reference)", te_t),
        ("X1. high molecular weight", top_mask(mw, n_test)),
        ("X2. high logP", top_mask(lp, n_test)),
        ("X3. fingerprint cluster hold-out", te_cl),
        ("R. random (reference)", te_rand),
    ]

    log("=" * 112)
    log(
        f"{name}   n={len(y)}  every split matched to held-out size {n_test}  "
        f"(X3: {cl_n} selected from {k_used} clusters)"
    )
    log("=" * 112)
    log(
        f"{'split':26s} {'held-out':>6s} {'train rate':>9s} {'held rate':>9s} "
        f"{'shift AUC':>8s} {'AUROC':>7s} {'ECE':>8s} {'ctrl ECE':>8s} "
        f"{'ratio':>6s} {'share':>7s} {'p':>8s}"
    )
    log("-" * 112)

    rows = []
    for tag, te in splits:
        tr = ~te
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            log(f"{tag:26s} one class only, skipped")
            continue
        rate_t = float(y[te].mean())
        rate_tr = float(y[tr].mean())
        sa = shift_auc(X, te)
        obs = evaluate(X, y, tr, te)
        c = controls(X, y, int(te.sum()), rate_t, obs, reps)
        if c is None:
            log(f"{tag:26s} no valid control repeats - skipped")
            continue
        log(
            f"{tag:26s} {int(te.sum()):6d} {rate_tr:9.4f} {rate_t:9.4f} "
            f"{sa:8.4f} {obs['auroc']:7.4f} {obs['ece']:8.4f} "
            f"{c['ctrl_ece']:8.4f} {c['ece_ratio']:6.2f} {c['share_rel']:6.1f}% "
            f"{c['p_phipson_smyth']:8.4f}"
        )
        rows.append(
            {
                "dataset": name,
                "split": tag,
                "n_test": int(te.sum()),
                "pos_rate_train": rate_tr,
                "pos_rate_test": rate_t,
                "shift_auc": sa,
                **obs,
                **c,
            }
        )
    log("")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=50)
    a = ap.parse_args()

    log(
        "Shift-matched non-temporal splits - what happens when the same shift is made without time? (§13.5)"
    )
    log(f"{a.reps} control repeats (matched to each split's held-out prevalence), seed {S.SEED}")
    log("")
    rows = []
    for name, fn in S.DATASETS:
        rows += run(name, fn, a.reps)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "shift_matched_split.csv"), index=False, encoding="utf-8")

    log("=" * 112)
    log("verdict")
    log("=" * 112)
    log(
        "[how to read] 'shift AUC' is on the same scale as the era classifier of §13.1 (0.5 = no shift)."
    )
    log("              'ratio' is the ECE against a control matched to that split's held-out")
    log("              prevalence, so it compares across splits. Read the two columns together.")
    log("")
    for d in out.dataset.unique():
        g = out[out.dataset == d]
        t = g[g.split.str.startswith("T")]
        if not len(t):
            continue
        t = t.iloc[0]
        log(
            f"  {d}  time split: shift AUC {t.shift_auc:.4f}, ratio {t.ece_ratio:.2f}, "
            f"share {t.share_rel:.1f}%"
        )
        for _, r in g[~g.split.str.startswith("T")].iterrows():
            rel = (
                "similar"
                if abs(r.ece_ratio - t.ece_ratio) < 0.15
                else ("larger" if r.ece_ratio > t.ece_ratio else "smaller")
            )
            log(
                f"      {r.split:26s} shift AUC {r.shift_auc:.4f} "
                f"(difference {r.shift_auc - t.shift_auc:+.4f}) / ratio {r.ece_ratio:.2f} "
                f"({rel}) / share {r.share_rel:.1f}%"
            )
    log("")
    log("Where a non-temporal split with a shift AUC close to the time split's also has a")
    log("similar ratio, the calibration collapse follows from the distribution shift rather")
    log("than from time. Where only the time split is large, something specific to the time")
    log(
        "axis remains (labelling practice, changing indications). Either way, §13 of the text has to match the result."
    )
    log("")
    log(f"saved: {os.path.join(RES, 'shift_matched_split.csv')}")
    log(f"      {os.path.join(RES, 'shift_matched_split_summary.txt')}")
    log.save(Path(RES) / "shift_matched_split_summary.txt")


if __name__ == "__main__":
    main()
