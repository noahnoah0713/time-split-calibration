"""A test for concept shift, plus the correlation between the two datasets' estimates.

Why this is needed (answering review points Major 1 and 2)
-----------------------------------------------------------
The paper has so far controlled two kinds of shift.
  - the label distribution P(y) : the prevalence ladder R1->R2->R3 of §16
  - the input distribution P(x) : the covariate shift quantified in §9
The third is missing - whether P(y|x) itself changed. If the
structure-toxicity relation has moved with the era (changing indications,
changing assessment criteria, changing drug modalities), the calibration
collapse is 'because the relation differs' rather than 'because the sample
is small'. That distinction raises the account from reporting a phenomenon
to stating a mechanism.

Design - the held-out set is held identical and only the training set changes
-----------------------------------------------------------------------------
All four arms use every molecule from 2010 as the held-out set (A and A2 are
out-of-fold predictions, so no molecule is predicted by a model trained on it).

  A   era matched (random 5-fold)    train: 4/5 of post-2010
  A2  era matched (scaffold 5-fold)  train: 4/5 of post-2010, scaffolds separated
  B   forward, all                   train: all of pre-2010          <- the setting of §8
  C   forward, size matched          train: as many from pre-2010 as A
  D   forward, size and prevalence matched  train: the same number and the same positive rate

How to read it
  A against D  : training size, training positive rate and held-out set all
                 match, and only the era differs. What remains is the share
                 belonging to concept shift.
  C against B  : same era, different size -> the share belonging to sample size.
  A against A2 : A's training set comes from the same sample as its held-out
                 set, so an analog series can cross folds and flatter A. A2
                 separates the scaffolds and removes that advantage. A2 still
                 calibrating better than D is not explained by analog leakage.

Limits (to be written into the text as they are)
  - the pooled predictions of A and A2 come from five different models, and
    differences in their intercepts enter the pooled calibration.
  - the training n of A and A2 varies by fold; the target n of C and D is its mean.
  - D resamples pre-2010 without replacement to match the positive rate, so
    its chemical-space representativeness is not identical to A's.

A second analysis in the same run (Major 1: the two datasets are not independent)
---------------------------------------------------------------------------------
DILIrank and DICTrank share 595 molecules by ikey14. A referee will say the
two results are therefore not an independent reproduction. §13 showed the
reproduction on the exclusive (non-shared) subsets, but never measured how
correlated the two estimates actually are on the shared part. That is
measured here.

  For the shared molecules that are post-2010 in both datasets, the
  residuals (y - p) of each dataset's forward model (arm B) are paired and
  correlated. A low correlation means the structures overlap but the errors
  do not - the two results are effectively independent information. The
  label agreement (phi) is reported alongside.

Usage
-----
    python src/concept_shift.py                # 50 control repeats
    python src/concept_shift.py --reps 10      # a quick check

Output
------
    results/concept_shift.csv
    results/concept_shift_overlap.csv
    results/concept_shift_summary.txt
"""

import argparse
import os
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit.Chem.Scaffolds import MurckoScaffold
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

N_FOLDS = 5
N_BOOT = 2000


# ----------------------------------------------------------------- shared
def phipson_smyth(r, n):
    """(1+r)/(1+n). The bias-corrected estimator for a permutation or reference-distribution p (Phipson & Smyth 2010)."""
    return (1.0 + r) / (1.0 + n)


def pct(part, total):
    """A share as a % of the total. With a total near 0 the ratio is not used."""
    if total == 0 or abs(total) < 1e-12:
        return "(total near 0 - ratio omitted)"
    return "(%+.1f%% of the total)" % (100.0 * part / total)


def metrics(y, p):
    d = S.decompose(y, p)
    return {
        "auroc": float(roc_auc_score(y, p)),
        "ece": S.ece(y, p),
        "slope": S.calib_slope(y, p),
        "rel": d["reliability"],
        "res": d["resolution"],
        "unc": d["uncertainty"],
    }


def scaffold_of(smi):
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smiles=smi, includeChirality=False)
    except Exception:
        return ""


def scaffold_folds(smiles_list, n_folds=N_FOLDS):
    """The implementation of baseline.py (the DeepChem way: largest group into the smallest fold)."""
    groups = defaultdict(list)
    for i, smi in enumerate(smiles_list):
        groups[scaffold_of(smi)].append(i)
    ordered = sorted(groups.values(), key=len, reverse=True)
    folds = [[] for _ in range(n_folds)]
    for grp in ordered:
        folds.sort(key=len)
        folds[0].extend(grp)
    return [sorted(f) for f in folds]


def oof(Xs, ys, folds):
    """Fit per fold and collect the out-of-fold predictions.

    Returns: (predictions, mean training n, mean training positive rate).
    Scaffold folds are not stratified, so the training positive rate varies
    by fold; the actual mean is recorded rather than the overall rate.
    """
    p = np.full(len(ys), np.nan)
    tr_n, tr_rate = [], []
    for te in folds:
        te = np.asarray(te, dtype=int)
        tr = np.setdiff1d(np.arange(len(ys)), te)
        if len(np.unique(ys[tr])) < 2 or len(te) == 0:
            continue
        m = S.make_model().fit(Xs[tr], ys[tr])
        p[te] = m.predict_proba(Xs[te])[:, 1]
        tr_n.append(len(tr))
        tr_rate.append(float(ys[tr].mean()))
    nan = float("nan")
    return (p, float(np.mean(tr_n)) if tr_n else nan, float(np.mean(tr_rate)) if tr_rate else nan)


def forward(X, y, tr_idx, te_idx):
    m = S.make_model().fit(X[tr_idx], y[tr_idx])
    return m.predict_proba(X[te_idx])[:, 1]


# ----------------------------------------------------------------- main
def run(name, fn, reps):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    tr_mask, te_mask = S.temporal_masks(df)  # pre-2010 / post-2010
    pre = np.where(tr_mask)[0]
    post = np.where(te_mask)[0]
    y_post = y[post]
    X_post = X[post]
    rate_post = float(y_post.mean())
    rate_pre = float(y[pre].mean())

    log("=" * 104)
    log(
        "%s   pre-2010 %d (positive rate %.4f) / post-2010 %d (positive rate %.4f)"
        % (name, len(pre), rate_pre, len(post), rate_post)
    )
    log("  All four arms use the **same** held-out set of %d post-2010 molecules." % len(post))
    log("=" * 104)

    rows = []

    # --- A, A2 : era-matched out-of-fold ----------------------------
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=S.SEED)
    rand_folds = [te.tolist() for _, te in skf.split(X_post, y_post)]
    scaf_folds = scaffold_folds(df["smiles"].values[post].tolist())

    arms = {}
    for tag, folds in (
        ("A. era-matched random 5-fold", rand_folds),
        ("A2. era-matched scaffold 5-fold", scaf_folds),
    ):
        p, mean_tr, mean_rate = oof(X_post, y_post, folds)
        if np.isnan(p).any():
            # The fold split landed one-sided and the training set held a single label.
            # The held-out set would no longer be identical across the four arms, so only this arm is dropped.
            log(
                "  [warning] %s: %d out-of-fold predictions missing - this arm is skipped."
                % (tag, int(np.isnan(p).sum()))
            )
            if tag.startswith("A."):
                raise RuntimeError("the reference arm A failed - stopping.")
            continue
        mm = metrics(y_post, p)
        arms[tag] = dict(mm, pred=p, train_n=mean_tr)
        rows.append(
            {
                "dataset": name,
                "arm": tag,
                "train_era": "post-2010",
                "train_n": mean_tr,
                "train_rate": mean_rate,
                "n_test": len(post),
                "test_rate": rate_post,
                "n_rep_valid": N_FOLDS,
                "n_better": np.nan,
                "p_phipson_smyth": np.nan,
                "ece_ratio": np.nan,
                **{k: v for k, v in mm.items()},
            }
        )

    # --- B : forward, all (the setting of §8) -----------------------
    p_b = forward(X, y, pre, post)
    mb = metrics(y_post, p_b)
    rows.append(
        {
            "dataset": name,
            "arm": "B. forward all",
            "train_era": "pre-2010",
            "train_n": float(len(pre)),
            "train_rate": rate_pre,
            "n_test": len(post),
            "test_rate": rate_post,
            "n_rep_valid": 1,
            "n_better": np.nan,
            "p_phipson_smyth": np.nan,
            "ece_ratio": np.nan,
            **mb,
        }
    )

    # --- C, D : the matched forward controls ------------------------
    n_target = int(round(arms["A. era-matched random 5-fold"]["train_n"]))
    pre_pos = pre[y[pre] == 1]
    pre_neg = pre[y[pre] == 0]
    n_pos_t = int(round(n_target * rate_post))
    n_neg_t = n_target - n_pos_t
    log(
        "  control target training n = %d (the fold mean of arm A). "
        "With prevalence matched, %d positive / %d negative" % (n_target, n_pos_t, n_neg_t)
    )
    if n_pos_t > len(pre_pos) or n_neg_t > len(pre_neg):
        log(
            "  [warning] pre-2010 does not hold the positives/negatives needed "
            "(it has %d positive / %d negative) - arm D is skipped." % (len(pre_pos), len(pre_neg))
        )
    log("")

    ece_ref = arms["A. era-matched random 5-fold"]["ece"]
    for tag, match_rate in (
        ("C. forward size matched", False),
        ("D. forward size and prevalence matched", True),
    ):
        if match_rate and (n_pos_t > len(pre_pos) or n_neg_t > len(pre_neg)):
            continue
        acc = defaultdict(list)
        for i in range(reps):
            r = np.random.default_rng(S.SEED + 10000 + i)
            if match_rate:
                tr = np.concatenate(
                    [
                        r.choice(pre_pos, n_pos_t, replace=False),
                        r.choice(pre_neg, n_neg_t, replace=False),
                    ]
                )
            else:
                tr = r.choice(pre, n_target, replace=False)
            if len(np.unique(y[tr])) < 2:
                continue
            p = forward(X, y, tr, post)
            m = metrics(y_post, p)
            for k, v in m.items():
                acc[k].append(v)
            acc["train_rate"].append(float(y[tr].mean()))
        if not acc["ece"]:
            log("  %s no valid repeats - skipped" % tag)
            continue
        E = np.array(acc["ece"])
        n_better = int((E <= ece_ref).sum())  # how often the control calibrated as well as A
        rows.append(
            {
                "dataset": name,
                "arm": tag,
                "train_era": "pre-2010",
                "train_n": float(n_target),
                "train_rate": float(np.mean(acc["train_rate"])),
                "n_test": len(post),
                "test_rate": rate_post,
                "auroc": float(np.mean(acc["auroc"])),
                "ece": float(E.mean()),
                "slope": float(np.mean(acc["slope"])),
                "rel": float(np.mean(acc["rel"])),
                "res": float(np.mean(acc["res"])),
                "unc": float(np.mean(acc["unc"])),
                "n_rep_valid": int(len(E)),
                "n_better": n_better,
                "p_phipson_smyth": phipson_smyth(n_better, len(E)),
                "ece_ratio": float(E.mean()) / ece_ref,
            }
        )

    # --- the table ---------------------------------------------------
    log(
        "%-28s %7s %7s %7s %8s %8s %8s %8s %8s"
        % ("arm", "train n", "train rate", "AUROC", "ECE", "slope", "reliability", "against A", "p")
    )
    log("-" * 104)
    for r_ in rows:
        if r_["dataset"] != name:
            continue
        rat = ("%8.2f" % r_["ece_ratio"]) if r_["ece_ratio"] == r_["ece_ratio"] else "%8s" % "—"
        pv = (
            ("%8.4f" % r_["p_phipson_smyth"])
            if r_["p_phipson_smyth"] == r_["p_phipson_smyth"]
            else "%8s" % "—"
        )
        log(
            "%-28s %7.0f %7.4f %7.4f %8.4f %8.4f %8.4f %s %s"
            % (
                r_["arm"],
                r_["train_n"],
                r_["train_rate"],
                r_["auroc"],
                r_["ece"],
                r_["slope"],
                r_["rel"],
                rat,
                pv,
            )
        )
    log("")
    return rows, {
        # for the held-out set (post-2010) - used for the residual correlation
        "ikey": df["ikey14"].values[post],
        "y": y_post,
        "p": p_b,
        "year": df["approval_year"].values[post],
        # for the whole analysis set - used for the shared counts and the approval-year check
        "all": pd.DataFrame(
            {"ikey": df["ikey14"].values, "y": y, "year": df["approval_year"].values}
        ),
    }


# ------------------------------------------------- correlation between the datasets
def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    ra = pd.Series(a).rank().values
    rb = pd.Series(b).rank().values
    return pearson(ra, rb)


def boot_ci(a, b, n_boot=N_BOOT, seed=S.SEED):
    r = np.random.default_rng(seed)
    n = len(a)
    vals = []
    for _ in range(n_boot):
        i = r.integers(0, n, n)
        if np.std(a[i]) == 0 or np.std(b[i]) == 0:
            continue
        vals.append(pearson(a[i], b[i]))
    if not vals:
        return float("nan"), float("nan"), 0
    v = np.sort(np.array(vals))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), len(v)


def overlap_analysis(store):
    names = list(store.keys())
    if len(names) < 2:
        log("there are not two datasets, so the correlation analysis is skipped.")
        return pd.DataFrame()
    a_name, b_name = names[0], names[1]
    key = ["ikey", "y", "p", "year"]
    A = pd.DataFrame({k: store[a_name][k] for k in key}).dropna(subset=["ikey"])
    B = pd.DataFrame({k: store[b_name][k] for k in key}).dropna(subset=["ikey"])
    j = A.merge(B, on="ikey", suffixes=("_a", "_b"))

    log("=" * 104)
    log("Correlation between the two datasets' estimates - the shared molecules (Major 1)")
    log("=" * 104)
    # the shared part over the whole analysis sets - has to match the 595 of §13
    fa = store[a_name]["all"].dropna(subset=["ikey"])
    fb = store[b_name]["all"].dropna(subset=["ikey"])
    fj = fa.merge(fb, on="ikey", suffixes=("_a", "_b"))
    log(
        "  whole analysis sets: %s %d / %s %d / shared %d"
        % (a_name, len(fa), b_name, len(fb), len(fj))
    )
    if len(fj):
        log(
            "    labels agree %.1f%%   phi = %+.4f   (%s positive rate %.4f / %s %.4f)"
            % (
                100.0 * float((fj.y_a == fj.y_b).mean()),
                pearson(fj.y_a.values.astype(float), fj.y_b.values.astype(float)),
                a_name,
                float(fj.y_a.mean()),
                b_name,
                float(fj.y_b.mean()),
            )
        )
        log(
            "    approval years disagree on %d (of %d shared molecules) - a data-cleaning item"
            % (int((fj.year_a != fj.year_b).sum()), len(fj))
        )
    log("")
    log("  %s held out %d / %s held out %d" % (a_name, len(A), b_name, len(B)))
    log("  molecules in both held-out sets (post-2010 in both) %d" % len(j))
    log(
        "    = %.1f%% of the %s held-out set / %.1f%% of the %s"
        % (100.0 * len(j) / len(A), a_name, 100.0 * len(j) / len(B), b_name)
    )
    if len(j) < 20:
        log("  fewer than 20 molecules overlap, so no correlation is reported.")
        return pd.DataFrame()

    log(
        "  approval years disagree on %d (among the molecules post-2010 in both)"
        % int((j.year_a != j.year_b).sum())
    )
    log("")

    res_a = (j.y_a - j.p_a).values
    res_b = (j.y_b - j.p_b).values
    out = []
    for tag, va, vb in (
        ("residual y-p (signed)", res_a, res_b),
        ("absolute residual |y-p|", np.abs(res_a), np.abs(res_b)),
        ("label y (phi)", j.y_a.values.astype(float), j.y_b.values.astype(float)),
        ("prediction p", j.p_a.values, j.p_b.values),
    ):
        rp = pearson(va, vb)
        rs = spearman(va, vb)
        lo, hi, nb = boot_ci(va, vb)
        log("  %-22s  r = %+.4f  [%+.4f, %+.4f]   Spearman %+.4f" % (tag, rp, lo, hi, rs))
        out.append(
            {
                "pair": "%s×%s" % (a_name, b_name),
                "quantity": tag,
                "n": len(j),
                "pearson": rp,
                "ci_lo": lo,
                "ci_hi": hi,
                "spearman": rs,
                "n_boot_valid": nb,
            }
        )
    log("")
    # ECE is built from the signed mean residual per bin. So the right quantity
    # for the dependence between two ECE estimates is the signed residual correlation.
    # (A correlation of absolute residuals measures only how error *size* moves together and understates the dependence.)
    r_sgn, lo_s, hi_s = out[0]["pearson"], out[0]["ci_lo"], out[0]["ci_hi"]
    r_abs = out[1]["pearson"]

    def neff(r):
        return 2.0 / (1.0 + r) if (1.0 + r) != 0 else float("nan")

    log("  [how to read] Whether the two results are an 'independent reproduction' is")
    log("            judged on the **signed residual** correlation, because ECE is")
    log("            built from signed mean residuals per bin.")
    log("              signed residual r = %+.4f [%+.4f, %+.4f]" % (r_sgn, lo_s, hi_s))
    sig = (
        "the interval excludes 0 - there is a correlation"
        if (lo_s > 0 or hi_s < 0)
        else "the interval includes 0 - a correlation cannot be asserted"
    )
    log("              → %s." % sig)
    log(
        "            Averaging the two estimates gives (1+r)/2 = %.3f times the variance of one,"
        % ((1 + r_sgn) / 2)
    )
    log("            an effective sample of 2/(1+r) = %.2f datasets." % neff(r_sgn))
    log(
        "            Using the upper bound r=%+.4f gives %.2f (a conservative lower bound)."
        % (hi_s, neff(hi_s))
    )
    log(
        "            For reference - the absolute-residual (error size) correlation r = %+.4f -> %.2f."
        % (r_abs, neff(r_abs))
    )
    log("            This approximation assumes the two estimates have equal variance.")
    log("")
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--reps", type=int, default=50, help="repeats for the C and D controls (default 50)"
    )
    a = ap.parse_args()

    log("Concept shift - has P(y|x) changed with the era?")
    log(
        "%d control repeats, %d folds, seed %d, %d bootstrap draws"
        % (a.reps, N_FOLDS, S.SEED, N_BOOT)
    )
    log("")

    rows, store = [], {}
    for name, fn in S.DATASETS:
        rr, st = run(name, fn, a.reps)
        rows += rr
        store[name] = st

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "concept_shift.csv"), index=False, encoding="utf-8")

    ov = overlap_analysis(store)
    if len(ov):
        ov.to_csv(os.path.join(RES, "concept_shift_overlap.csv"), index=False, encoding="utf-8")

    log("=" * 104)
    log("verdict")
    log("=" * 104)
    log("[how to read] Arms A and D share training size, training positive rate and")
    log("          held-out set, and differ only in the **era** of the training")
    log("          molecules. A larger ECE for D with a small p means P(y|x) changed -")
    log("          the calibration collapse is not explained by sample size or")
    log("          prevalence alone. A and D close together leaves size and prevalence")
    log("          as the causes and the mechanism claim has to come out of the text.")
    log("          Arm A2 (scaffolds separated) close to A is what rules out analog leakage.")
    log(
        "          The p is not a permutation test assuming exchangeability but a **reference-distribution"
    )
    log(
        "          comparison**: the Phipson-Smyth estimator of the share of resampled controls that calibrate as well as arm A. Read the effect size (the ECE difference) first."
    )
    log("")
    for d in out.dataset.unique():
        g = out[out.dataset == d].set_index("arm")
        a1 = g.loc["A. era-matched random 5-fold"]
        log("  %s" % d)
        log(
            "    A  era matched      ECE %.4f  AUROC %.4f  slope %.4f"
            % (a1.ece, a1.auroc, a1.slope)
        )
        if "A2. era-matched scaffold 5-fold" in g.index:
            a2 = g.loc["A2. era-matched scaffold 5-fold"]
            log("    A2 scaffolds split  ECE %.4f  (%+.4f against A)" % (a2.ece, a2.ece - a1.ece))
        for k in ("C. forward size matched", "D. forward size and prevalence matched"):
            if k not in g.index:
                continue
            rr = g.loc[k]
            log(
                "    %-16s ECE %.4f  ratio against A %.2f  p %.4f  "
                "(%d/%d controls calibrated at least as well as A)"
                % (
                    k.split(". ")[1],
                    rr.ece,
                    rr.ece_ratio,
                    rr.p_phipson_smyth,
                    int(rr.n_better),
                    int(rr.n_rep_valid),
                )
            )
        b = g.loc["B. forward all"]
        log(
            "    B  forward, all     ECE %.4f  (the §8 setting, training n %d)"
            % (b.ece, int(b.train_n))
        )
        have_cd = (
            "C. forward size matched" in g.index
            and "D. forward size and prevalence matched" in g.index
        )
        if have_cd:
            c = g.loc["C. forward size matched"]
            d_ = g.loc["D. forward size and prevalence matched"]
            d_era = d_.ece - a1.ece  # A -> D : only the era changes
            d_rate = c.ece - d_.ece  # D -> C : only the training positive rate changes
            d_size = b.ece - c.ece  # C -> B : only the training size changes
            tot = b.ece - a1.ece  # the three sum exactly to B - A
            log("    the A->D->C->B decomposition (sum = B-A = %+.4f)" % tot)
            log("      era (concept) A->D    %+.4f   %s" % (d_era, pct(d_era, tot)))
            log("      training prevalence D->C  %+.4f   %s" % (d_rate, pct(d_rate, tot)))
            log("      training size C->B    %+.4f   %s" % (d_size, pct(d_size, tot)))
            log("      [note] the three shares belong to this path order. A different order")
            log("             distributes the interactions differently (the sum is always B-A).")
        log("")

    log("saved: %s" % os.path.join(RES, "concept_shift.csv"))
    if len(ov):
        log("      %s" % os.path.join(RES, "concept_shift_overlap.csv"))
    log("      %s" % os.path.join(RES, "concept_shift_summary.txt"))
    log.save(Path(RES) / "concept_shift_summary.txt")


if __name__ == "__main__":
    main()
