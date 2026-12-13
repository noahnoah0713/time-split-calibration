"""
Ruling prevalence out as the confounder behind the calibration collapse,
with confidence intervals.

The objection to answer (the one a referee will raise):
  "Does ECE worsen under the time split only because the positive rate of
   the training set differs from the held-out set's? A random split keeps
   them equal, so isn't it favoured?"

The design:
  R1. random split (standard)       - held-out rate = the overall rate
  R2. random split, rate matched    - the held-out set is resampled to the
                                      time split's rate
  R3. random split, both matched    - training and held-out rates both match
                                      the time split
  T.  time split

  If ECE stays low even under R3, the calibration collapse comes from the
  distribution shift over time rather than from the difference in rates.

Also:
  - a bootstrap 95% interval on the ECE ratio
  - where the time-split ECE sits in the distribution of random-split ECEs
    (a permutation test). The p is the Phipson-Smyth bias-corrected
    estimator (1+r)/(1+n): the plain proportion can be 0, and a permutation
    p-value cannot be.
    Phipson B, Smyth GK. Stat Appl Genet Mol Biol. 2010;9(1):Article39.

Usage:
    python src/prevalence_control.py

Output:
    results/prevalence_control.csv
    results/prevalence_control_summary.txt
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

SEED, CUTOFF = 42, 2010
N_REP = int(os.environ.get("N_REP", "200"))  # random split repeats
#   At 30 the permutation p had a floor of 1/31 = 0.0323, so all six
#   controls printed the same p. At 200 the floor drops to
#   1/201 = 0.0050, which leaves room in the FDR correction.
#   For a quick check: N_REP=30 python src/prevalence_control.py
N_BOOT = 2000  # bootstrap
N_BINS = 10
EPS = 1e-6

rng = np.random.default_rng(SEED)
log_lines = []


def log(m=""):
    print(m)
    log_lines.append(str(m))


def featurize(smiles):
    fps, desc = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        fps.append(np.array(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048), dtype=np.float32))
        desc.append(
            [
                Descriptors.MolWt(m),
                Descriptors.MolLogP(m),
                Descriptors.TPSA(m),
                Descriptors.NumHDonors(m),
                Descriptors.NumHAcceptors(m),
                Descriptors.NumRotatableBonds(m),
            ]
        )
    return np.hstack([np.array(fps), np.array(desc)])


def make_model():
    return XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
    )


def ece(y, p, n_bins=N_BINS):
    edges = np.linspace(0, 1, n_bins + 1)
    tot = 0.0
    for i in range(n_bins):
        hi = p <= 1 if i == n_bins - 1 else p < edges[i + 1]
        m = (p >= edges[i]) & hi
        if m.sum():
            tot += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
    return tot


def calib_slope(y, p):
    # 2026-10-20: XGBoost's predict_proba returns float32. Without a cast the
    # logit and the logistic fit run in single precision (see step 10 of
    # src/diff_ladder.py). Everything is promoted to float64.
    p = np.asarray(p, dtype=np.float64)
    lp = np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1 - EPS))
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(lp.reshape(-1, 1), y)
    return float(lr.coef_[0][0])


def subsample_to_rate(y, idx, target_rate, r):
    """Select from idx so the positive rate matches target_rate, keeping the set as large as possible."""
    pos = idx[y[idx] == 1]
    neg = idx[y[idx] == 0]
    if len(pos) == 0 or len(neg) == 0:
        return idx
    # negatives needed if every positive is used
    n_neg_a = int(round(len(pos) * (1 - target_rate) / max(target_rate, EPS)))
    # positives needed if every negative is used
    n_pos_b = int(round(len(neg) * target_rate / max(1 - target_rate, EPS)))
    if n_neg_a <= len(neg):
        sel = np.concatenate([pos, r.choice(neg, n_neg_a, replace=False)])
    elif n_pos_b <= len(pos):
        sel = np.concatenate([r.choice(pos, n_pos_b, replace=False), neg])
    else:
        return idx
    return sel


def boot_ci(func, *args, n=N_BOOT):
    """Bootstrap percentile confidence interval."""
    vals = []
    n_obs = len(args[0])
    for _ in range(n):
        s = rng.choice(n_obs, n_obs, replace=True)
        try:
            v = func(*[a[s] for a in args])
            if np.isfinite(v):
                vals.append(v)
        except Exception:
            continue
    if not vals:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def run(name, path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    df = df.reset_index(drop=True)

    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    tr = df["approval_year"].values < CUTOFF
    te = ~tr
    n_test = int(te.sum())
    rate_t = float(y[te].mean())
    rate_tr = float(y[tr].mean())

    log("=" * 70)
    log(f"{name}")
    log("=" * 70)
    log(f"  train    n={tr.sum()}, positive {rate_tr:.1%}")
    log(f"  held out n={n_test}, positive {rate_t:.1%}")

    # ---------------------------------------------------- T. time split
    m = make_model().fit(X[tr], y[tr])
    p_t = m.predict_proba(X[te])[:, 1]
    yte = y[te]
    e_t, a_t, s_t = ece(yte, p_t), roc_auc_score(yte, p_t), calib_slope(yte, p_t)
    lo_e, hi_e = boot_ci(ece, yte, p_t)

    log("\n[T] time split")
    log(f"    ECE {e_t:.4f} [95% CI {lo_e:.4f}-{hi_e:.4f}]")
    log(f"    AUROC {a_t:.4f} | calibration slope {s_t:.4f}")

    rows = [
        {
            "setting": "T. time split",
            "n": n_test,
            "pos_rate": rate_t,
            "ECE": e_t,
            "ECE_lo": lo_e,
            "ECE_hi": hi_e,
            "AUROC": a_t,
            "slope": s_t,
            "Brier": brier_score_loss(yte, p_t),
        }
    ]

    # ---------------------------------------------------- R1/R2/R3
    configs = [
        ("R1. random (standard)", False, False),
        ("R2. random + held-out rate matched", True, False),
        ("R3. random + train and held-out rates matched", True, True),
    ]

    for tag, match_test, match_train in configs:
        E, A, S, B, N, P = [], [], [], [], [], []
        for i in range(N_REP):
            r = np.random.default_rng(SEED + i)
            idx = r.permutation(len(y))
            ti, ri = idx[:n_test], idx[n_test:]

            if match_test:
                ti = subsample_to_rate(y, ti, rate_t, r)
            if match_train:
                ri = subsample_to_rate(y, ri, rate_tr, r)

            if len(np.unique(y[ti])) < 2 or len(np.unique(y[ri])) < 2:
                continue
            if len(ti) < 30 or len(ri) < 100:
                continue

            mm = make_model().fit(X[ri], y[ri])
            pp = mm.predict_proba(X[ti])[:, 1]
            E.append(ece(y[ti], pp))
            A.append(roc_auc_score(y[ti], pp))
            S.append(calib_slope(y[ti], pp))
            B.append(brier_score_loss(y[ti], pp))
            N.append(len(ti))
            P.append(float(y[ti].mean()))
            if (i + 1) % 5 == 0 or i + 1 == N_REP:
                print(f"\r    {tag}  {i + 1}/{N_REP}", end="", file=sys.stderr, flush=True)

        print("", file=sys.stderr)
        if not E:
            log(f"\n[{tag}] no valid repeats")
            continue

        log(f"\n[{tag}]  ({len(E)} repeats)")
        log(f"    held out n={np.mean(N):.0f}, positive {np.mean(P):.1%}")
        log(f"    ECE {np.mean(E):.4f} ± {np.std(E):.4f}  " f"(range {min(E):.4f}-{max(E):.4f})")
        log(
            f"    AUROC {np.mean(A):.4f} ± {np.std(A):.4f} | "
            f"calibration slope {np.mean(S):.4f} +- {np.std(S):.4f}"
        )
        log(f"    ECE ratio against the time split: {e_t/np.mean(E):.2f}")

        # permutation test: how extreme the time-split ECE is in the random distribution
        #
        # With a finite number of permutations the plain proportion can come out 0,
        # and a permutation p-value cannot be 0. No draw exceeding the observed value
        # means "p < 1/(n+1)", not "p = 0". The bias-corrected estimator (1+r)/(1+n)
        # of Phipson & Smyth (2010) is the value reported.
        n_ge = int((np.array(E) >= e_t).sum())
        n_rep_valid = len(E)
        p_raw = n_ge / n_rep_valid
        p_perm = (1 + n_ge) / (1 + n_rep_valid)
        log(f"    random ECE >= time-split ECE : {n_ge}/{n_rep_valid}")
        log(
            f"    p (Phipson-Smyth) = {p_perm:.4f}   (plain proportion {p_raw:.4f})"
            f"  {'*the time split is significantly worse*' if p_perm < 0.05 else ''}"
        )

        rows.append(
            {
                "setting": tag,
                "n": float(np.mean(N)),
                "pos_rate": float(np.mean(P)),
                "ECE": float(np.mean(E)),
                "ECE_sd": float(np.std(E)),
                "AUROC": float(np.mean(A)),
                "AUROC_sd": float(np.std(A)),
                "slope": float(np.mean(S)),
                "slope_sd": float(np.std(S)),
                "Brier": float(np.mean(B)),
                "Brier_sd": float(np.std(B)),
                "ece_ratio": e_t / float(np.mean(E)),
                "n_rep_valid": n_rep_valid,
                "n_ge_observed": n_ge,
                "p_raw_proportion": float(p_raw),
                "p_perm": float(p_perm),
            }
        )

    out = pd.DataFrame(rows)
    out.insert(0, "dataset", name)

    # ---------------------------------------------------- verdict
    log("\n[verdict]")
    r3 = out[out.setting.str.startswith("R3")]
    r1 = out[out.setting.str.startswith("R1")]
    if len(r3) and len(r1):
        log(
            f"  even under the fully matched random split (R3), ECE stays low at "
            f"{r3.iloc[0]['ECE']:.4f}"
        )
        log(f"  the time-split ECE of {e_t:.4f} is {r3.iloc[0]['ece_ratio']:.2f} times that")
        if r3.iloc[0]["p_perm"] < 0.05:
            log(
                "  => the calibration collapse comes from the distribution shift over time, "
                "not from the difference in prevalence"
            )
        else:
            log("  => prevalence cannot be ruled out as a confounder (needs another look)")
    log()
    return out


def main():
    res = []
    for nm, p in [
        ("DILIrank (hepatotoxicity)", PROC / "dilirank2_with_year.csv"),
        ("DICTrank (cardiotoxicity)", PROC / "dictrank_processed.csv"),
    ]:
        if p.exists():
            res.append(run(nm, p))

    if not res:
        log("data file missing")
        return

    allr = pd.concat(res, ignore_index=True)
    allr.to_csv(RES / "prevalence_control.csv", index=False)

    log("=" * 70)
    log("summary")
    log("=" * 70)
    for ds in allr["dataset"].unique():
        s = allr[allr.dataset == ds]
        t = s[s.setting.str.startswith("T")].iloc[0]
        log(f"\n{ds}   time-split ECE = {t['ECE']:.4f}")
        for _, r in s[s.setting.str.startswith("R")].iterrows():
            log(
                f"  {r['setting']:32s} ECE {r['ECE']:.4f} "
                f"(ratio {r['ece_ratio']:.2f}, p={r['p_perm']:.4f})"
            )

    (RES / "prevalence_control_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'prevalence_control.csv'}")
    log(f"      {RES/'prevalence_control_summary.txt'}")


if __name__ == "__main__":
    main()
