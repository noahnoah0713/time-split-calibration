"""
Correcting for label censoring.

The hypothesis: much of the loss of performance under the time split is not
      chemical-space shift but a bias from the labels of newly approved
      drugs not yet being mature.

The grounds:
  - all 49 revisions from DILIrank 1.0 to 2.0 run negative/ambiguous -> positive
  - the positive rate falls monotonically with approval era (65% -> 52% -> 29% -> 14%)

The tests:
  1  exposure truncation: re-evaluate on drugs approved at least N years ago
  2  negative weighting: give short-exposure negatives a lower weight
  3  truncating both sides: apply the same rule to the training set for a fair comparison
  4  predicted-probability distributions: compare the medians for training
     positives, held-out positives and held-out negatives

  [note] The 'share of held-out positives predicted above the negatives'
  that test 4 also prints is the normalised Mann-Whitney U statistic, the
  same quantity as AUROC (it differs only in counting ties as 0 rather than
  0.5). It is not independent evidence and must not be presented as new in
  the paper. The calculation also uses every held-out negative, so calling
  it a 'PU view' or 'positives only' is wrong. The informative part is the
  three medians.

Usage:
    python src/censoring.py

Output:
    results/censoring_results.csv
    results/censoring_summary.txt
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

SEED, CUTOFF = 42, 2010
# Label observation ends at a different point for each dataset.
#   DILIrank 2.0 : released 2025
#   DICTrank     : released 2023 (Drug Discovery Today 28(11):103770)
# An earlier version used 2025 for both, which overstated DICTrank's
# observation period by two years throughout, so the truncation rules
# (>=8/10/12 years) actually acted as >=6/8/10.
REF_YEARS = {"DILIrank": 2025, "DICTrank": 2023}
N_RAND = 20
rng = np.random.default_rng(SEED)

log_lines = []


def log(m=""):
    print(m)
    log_lines.append(str(m))


def featurize(smiles):
    fps, desc = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        fps.append(np.array(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048), dtype=np.int8))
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


def weighted_auc(y, p, w):
    """Weighted AUROC (a weighted mean over positive-negative pairs)."""
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    num = den = 0.0
    for i in pos:
        gt = (p[i] > p[neg]).astype(float) + 0.5 * (p[i] == p[neg])
        ww = w[i] * w[neg]
        num += (gt * ww).sum()
        den += ww.sum()
    return num / den if den > 0 else np.nan


def random_baseline(X, y, n_test):
    """Repeated random splits of the same size -> mean AUROC."""
    vals = []
    for i in range(N_RAND):
        r = np.random.default_rng(SEED + i)
        idx = r.permutation(len(y))
        ti, ri = idx[:n_test], idx[n_test:]
        if len(np.unique(y[ti])) < 2:
            continue
        m = make_model().fit(X[ri], y[ri])
        vals.append(roc_auc_score(y[ti], m.predict_proba(X[ti])[:, 1]))
    return float(np.mean(vals)) if vals else np.nan


def run(name, path, ref_year):
    df = pd.read_csv(path)
    df = df.dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    df = df.reset_index(drop=True)
    df["exposure"] = ref_year - df["approval_year"]  # observation period in years
    n_future = int((df["exposure"] < 0).sum())
    if n_future:
        log(
            f"  [note] {n_future} compounds are recorded as approved after the label "
            f"release year ({ref_year}) - the approval year may be mismatched"
        )

    log("=" * 66)
    log(f"{name}")
    log("=" * 66)

    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    tr = df["approval_year"].values < CUTOFF
    te = ~tr

    # ---------------------------------------------- evidence of censoring
    log("\n[evidence] positive rate by exposure band")
    for lo, hi in [(0, 7), (8, 11), (12, 15), (16, 25), (26, 100)]:
        m = (df.exposure >= lo) & (df.exposure <= hi)
        if m.sum() >= 10:
            log(
                f"  {lo:2d}-{hi:3d} years (n={m.sum():3d}, "
                f"approved {ref_year-hi if hi<100 else 1939}-{ref_year-lo}): "
                f"positive {df.loc[m,'y'].mean():5.1%}"
            )

    # ---------------------------------------------- baseline
    m0 = make_model().fit(X[tr], y[tr])
    prob = m0.predict_proba(X[te])[:, 1]
    auc_base = roc_auc_score(y[te], prob)
    auc_rand = random_baseline(X, y, te.sum())
    gap_base = auc_rand - auc_base

    log(f"\n[baseline] random {auc_rand:.4f} | time split {auc_base:.4f} | " f"gap {gap_base:+.4f}")

    rows = [
        {
            "exp": "reference (all)",
            "n_test": int(te.sum()),
            "pos_rate": float(y[te].mean()),
            "auroc": auc_base,
            "auroc_random": auc_rand,
            "gap": gap_base,
        }
    ]

    te_exp = df.loc[te, "exposure"].values
    yte = y[te]

    # ---------------------------------------------- test 1: exposure truncation
    log("\n--- test 1: truncating the held-out set on exposure ---")
    log("  (re-evaluated on the drugs whose labels have matured)")
    for min_exp in [8, 10, 12, 15]:
        m = te_exp >= min_exp
        if m.sum() < 30 or len(np.unique(yte[m])) < 2:
            log(f"  >={min_exp} years: n={m.sum()} - too few")
            continue
        a = roc_auc_score(yte[m], prob[m])
        rows.append(
            {
                "exp": f"cut>={min_exp} years",
                "n_test": int(m.sum()),
                "pos_rate": float(yte[m].mean()),
                "auroc": a,
                "auroc_random": auc_rand,
                "gap": auc_rand - a,
            }
        )
        log(
            f"  >={min_exp} years (approved <={ref_year-min_exp}): n={m.sum():3d} "
            f"positive {yte[m].mean():5.1%}  AUROC {a:.4f}  "
            f"gap {auc_rand-a:+.4f}  ({a-auc_base:+.4f} against the baseline)"
        )

    # ---------------------------------------------- test 2: negative weighting
    log("\n--- test 2: weighting the negatives by exposure ---")
    log(
        "  (a negative label's reliability is proportional to its observation period; positives always weigh 1.0)"
    )
    for tau in [5, 8, 10, 15]:
        w = np.where(yte == 1, 1.0, np.clip(te_exp / tau, 0, 1))
        a = weighted_auc(yte, prob, w)
        rows.append(
            {
                "exp": f"weight tau={tau}",
                "n_test": int(te.sum()),
                "pos_rate": float(yte.mean()),
                "auroc": a,
                "auroc_random": auc_rand,
                "gap": auc_rand - a,
            }
        )
        log(
            f"  tau={tau:2d} years: weighted AUROC {a:.4f}  gap {auc_rand-a:+.4f}  "
            f"({a-auc_base:+.4f} against the baseline)"
        )

    # ---------------------------------------------- test 3: truncating the training set too
    log("\n--- test 3: truncating training and held-out together (a fair comparison) ---")
    for min_exp in [10, 15]:
        trm = tr & (df.exposure.values >= min_exp)
        tem = te & (df.exposure.values >= min_exp)
        if tem.sum() < 30 or len(np.unique(y[tem])) < 2:
            log(f"  >={min_exp} years: held-out n={tem.sum()} - too few")
            continue
        mm = make_model().fit(X[trm], y[trm])
        pp = mm.predict_proba(X[tem])[:, 1]
        a = roc_auc_score(y[tem], pp)
        ar = random_baseline(X[trm | tem], y[trm | tem], int(tem.sum()))
        rows.append(
            {
                "exp": f"two-sided cut>={min_exp} years",
                "n_test": int(tem.sum()),
                "pos_rate": float(y[tem].mean()),
                "auroc": a,
                "auroc_random": ar,
                "gap": ar - a,
            }
        )
        log(
            f"  >={min_exp} years: train n={trm.sum():3d}, held out n={tem.sum():3d}  "
            f"random {ar:.4f} | time split {a:.4f} | gap {ar-a:+.4f}"
        )

    # ---------------------------------------------- test 4: the positives' ranking
    log("\n--- test 4: distribution of the predicted probabilities ---")
    log("  (the negative labels are not trusted; the positives alone are used)")
    tr_pos_prob = m0.predict_proba(X[tr])[:, 1][y[tr] == 1]
    te_pos_prob = prob[yte == 1]
    te_neg_prob = prob[yte == 0]
    log(f"  median predicted probability, training positives: {np.median(tr_pos_prob):.3f}")
    log(
        f"  median predicted probability, held-out positives: {np.median(te_pos_prob):.3f} "
        f"(n={len(te_pos_prob)})"
    )
    log(
        f"  median predicted probability, held-out negatives: {np.median(te_neg_prob):.3f} "
        f"(n={len(te_neg_prob)})"
    )
    log(
        f"  -> share of held-out positives predicted above the negatives: "
        f"{np.mean([np.mean(p > te_neg_prob) for p in te_pos_prob]):.3f}"
    )

    out = pd.DataFrame(rows)
    out.insert(0, "dataset", name)

    # ---------------------------------------------- verdict
    log("\n[verdict]")
    best = out[out.exp.str.startswith(("cut", "weight"))]
    if len(best):
        b = best.loc[best.gap.idxmin()]
        red = gap_base - b["gap"]
        log(f"  smallest gap: {b['exp']} -> gap {b['gap']:+.4f}")
        log(
            f"  {red:+.4f} against the baseline gap of {gap_base:+.4f} "
            f"({red/gap_base*100:.0f}% smaller)"
            if gap_base != 0
            else ""
        )
        if red > 0.03:
            log("  => label censoring explains a substantial part of the loss")
        elif red > 0.01:
            log("  => label censoring contributes in part")
        else:
            log("  => not explained by label censoring")
    log()
    return out


def main():
    res = []
    for key, nm, p in [
        ("DILIrank", "DILIrank (hepatotoxicity)", PROC / "dilirank2_with_year.csv"),
        ("DICTrank", "DICTrank (cardiotoxicity)", PROC / "dictrank_processed.csv"),
    ]:
        if p.exists():
            ry = REF_YEARS[key]
            log(f"\n[label observation ends] {key}: {ry}")
            res.append(run(nm, p, ry))

    if res:
        allr = pd.concat(res, ignore_index=True)
        allr.to_csv(RES / "censoring_results.csv", index=False)
        (RES / "censoring_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
        log(f"saved: {RES/'censoring_results.csv'}")
        log(f"      {RES/'censoring_summary.txt'}")


if __name__ == "__main__":
    main()
