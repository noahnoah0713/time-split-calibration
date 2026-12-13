"""
Shared module for the supplementary analyses (added 2026-09-22).

The older scripts each carried their own copy of featurize/make_model/ece.
Every analysis added since shares this one module instead. The constants and
the implementations were moved across unchanged, because the values have to
match the existing results.
"""

import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

SEED, CUTOFF = 42, 2010
N_BINS = 10
EPS = 1e-6


# ------------------------------------------------------------ data
def load(path, label_col="y"):
    df = pd.read_csv(path)
    df = df.dropna(subset=["approval_year", label_col, "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df[label_col] = df[label_col].astype(int)
    return df.reset_index(drop=True)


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


def make_model(seed=SEED):
    return XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1,
    )


# ---------------------------------------------------- grid models (one definition)
# 2026-09-30: robustness.py and grid_calibration.py were giving the same
# model name different hyperparameters (RandomForest min_samples_leaf,
# LightGBM num_leaves against max_depth, LogisticRegression max_iter), so
# the "32 combinations" of the two sections were different grids. The
# definition lives here now and both scripts use this factory only.
#
# Determinism: LightGBM varies with the thread count, so it is given
# deterministic=True, force_row_wise=True, n_jobs=1.
# XGBoost and RandomForest reproduce regardless of n_jobs once random_state
# is fixed (src/check_determinism.py checks this bit for bit every run).


class DeterministicRF(RandomForestClassifier):
    """RandomForest with single-threaded prediction accumulation.

    In the determinism check of 2026-09-30, fitting twice on the same data
    with the same seed gave predicted probabilities that differed in the last
    bit between runs (max difference 1.1e-16 for DILIrank, 2.2e-16 for
    DICTrank). The cause is sklearn's predict_proba, which accumulates each
    tree's prediction into a shared array from joblib threads. Floating-point
    addition depends on order, and threads finish in a different order every
    time.

    Fitting is unaffected: each tree has its own seed, so it is the same at
    any thread count. The expensive fit stays parallel and only the cheap
    prediction is made single-threaded.

    1e-16 cannot reach the reported precision of four decimals, but ECE bins
    the predictions, and one value sitting exactly on a bin boundary can move
    to the next bin and amplify the difference. Defining reproducibility as
    'the bits are the same' rather than 'the digits are the same' is the safer
    ground for a paper.
    """

    def predict_proba(self, X):
        keep = self.n_jobs
        try:
            self.n_jobs = 1
            return super().predict_proba(X)
        finally:
            self.n_jobs = keep


def grid_models():
    """The four models of the model x representation grid. Name -> factory."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    m = {
        "XGBoost": lambda: make_model(),
        "RandomForest": lambda: DeterministicRF(
            n_estimators=500, min_samples_leaf=2, random_state=SEED, n_jobs=-1
        ),
        "LogisticReg": lambda: make_pipeline(
            StandardScaler(with_mean=False),
            LogisticRegression(max_iter=3000, C=1.0, random_state=SEED),
        ),
    }
    try:
        from lightgbm import LGBMClassifier
    except ImportError:
        return m
    m["LightGBM"] = lambda: LGBMClassifier(
        n_estimators=400,
        num_leaves=31,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=1,
        verbose=-1,
        deterministic=True,
        force_row_wise=True,
    )
    return m


def grid_reps():
    """The four representations of the model x representation grid. Name -> a
    function of mols.

    2026-10-01: robustness.py and grid_calibration.py each defined the same
    representation with a different dtype. robustness used float32 for both
    fingerprints and descriptors; grid_calibration used int8 fingerprints and
    float64 descriptors (float64 after the hstack). The values were the same
    and only the precision differed, so the tree models (XGBoost,
    RandomForest) agreed, but LogisticRegression, which scales and optimises,
    and LightGBM, which bins continuous variables, did not. Twelve of the 32
    cells disagreed (8 LogisticRegression, 4 LightGBM), and LightGBM only
    where a continuous descriptor entered (ECFP4+desc, RDKit desc). This was
    the second cause of the mismatch between §9.1 and §9.5; the first was the
    model hyperparameters, fixed 2026-09-30.

    The definition lives here now, with the dtypes of the main analysis's
    featurize() - int8 fingerprints, float64 descriptors - so the
    XGBoost x ECFP4+desc cell of the grid has to equal the main analysis.
    """
    from rdkit.Chem import MACCSkeys

    def _fp(m):
        return np.array(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048), dtype=np.int8)

    def _desc(m):
        return [
            Descriptors.MolWt(m),
            Descriptors.MolLogP(m),
            Descriptors.TPSA(m),
            Descriptors.NumHDonors(m),
            Descriptors.NumHAcceptors(m),
            Descriptors.NumRotatableBonds(m),
        ]

    def ecfp_desc(mols):
        return np.hstack([np.array([_fp(m) for m in mols]), np.array([_desc(m) for m in mols])])

    def ecfp(mols):
        return np.array([_fp(m) for m in mols])

    def maccs(mols):
        return np.array([np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.int8) for m in mols])

    def desc(mols):
        return np.array([_desc(m) for m in mols])

    return {"ECFP4+desc": ecfp_desc, "ECFP4": ecfp, "MACCS": maccs, "RDKit desc": desc}


# ------------------------------------------------------------ calibration
def ece(y, p, n_bins=N_BINS):
    edges = np.linspace(0, 1, n_bins + 1)
    out = 0.0
    for i in range(n_bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= 1)
        if m.sum() == 0:
            continue
        out += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
    return float(out)


def calib_slope(y, p):
    # 2026-10-20: XGBoost's predict_proba returns float32. Without a cast the
    # logit and the logistic fit after it run in single precision, so the same
    # measure carries a different precision depending on where it came from
    # (this is why the §10 Platt coefficients differed from §10.5 by 2.1e-04;
    # see step 10 of src/diff_ladder.py). Promoting to float64 unifies them.
    p = np.asarray(p, dtype=np.float64)
    lp = np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1 - EPS))
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(lp.reshape(-1, 1), y)
    return float(lr.coef_[0][0])


def bin_table(y, p, n_bins=N_BINS):
    """A list of (mean prediction, observed positive rate, n), the input to murphy_decomposition."""
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= 1)
        if m.sum() == 0:
            continue
        rows.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return rows


def murphy_decomposition(bins):
    N = sum(n for _, _, n in bins)
    obar = sum(o * n for _, o, n in bins) / N
    uncertainty = obar * (1 - obar)
    resolution = sum(n * (o - obar) ** 2 for _, o, n in bins) / N
    reliability = sum(n * (f - o) ** 2 for f, o, n in bins) / N
    return dict(
        N=N,
        obar=obar,
        uncertainty=uncertainty,
        resolution=resolution,
        reliability=reliability,
        brier_approx=uncertainty - resolution + reliability,
    )


def decompose(y, p):
    return murphy_decomposition(bin_table(y, p))


# ------------------------------------------------------------ prevalence matching
def subsample_to_rate(y, idx, target_rate, r):
    """The implementation of prevalence_control.py, kept identical so the values match."""
    pos = idx[y[idx] == 1]
    neg = idx[y[idx] == 0]
    if len(pos) == 0 or len(neg) == 0:
        return idx
    n_neg_a = int(round(len(pos) * (1 - target_rate) / max(target_rate, EPS)))
    n_pos_b = int(round(len(neg) * target_rate / max(1 - target_rate, EPS)))
    if n_neg_a <= len(neg):
        return np.concatenate([pos, r.choice(neg, n_neg_a, replace=False)])
    if n_pos_b <= len(pos):
        return np.concatenate([r.choice(pos, n_pos_b, replace=False), neg])
    return idx


def temporal_masks(df):
    tr = df["approval_year"].values < CUTOFF
    return tr, ~tr


DATASETS = [("DILIrank", "dilirank2_with_year.csv"), ("DICTrank", "dictrank_processed.csv")]


class Log:
    def __init__(self):
        self.lines = []

    def __call__(self, m=""):
        print(m, flush=True)
        self.lines.append(str(m))

    def save(self, path):
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
