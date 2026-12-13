"""Bisect the ladder to find where the Platt results of §10 and §10.5 part by 3.6e-05.

How it came up
--------------
2026-10-20. §10.5 (extra_calibrators.py) gives the B (Platt) ECE of §10 as
0.167939550900045, while §10 (recalibration.py) gives 0.167903612057368. The
difference is 3.6e-05 and does not reach the four reported decimals (both are
0.1679).

The cause was guessed twice and both guesses were wrong.

  guess 1  a difference in how the logit is clipped -> the expressions were
           matched and the difference stayed.
  guess 2  non-determinism of lbfgs or of multithreading -> [2], [3] and [5]
           of check_determinism showed a difference of 0 both within one
           process and across processes without pinning threads. Refuted.

What is established: loading, sorting and splitting agree (compared as index
sets), the source of featurize is identical, the parameters of make_model are
identical, all seven ece definitions agree bit for bit (check_determinism
[1c]), and the whole ladder reproduces across processes.

So the guessing stops and the two paths are run side by side in one process
to find where they first diverge. Each step is compared bit for bit and the
run stops at the first difference, printing where it is.

Usage
-----
    python src/diff_ladder.py

Output goes to the screen and to results/diff_ladder.txt. No result CSV is
written; this is a diagnostic and the report does not read it.
"""

import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared as S
import recalibration as RC

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
CALIB_FRAC = 0.25

lines = []


def log(m=""):
    print(m, flush=True)
    lines.append(str(m))


def cmp(tag, a, b):
    """Bit-for-bit comparison. True if identical."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        log("  %-34s *** shapes differ %s vs %s ***" % (tag, a.shape, b.shape))
        return False
    if a.dtype != b.dtype:
        log("  %-34s dtypes differ %s vs %s" % (tag, a.dtype, b.dtype))
    same = np.array_equal(a, b)
    if a.dtype.kind in "fiub" and b.dtype.kind in "fiub" and a.size:
        mx = float(np.max(np.abs(a.astype(float) - b.astype(float))))
        log("  %-34s %s  max difference %.3e" % (tag, "same" if same else "*** differs ***", mx))
    else:
        log("  %-34s %s" % (tag, "same" if same else "*** differs ***"))
    return same


def path_a(fn):
    """The path taken by §10 (recalibration.py)."""
    import pandas as pd

    df = pd.read_csv(os.path.join(PROC, fn))
    df = df.dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    df = df.sort_values("approval_year").reset_index(drop=True)
    X = RC.featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values
    tr = np.where(yr < RC.CUTOFF)[0]
    te = np.where(yr >= RC.CUTOFF)[0]
    n_cal = int(len(tr) * RC.CALIB_FRAC)
    return dict(df=df, X=X, y=y, yr=yr, tr=tr, te=te, fit=tr[:-n_cal], cal=tr[-n_cal:])


def path_b(fn):
    """The path taken by §10.5 (extra_calibrators.py)."""
    df0 = S.load(os.path.join(PROC, fn))
    d = df0.sort_values("approval_year").reset_index(drop=True)
    X = S.featurize(d["smiles"].tolist())
    y = d["y"].values
    yr = d["approval_year"].values
    tr = np.where(yr < S.CUTOFF)[0]
    te = np.where(yr >= S.CUTOFF)[0]
    n_cal = int(len(tr) * CALIB_FRAC)
    return dict(df=d, X=X, y=y, yr=yr, tr=tr, te=te, fit=tr[:-n_cal], cal=tr[-n_cal:])


def logit_b(p):
    p = np.asarray(p, dtype=float)
    return np.log(np.clip(p, S.EPS, 1 - S.EPS) / np.clip(1 - p, S.EPS, 1 - S.EPS))


def run(name, fn):
    from sklearn.linear_model import LogisticRegression

    log("=" * 96)
    log("%s" % name)
    log("=" * 96)
    A, B = path_a(fn), path_b(fn)

    ok = True
    ok &= cmp(
        "1. SMILES order",
        A["df"]["smiles"].values.astype(str),
        B["df"]["smiles"].values.astype(str),
    )
    ok &= cmp("2. label y", A["y"], B["y"])
    ok &= cmp("3. approval year", A["yr"], B["yr"])
    ok &= cmp("4. feature matrix X", A["X"], B["X"])
    ok &= cmp("5. fitting-set indices", A["fit"], B["fit"])
    ok &= cmp("6. calibration-set indices", A["cal"], B["cal"])
    ok &= cmp("7. held-out indices", A["te"], B["te"])
    if not ok:
        log("  -> they already differ at the input stage. Stopping here.")
        log("")
        return

    # the same X, but each path's own model constructor
    pa = {}
    pb = {}
    ma = RC.make_model().fit(A["X"][A["fit"]], A["y"][A["fit"]])
    mb = S.make_model().fit(B["X"][B["fit"]], B["y"][B["fit"]])
    pa["cal"] = ma.predict_proba(A["X"][A["cal"]])[:, 1]
    pb["cal"] = mb.predict_proba(B["X"][B["cal"]])[:, 1]
    pa["te"] = ma.predict_proba(A["X"][A["te"]])[:, 1]
    pb["te"] = mb.predict_proba(B["X"][B["te"]])[:, 1]
    s1 = cmp("8. fitted model, calibration-set predictions", pa["cal"], pb["cal"])
    s2 = cmp("9. fitted model, held-out predictions", pa["te"], pb["te"])

    log(
        "  model parameters identical: %s"
        % (RC.make_model().get_params() == S.make_model().get_params())
    )
    if not (s1 and s2):
        log(
            "  -> **they part at the model prediction step.** With identical inputs "
            "and parameters, what is left is XGBoost's internal state."
        )
        _d = RC.make_model().get_params()
        _e = S.make_model().get_params()
        for k in sorted(set(_d) | set(_e)):
            if _d.get(k) != _e.get(k):
                log("     parameter %s differs: %r vs %r" % (k, _d.get(k), _e.get(k)))
        log("")
        return

    la = RC.to_logit(pa["cal"])
    lb = logit_b(pb["cal"])
    cmp("10. logit(calibration predictions)", la, lb)
    la2, lb2 = RC.to_logit(pa["te"]), logit_b(pb["te"])
    cmp("11. logit(held-out predictions)", la2, lb2)

    ya = A["y"][A["cal"]]
    yb = B["y"][B["cal"]]
    lra = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lra.fit(la.reshape(-1, 1), ya)
    lrb = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lrb.fit(lb.reshape(-1, 1), np.asarray(yb))
    log(
        "  12. Platt coefficients   A %.17g / %.17g   B %.17g / %.17g"
        % (lra.coef_[0][0], lra.intercept_[0], lrb.coef_[0][0], lrb.intercept_[0])
    )
    cmp(
        "13. Platt coefficients compared",
        [lra.coef_[0][0], lra.intercept_[0]],
        [lrb.coef_[0][0], lrb.intercept_[0]],
    )

    qa = lra.predict_proba(la2.reshape(-1, 1))[:, 1]
    qb = lrb.predict_proba(lb2.reshape(-1, 1))[:, 1]
    cmp("14. probabilities after Platt", qa, qb)
    yte_a, yte_b = A["y"][A["te"]], B["y"][B["te"]]
    ea, eb = RC.ece(yte_a, qa), S.ece(yte_b, qb)
    log("  15. ECE          A %.17g   B %.17g   difference %.3e" % (ea, eb, abs(ea - eb)))
    log("")
    log(
        "  [reading] 8 and 9 the same with 13 different means lbfgs. 8 or 9 "
        "different means the model. Everything the same but 15 means ece."
    )
    log("")


def main():
    log("Bisecting the Platt disagreement between §10 and §10.5, step by step")
    log("The two paths are run side by side **in one process**")
    log("")
    for name, fn in S.DATASETS:
        run(name, fn)
    import io

    io.open(os.path.join(RES, "diff_ladder.txt"), "w", encoding="utf-8").write(
        "\n".join(lines) + "\n"
    )
    log("saved: results/diff_ladder.txt")


if __name__ == "__main__":
    main()
