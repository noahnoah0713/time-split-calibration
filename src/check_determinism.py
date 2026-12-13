"""A bit-level check that the four grid models give the same output from the same input.

Why this is needed
------------------
The 2026-09-30 audit found that the '32 combinations' of §9.1 (robustness.py)
and §9.5 (grid_calibration.py) were in fact different grids. The cause was
that the two files each defined a model of the same name with different
hyperparameters (RandomForest min_samples_leaf, LightGBM num_leaves against
max_depth, LogisticRegression max_iter); the definitions were merged into
_shared.grid_models().

The remaining risk is that one definition still gives different values from
run to run. LightGBM's result moves with the thread count, so it is given
deterministic=True, force_row_wise=True, n_jobs=1. This script tests that
assumption every time.

How it checks
-------------
It imports the loader (load) and the representation (rep_ecfp_desc) that
robustness.py actually uses, together with _shared.grid_models(), fits each
model twice on the same train/validation split and checks whether the
predicted probabilities agree bit for bit. It also checks that the same
definition is in use (that robustness.models() and grid_calibration build
the same object).

    python src/check_determinism.py

Exit code 0 = all deterministic, 1 = at least one differs from run to run.

Added 2026-10-20 - what looked only at the grid models now covers the
recalibration ladder (§10) as well. While checking §10.5 against §10, Platt's
ECE turned out to move by 3.6e-05 between runs, and this check was missing it
because it never looked at that path. Movement within the reported precision
(four decimal places) is not raised as a failure; its size is recorded in
results/determinism.csv.
"""

import os
import sys

# Pin the thread count to 1 - except when called with --unpinned, because
# [5] re-invokes this file as a child process to measure reproducibility under
# 'the condition the real analysis ran in' (no thread pinning). Measured with the
# threads pinned, the movement the analysis scripts actually meet is invisible (2026-10-20).
if "--unpinned" not in sys.argv:
    for _v in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(_v, "1")

import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared as S
import robustness as RB
import grid_calibration as GC

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

fails = []


def check_single_definition():
    """Whether the two scripts use the same definition (comparing the parameter strings)."""
    print("[1] a single model definition")
    a = RB.models()
    b = GC.models() if hasattr(GC, "models") else GC.MODELS
    if callable(b):
        b = b()
    ka, kb = sorted(a), sorted(b)
    if ka != kb:
        fails.append("the model lists differ: robustness %s against grid %s" % (ka, kb))
        print("    *** model lists disagree ***")
        return
    for k in ka:
        pa = repr(a[k]().get_params())
        pb = repr(b[k]().get_params())
        ok = pa == pb
        print("    %-14s %s" % (k, "same" if ok else "*** differs ***"))
        if not ok:
            fails.append("%s has different hyperparameters in the two scripts" % k)
    print()


def check_single_reps():
    """Whether the two scripts' representations build the same matrix (dtype included).

    2026-10-01: even after merging the model definitions, 12 of the 32 cells
    disagreed. The cause was the representation's dtype (robustness float32 /
    grid int8+float64). Equal values at a different precision still move
    LogisticRegression and LightGBM.
    """
    from rdkit import Chem

    print("[1b] a single representation definition (dtype included)")
    df = RB.load(PROC / S.DATASETS[0][1]).head(80)
    smi = list(df["smiles"])
    mols = [Chem.MolFromSmiles(x) for x in smi]
    a, b = RB.REPS, GC.REPS
    if sorted(a) != sorted(b):
        fails.append("the representation lists differ: %s against %s" % (sorted(a), sorted(b)))
        print("    *** representation lists disagree ***")
        return
    for k in sorted(a):
        Xa, Xb = a[k](mols), b[k](mols)
        ok = Xa.dtype == Xb.dtype and Xa.shape == Xb.shape and np.array_equal(Xa, Xb)
        print("    %-12s %-9s %s" % (k, str(Xa.dtype), "same" if ok else "*** differs ***"))
        if not ok:
            fails.append(
                "representation %s differs between the two scripts "
                "(dtype %s vs %s, shape %s vs %s)" % (k, Xa.dtype, Xb.dtype, Xa.shape, Xb.shape)
            )
    # And against the main analysis (featurize) - this is what supports the claim
    # that the grid's ECFP4+desc cell has to match the main analysis value.
    Xg, Xf = a["ECFP4+desc"](mols), S.featurize(smi)
    ok = Xg.dtype == Xf.dtype and np.array_equal(Xg, Xf)
    print("    %-12s %-9s %s" % ("vs main", str(Xf.dtype), "same" if ok else "*** differs ***"))
    if not ok:
        fails.append(
            "the grid's ECFP4+desc differs from the main analysis featurize() "
            "(dtype %s vs %s)" % (Xg.dtype, Xf.dtype)
        )
    print()


def check_metric_definitions():
    """Metric functions of the same name are duplicated across files. Are they all the same.

    The def block is lifted out of the file and run in a namespace holding only
    numpy, so it works without sklearn or rdkit (only calib_slope needs sklearn).
    The input mixes in values that land exactly on a bin edge - a different edge
    rule parts there.

    Extended 2026-10-21. It started with ece alone, but six kinds were in fact
    duplicated - ece in 7 places, calib_slope in 3, bin_table in 3,
    murphy_decomposition in 3, subsample_to_rate in 2 (decompose is in one place
    only). subsample_to_rate matters most, because it decides which rows are
    taken: two copies parting changes not a metric but the composition of the
    prevalence-matched control itself. So the comparison is of the chosen index
    array rather than of a value.
    """
    import glob
    import re

    import pandas as pd  # calibration.ece_mce builds a DataFrame
    from sklearn.linear_model import LogisticRegression

    print("[1c] a single metric definition (are all the duplicates the same, bit for bit)")
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.4).astype(int)
    p = rng.random(500)
    p[:20] = np.linspace(0, 1, 20)  # bin edges included
    bins_fixed = S.bin_table(y, p)
    idx_all = np.arange(500)

    def _rng():
        return np.random.default_rng(7)  # the **same** random sequence for every copy

    # (name, call, reference value, comparison) - comparison means bit-level equality.
    specs = [
        ("ece", lambda f: float(f(y, p)), float(S.ece(y, p)), lambda a, b: a == b, "%.17g"),
        (
            "calib_slope",
            lambda f: float(f(y, p)),
            float(S.calib_slope(y, p)),
            lambda a, b: a == b,
            "%.17g",
        ),
        (
            "bin_table",
            lambda f: tuple(map(tuple, f(y, p))),
            tuple(map(tuple, bins_fixed)),
            lambda a, b: a == b,
            None,
        ),
        (
            "murphy_decomposition",
            lambda f: tuple(sorted((k, float(v)) for k, v in f(bins_fixed).items())),
            tuple(sorted((k, float(v)) for k, v in S.murphy_decomposition(bins_fixed).items())),
            lambda a, b: a == b,
            None,
        ),
        # Three prevalence values are used. On this input (178 positive / 322 negative)
        # 0.37 and 0.63 pass through the n_neg_a branch and 0.17 through n_pos_b, and
        # for 0.17 and 0.63 the quotient is not an integer, so a difference in the
        # rounding also shows. With only values whose quotient comes out exact, such as
        # 0.2/0.3/0.5/0.8, swapping round for int leaves the result unchanged and is missed (2026-10-21).
        (
            "subsample_to_rate",
            lambda f: tuple(
                np.asarray(f(y, idx_all, t, _rng())).tobytes() for t in (0.17, 0.37, 0.63)
            ),
            tuple(
                np.asarray(S.subsample_to_rate(y, idx_all, t, _rng())).tobytes()
                for t in (0.17, 0.37, 0.63)
            ),
            lambda a, b: a == b,
            None,
        ),
    ]

    ns_base = {"np": np, "N_BINS": S.N_BINS, "EPS": S.EPS, "LogisticRegression": LogisticRegression}
    files = sorted(glob.glob(str(ROOT / "src" / "*.py")))
    n_defs = 0
    dup_rows = []
    for name, call, ref, same_fn, fmt in specs:
        pat = re.compile(r"\ndef %s\(.*?\n(?=\n\ndef |\n\nclass |\Z)" % name, re.S)
        found = []
        for f in files:
            src = Path(f).read_text(encoding="utf-8")
            m = pat.search(src)
            if not m:
                continue
            base = os.path.basename(f)
            g = dict(ns_base)
            try:
                exec(m.group(0), g)
                found.append((base, call(g[name])))
            except Exception as e:
                fails.append(
                    "the %s definition of %s cannot be lifted out and run: %s" % (base, name, e)
                )
        n_defs += len(found)
        n_same = sum(1 for _b, _v in found if same_fn(_v, ref))
        dup_rows.append(
            {
                "metric": name,
                "n_defs": len(found),
                "n_identical": n_same,
                "all_identical": bool(n_same == len(found)),
            }
        )
        print("    %s - %d definitions  (reference _shared.%s)" % (name, len(found), name))
        if len(found) < 2:
            print("        no duplicates - nothing to compare")
        for base, val in found:
            ok = same_fn(val, ref)
            shown = (fmt % val) if fmt else "—"
            print("        %-32s %-24s %s" % (base, shown, "same" if ok else "*** differs ***"))
            if not ok:
                fails.append("%s's %s differs bit for bit from _shared.%s" % (base, name, name))
    print("    %d duplicate definitions checked" % n_defs)

    print()
    # Copies that compute the same value under a different name. Searching by name
    # alone misses them - that is how calibration.calib_slope_intercept was left out
    # of the 10-20 precision fix (2026-10-21).
    aliases = [
        ("calibration.py", "ece_mce", lambda f: float(f(y, p)[0]), float(S.ece(y, p)), "ece"),
        (
            "calibration.py",
            "calib_slope_intercept",
            lambda f: float(f(y, p)[0]),
            float(S.calib_slope(y, p)),
            "calib_slope",
        ),
    ]
    print("    aliased duplicates (differently named but have to give the same value)")
    for base, name, call, ref, refname in aliases:
        src = (ROOT / "src" / base).read_text(encoding="utf-8")
        m = re.search(r"\ndef %s\(.*?\n(?=\n\ndef |\n\nclass |\Z)" % name, src, re.S)
        if not m:
            fails.append("the %s definition was not found in %s" % (base, name))
            continue
        g = dict(ns_base)
        g["pd"] = pd
        try:
            exec(m.group(0), g)
            val = call(g[name])
        except Exception as e:
            fails.append("%s.%s cannot be lifted out and run: %s" % (base, name, e))
            continue
        ok = val == ref
        print(
            "        %-22s %s -> %-24s %s"
            % (base + "." + name, refname, "%.17g" % val, "same" if ok else "*** differs ***")
        )
        dup_rows.append(
            {
                "metric": "%s (alias: %s)" % (name, refname),
                "n_defs": 1,
                "n_identical": int(ok),
                "all_identical": bool(ok),
            }
        )
        if not ok:
            fails.append(
                "%s.%s differs bit for bit from _shared.%s "
                "(%.17g vs %.17g)" % (base, name, refname, val, ref)
            )
    # Kept as a CSV so the report does not write these numbers into its prose by hand.
    pd.DataFrame(dup_rows, columns=["metric", "n_defs", "n_identical", "all_identical"]).to_csv(
        ROOT / "results" / "metric_duplicates.csv", index=False
    )
    print("    written: results/metric_duplicates.csv  (%d rows)" % len(dup_rows))
    print()


def check_precision():
    """Whether the logit and calibration-slope computations are float64 whatever the input dtype.

    Why this is needed - 2026-10-20. XGBoost's predict_proba returns float32.
    If the logit transform does not cast its input, the logistic fit that
    follows happens in single precision, and the same metric differs in
    precision depending on where it came from. §10's Platt coefficients were in
    fact 2.1e-04 off from §10.5 (src/diff_ladder.py step 10 found it), and two
    wrong guesses at the cause came first. The missing cast was in these seven
    places - recalibration.to_logit and calib_line,
    recalibration_sensitivity.logit, tiebreak_sensitivity.to_logit,
    _shared.calib_slope, prevalence_control.calib_slope,
    robustness.calib_slope.

    How it checks - a float32 array p and the same array widened to float64 are
    passed in and the results compared. The two inputs are the same numbers, so
    if the function widens to float64 internally the results agree bit for bit,
    and if it does not, the early part is computed in single precision and they
    differ.

    (At first a float32 array and a separate float64 random array were compared,
    but those are different numbers to begin with, so they differ even with the
    cast in place - every check came out as a failure. Fixed 2026-10-20.)
    """
    import glob
    import re

    print("[1d] precision - do a float32 input and a float64 input give the same result")
    rng = np.random.default_rng(1)
    p32 = (rng.random(300) * 0.998 + 0.001).astype(np.float32)
    p64 = p32.astype(np.float64)  # the **same numbers** widened
    y = (rng.random(300) < 0.45).astype(int)
    n_ok = 0
    for f in sorted(glob.glob(str(ROOT / "src" / "*.py"))):
        src = Path(f).read_text(encoding="utf-8")
        # calib_slope_intercept was left out on 10-20 - a different name kept it off
        # the list, and it did have no cast (2026-10-21).
        for nm in ("to_logit", "logit", "calib_slope", "calib_line", "calib_slope_intercept"):
            m = re.search(r"\ndef %s\(.*?\n(?=\n\ndef |\n\nclass |\Z)" % nm, src, re.S)
            if not m:
                continue
            g = {"np": np, "EPS": S.EPS, "N_BINS": S.N_BINS}
            g["S"] = S
            try:
                from sklearn.linear_model import LogisticRegression

                g["LogisticRegression"] = LogisticRegression
                exec(m.group(0), g)
                fn = g[nm]
                a = fn(y, p32) if nm.startswith("calib") else fn(p32)
                b = fn(y, p64) if nm.startswith("calib") else fn(p64)
            except Exception as e:
                fails.append(
                    "%s / %s cannot be lifted out and run: %s" % (os.path.basename(f), nm, e)
                )
                continue
            a = np.asarray(a, dtype=np.float64)
            b = np.asarray(b, dtype=np.float64)
            same = np.array_equal(a, b)
            mx = float(np.max(np.abs(a - b))) if a.size else 0.0
            n_ok += 1
            print(
                "    %-32s %-11s %s  max diff %.3e"
                % (os.path.basename(f), nm, "same" if same else "*** differs ***", mx)
            )
            if not same:
                fails.append(
                    "%s / %s does not widen a float32 input to float64 "
                    "internally (max diff %.3e) - add the cast" % (os.path.basename(f), nm, mx)
                )
    print("    %d functions checked" % n_ok)
    print()


def check_determinism():
    print("[2] bit-level equality of two fits")
    for ds, fn in S.DATASETS:
        df = RB.load(PROC / fn)
        from rdkit import Chem

        mols = [Chem.MolFromSmiles(s) for s in df["smiles"]]
        keep = [i for i, m in enumerate(mols) if m is not None]
        if len(keep) != len(mols):
            fails.append("%s: %d SMILES failed to parse" % (ds, len(mols) - len(keep)))
        df = df.iloc[keep].reset_index(drop=True)
        mols = [mols[i] for i in keep]
        X = RB.rep_ecfp_desc(mols)
        y = df["y"].values
        tr, te = S.temporal_masks(df)
        print("    %s  n=%d  train %d / validation %d" % (ds, len(df), tr.sum(), te.sum()))
        from sklearn.metrics import roc_auc_score

        for mname, mk in S.grid_models().items():
            p1 = mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            p2 = mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            same = np.array_equal(p1, p2)
            mx = float(np.max(np.abs(p1 - p2))) if len(p1) else 0.0
            # Also whether the values that get reported agree. A last-bit difference in the
            # predictions can be amplified at a bin edge for ECE, so that is checked separately.
            yt = y[te]
            m1 = (roc_auc_score(yt, p1), S.ece(yt, p1), S.calib_slope(yt, p1))
            m2 = (roc_auc_score(yt, p2), S.ece(yt, p2), S.calib_slope(yt, p2))
            msame = all(a == b for a, b in zip(m1, m2))
            print(
                "        %-14s prediction max diff %.3e  %s | AUROC/ECE/slope %s"
                % (
                    mname,
                    mx,
                    "same" if same else "*** differs ***",
                    "same" if msame else "*** differs ***",
                )
            )
            if not same:
                fails.append(
                    "%s / %s predictions differ from run to run (max diff %.3e)" % (ds, mname, mx)
                )
            if not msame:
                fails.append(
                    "%s / %s reported metrics differ from run to run "
                    "(AUROC %.12f/%.12f, ECE %.12f/%.12f, "
                    "slope %.12f/%.12f)" % (ds, mname, m1[0], m2[0], m1[1], m2[1], m1[2], m2[2])
                )
        print()


def check_recalibration():
    """Whether the recalibration ladder (§10) gives the same values from run to run.

    Why it is looked at separately - on 2026-10-20, checking §10.5 against §10,
    Platt's ECE alone was 3.6e-05 off while the input agreed bit for bit.
    A, E and Isotonic agreed to 1e-17. So what moves is neither the model nor
    the split but the solution `LogisticRegression(penalty=None,
    solver="lbfgs")` reaches. And this check, looking only at the grid models,
    could not catch that.

    Here §10's path (train on everything -> calibration set -> Platt, Isotonic,
    prior, Oracle) is run twice and the reported metrics compared. A disagreement
    is recorded with its size - below 1e-4 it does not affect the reported
    precision (four decimal places), so it is written to the results file rather
    than raised as a failure. Larger than that is a failure.

    What this check cannot see, written down - it runs twice inside one process,
    so the BLAS thread state is the same. Movement that only appears across runs
    (across processes) can come out as 0 here. That side is caught by
    `extra_calibrators.py` comparing against the stored
    `recalibration_results.csv` (that comparison is where the 3.6e-05 came from).
    So the results read as follows.

        0 here, 0 in extra_calibrators        deterministic either way
        0 here, 3.6e-05 in extra_calibrators  the movement is between runs only
        >0 here                               it moves within one process too
    """
    import pandas as pd
    import recalibration as RC

    print("[3] run-to-run equality of the recalibration ladder (§10)")
    rows = []
    for ds, fn in S.DATASETS:
        # Uses the same loading, sorting, splitting and featurization as recalibration.py's run().
        # That file loads inside run(), so it is transcribed here
        # (a transcription that drifts makes the ECE below differ from §10 and shows at once).
        df = pd.read_csv(PROC / fn)
        df = df.dropna(subset=["approval_year", "y", "smiles"]).copy()
        df["approval_year"] = df["approval_year"].astype(int)
        df["y"] = df["y"].astype(int)
        df = df.sort_values("approval_year").reset_index(drop=True)
        X = RC.featurize(df["smiles"].tolist())
        y = df["y"].values
        yr = df["approval_year"].values
        tr_all = yr < RC.CUTOFF
        te = ~tr_all
        tr_idx = np.where(tr_all)[0]
        n_cal = int(len(tr_idx) * RC.CALIB_FRAC)
        fit_idx, cal_idx = tr_idx[:-n_cal], tr_idx[-n_cal:]
        yte = y[te]

        def once():
            m_full = RC.make_model().fit(X[tr_all], y[tr_all])
            p_base = m_full.predict_proba(X[te])[:, 1]
            m_fit = RC.make_model().fit(X[fit_idx], y[fit_idx])
            p_cal = m_fit.predict_proba(X[cal_idx])[:, 1]
            p_te_fit = m_fit.predict_proba(X[te])[:, 1]
            return {
                "A": p_base,
                "A'": p_te_fit,
                "B": RC.platt(p_cal, y[cal_idx], p_te_fit),
                "C": RC.isotonic(p_cal, y[cal_idx], p_te_fit),
                "D": RC.prior_shift(p_base, y[tr_all].mean(), yte.mean()),
                "E": RC.platt(p_base, yte, p_base),
            }

        r1, r2 = once(), once()
        for k in ("A", "A'", "B", "C", "D", "E"):
            dp = float(np.max(np.abs(r1[k] - r2[k])))
            e1, e2 = RC.ece(yte, r1[k]), RC.ece(yte, r2[k])
            de = abs(e1 - e2)
            tag = (
                "same"
                if dp == 0.0 and de == 0.0
                else (
                    "same within the reported precision"
                    if de < 1e-4
                    else "*** the reported precision changes ***"
                )
            )
            print(
                "    %s %-3s prediction max diff %.3e  ECE %.6f/%.6f diff %.3e  %s"
                % (ds, k, dp, e1, e2, de, tag)
            )
            rows.append(
                dict(
                    dataset=ds,
                    arm=k,
                    scope="within_process",
                    max_pred_diff=dp,
                    ece_run1=e1,
                    ece_run2=e2,
                    ece_diff=de,
                    within_report_digits=de < 1e-4,
                )
            )
            if de >= 1e-4:
                fails.append(
                    "%s / %s ECE differs from run to run at the reported "
                    "precision (diff %.3e)" % (ds, k, de)
                )
        print()
    pd.DataFrame(rows).to_csv(ROOT / "results" / "determinism.csv", index=False)
    print("    written: results/determinism.csv")
    print()


def ladder_once(ds, fn):
    """Computes §10's ladder once and returns the six arms' predictions."""
    import pandas as pd
    import recalibration as RC

    df = pd.read_csv(PROC / fn)
    df = df.dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    df = df.sort_values("approval_year").reset_index(drop=True)
    X = RC.featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values
    tr_all = yr < RC.CUTOFF
    te = ~tr_all
    tr_idx = np.where(tr_all)[0]
    n_cal = int(len(tr_idx) * RC.CALIB_FRAC)
    fit_idx, cal_idx = tr_idx[:-n_cal], tr_idx[-n_cal:]
    yte = y[te]
    m_full = RC.make_model().fit(X[tr_all], y[tr_all])
    p_base = m_full.predict_proba(X[te])[:, 1]
    m_fit = RC.make_model().fit(X[fit_idx], y[fit_idx])
    p_cal = m_fit.predict_proba(X[cal_idx])[:, 1]
    p_te_fit = m_fit.predict_proba(X[te])[:, 1]
    return yte, {
        "A": p_base,
        "A'": p_te_fit,
        "B": RC.platt(p_cal, y[cal_idx], p_te_fit),
        "C": RC.isotonic(p_cal, y[cal_idx], p_te_fit),
        "D": RC.prior_shift(p_base, y[tr_all].mean(), yte.mean()),
        "E": RC.platt(p_base, yte, p_base),
    }


def check_cross_process():
    """Whether two runs in different processes agree (without thread pinning).

    Why this is needed separately - [2] and [3] run twice inside one process, and
    this file pins the threads to 1 at the top. So neither check measures
    reproducibility under the condition the analysis scripts ran in (n_jobs=-1,
    no thread pinning).

    On 2026-10-20, checking §10.5 against §10, DICTrank Platt's ECE was in fact
    3.6e-05 off. Loading, splitting, featurization and the model definitions all
    agree ([1], [1b], [1c] check that) and within one process the result is
    bit-identical ([2], [3]), so the remaining explanation is the multi-thread
    accumulation order between runs (between processes). This check measures that
    directly to see whether the explanation holds.

    Agreement -> the movement comes from somewhere else (the explanation has to
    be looked for again).
    Disagreement -> its size says whether the reported precision is affected.
    """
    import subprocess
    import tempfile
    import pandas as pd

    print("[5] twice in different processes (no thread pinning)")
    env = dict(os.environ)
    for v in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env.pop(v, None)
    rows = []
    for ds, fn in S.DATASETS:
        outs = []
        for run in (1, 2):
            tmp = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
            tmp.close()
            r = subprocess.run(
                [
                    sys.executable,
                    os.path.abspath(__file__),
                    "--unpinned",
                    "--emit-ladder",
                    tmp.name,
                    "--dataset",
                    ds,
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                fails.append("%s child process failed: %s" % (ds, r.stderr[-300:]))
                outs = []
                break
            outs.append(np.load(tmp.name, allow_pickle=False))
            os.unlink(tmp.name)
        if len(outs) != 2:
            continue
        a, b = outs
        yte = a["y"]
        for k in ("A", "A'", "B", "C", "D", "E"):
            dp = float(np.max(np.abs(a[k] - b[k])))
            e1, e2 = float(S.ece(yte, a[k])), float(S.ece(yte, b[k]))
            de = abs(e1 - e2)
            tag = (
                "same"
                if dp == 0.0 and de == 0.0
                else (
                    "same within the reported precision"
                    if de < 1e-4
                    else "*** the reported precision changes ***"
                )
            )
            print("    %s %-3s prediction max diff %.3e  ECE diff %.3e  %s" % (ds, k, dp, de, tag))
            rows.append(
                dict(
                    dataset=ds,
                    arm=k,
                    scope="cross_process",
                    max_pred_diff=dp,
                    ece_run1=e1,
                    ece_run2=e2,
                    ece_diff=de,
                    within_report_digits=de < 1e-4,
                )
            )
            if de >= 1e-4:
                fails.append(
                    "%s / %s ECE differs between processes at the reported "
                    "precision (diff %.3e)" % (ds, k, de)
                )
        print()
    if rows:
        p = ROOT / "results" / "determinism_cross_process.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        print("    written: results/determinism_cross_process.csv")
    print()


def main():
    if "--emit-ladder" in sys.argv:
        # Child-process mode - computes the ladder once and drops it to an npz.
        path = sys.argv[sys.argv.index("--emit-ladder") + 1]
        want = sys.argv[sys.argv.index("--dataset") + 1]
        for ds, fn in S.DATASETS:
            if ds == want:
                yte, d = ladder_once(ds, fn)
                np.savez(path, y=yte, **d)
                return
        raise SystemExit("dataset not found: %s" % want)
    print("determinism check for the grid models")
    print("=" * 62)
    print("python %s  numpy %s" % (sys.version.split()[0], np.__version__))
    print()
    check_single_definition()
    check_single_reps()
    check_metric_definitions()
    check_precision()
    check_determinism()
    check_recalibration()
    check_cross_process()
    print("%d failures" % len(fails))
    for f in fails:
        print("  X", f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
