"""Label-conditional (Mondrian) conformal prediction - limitation 5.

Why this is needed
------------------
Limitation 5 reads:

    "Split conformal guarantees marginal coverage only. The per-class
     coverage of §11 is descriptive."

§11 put per-class coverage in a table, but those numbers carry no guarantee.
Measuring them again with a procedure that does carry one is what allows
'it broke per class as well' to be claimed. That procedure is
label-conditional conformal prediction (Mondrian conformal, Vovk 2012): the
calibration set is split by true label and a quantile is taken per class.
The true label need not be known at prediction time - each candidate label y
is compared with the quantile of that y.

    marginal  y in C(x)  <=>  1 - p(y|x) <= q      (q over the whole calibration set)
    Mondrian  y in C(x)  <=>  1 - p(y|x) <= q_y    (q_y over the label-y calibration set)

Why this is more than a supplement
----------------------------------
Label-conditional conformal prediction remains valid under pure label shift:
it uses exchangeability within a class only, so the per-class coverage
guarantee survives a change in P(y) (Podkopaev & Ramdas 2021). In this data
the positive rate falls from 0.65/0.77 in training to 0.31/0.61 held out. So

    Mondrian recovers nominal coverage -> the collapse of §11 is explained by label shift
    Mondrian also falls short          -> there is a component that does not reduce to label shift

Which of the two holds bears directly on the conclusions of §8 (prevalence
control) and §33 (shift matching). So this script closes limitation 5 and
asks one more question at the same time.

Three splits
------------
    A. time split                       (the split of §11, once)
    B. random split                     (size matched, %d repeats - the baseline where exchangeability holds)
    C. random split, positive rate matched (pure label shift, %d repeats)

C subsamples B's test set to the positive rate of the time split's held-out
set. There is no covariate shift and only P(y) changes, so in theory the
marginal procedure breaks and Mondrian holds. C is both a check that the
implementation is right and the reference for reading A.

Standard errors decide the verdict
----------------------------------
The time split happens once, so a one-sided z is formed from the binomial
standard error of the coverage, sqrt(target(1-target)/n_y). The controls
also report the standard deviation across repeats. The verdict never rests
on point estimates alone.

Usage
-----
    python src/mondrian_conformal.py
    python src/mondrian_conformal.py --reps 20
    python src/mondrian_conformal.py --fresh
    python src/mondrian_conformal.py --judge-only

Output
------
    results/mondrian_conformal.csv
    results/mondrian_conformal_summary.txt
    results/mondrian_conformal_progress.txt
"""

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared as S

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
log = S.Log()

OUT = os.path.join(RES, "mondrian_conformal.csv")
PROG = os.path.join(RES, "mondrian_conformal_progress.txt")
CALIB_FRAC = 0.25
ALPHAS = (0.10, 0.20)
ARMS = ("A. time split", "B. random", "C. random + positive rate matched")


def progress(m):
    with open(PROG, "a", encoding="utf-8") as f:
        f.write("%s  %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), m))


def qhat_of(scores, alpha):
    """The split conformal quantile. With a small n it can exceed 1 and is clipped to the maximum."""
    n = len(scores)
    if n == 0:
        return float("nan"), True
    lv = np.ceil((n + 1) * (1 - alpha)) / n
    capped = lv > 1.0
    lv = min(lv, 1.0)
    return float(np.quantile(scores, lv, method="higher")), bool(capped)


def scores_true(p1, y):
    """Nonconformity against the true label, 1 - p(true label)."""
    return 1.0 - np.where(y == 1, p1, 1.0 - p1)


def eval_sets(in0, in1, y):
    size = in0.astype(int) + in1.astype(int)
    cov = np.where(y == 1, in1, in0)
    pm, nm = (y == 1), (y == 0)
    # Naming columns cov / size / empty collides with methods and attributes of a
    # pandas Series (r.cov becomes the covariance method and silently returns the wrong thing).
    return dict(
        cov_all=float(cov.mean()),
        cov_pos=float(cov[pm].mean()) if pm.sum() else float("nan"),
        cov_neg=float(cov[nm].mean()) if nm.sum() else float("nan"),
        n_pos=int(pm.sum()),
        n_neg=int(nm.sum()),
        set_size=float(size.mean()),
        empty_rate=float((size == 0).mean()),
    )


def marginal_arm(p_cal, y_cal, p_te, y_te, alpha):
    q, capped = qhat_of(scores_true(p_cal, y_cal), alpha)
    r = eval_sets((1.0 - (1.0 - p_te)) <= q, (1.0 - p_te) <= q, y_te)
    r.update(q_neg=q, q_pos=q, capped_neg=capped, capped_pos=capped)
    return r


def mondrian_arm(p_cal, y_cal, p_te, y_te, alpha):
    """A separate quantile per label - the test labels are not used."""
    s = scores_true(p_cal, y_cal)
    q1, c1 = qhat_of(s[y_cal == 1], alpha)
    q0, c0 = qhat_of(s[y_cal == 0], alpha)
    r = eval_sets(p_te <= q0, (1.0 - p_te) <= q1, y_te)
    r.update(q_neg=q0, q_pos=q1, capped_neg=c0, capped_pos=c1)
    return r


METHODS = (("marginal", marginal_arm), ("Mondrian", mondrian_arm))


def temporal_split(df):
    """Split as in §11, so the values can be checked to reproduce."""
    yr = df["approval_year"].values
    tr_m, te_m = S.temporal_masks(df)
    tr_idx = np.where(tr_m)[0]
    srt = tr_idx[np.argsort(yr[tr_idx])]
    n_cal = int(len(srt) * CALIB_FRAC)
    return srt[:-n_cal], srt[-n_cal:], np.where(te_m)[0]


# The column set is fixed. The A row (one repeat) has no repeat standard
# deviation, and in append mode differing columns per row break the CSV (as happened in a dry run).
COLS = [
    "dataset",
    "arm",
    "method",
    "alpha",
    "reps",
    "cov_all",
    "cov_all_sd",
    "cov_pos",
    "cov_pos_sd",
    "cov_neg",
    "cov_neg_sd",
    "n_pos",
    "n_neg",
    "set_size",
    "set_size_sd",
    "empty_rate",
    "empty_rate_sd",
    "q_neg",
    "q_pos",
    "capped_neg",
    "capped_pos",
]


def append_row(row):
    unknown = [k for k in row if k not in COLS]
    if unknown:
        raise SystemExit("columns not in COLS: %s" % unknown)
    d = pd.DataFrame([{c: row.get(c, float("nan")) for c in COLS}], columns=COLS)
    d.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)


def done_set():
    if not os.path.exists(OUT):
        return set()
    d = pd.read_csv(OUT)
    return set(zip(d.dataset, d.arm, d.method, d.alpha.round(3).astype(str)))


def run(name, fn, reps, done):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    fit_i, cal_i, te_i = temporal_split(df)
    rate_te = float(y[te_i].mean())

    log("=" * 118)
    log(
        "%s   fit %d / calibrate %d / held out %d   calibration set %d positive, %d negative   held-out positive rate %.4f"
        % (
            name,
            len(fit_i),
            len(cal_i),
            len(te_i),
            int(y[cal_i].sum()),
            int((y[cal_i] == 0).sum()),
            rate_te,
        )
    )
    log("=" * 118)

    # ---- A. the time split (once)
    m = S.make_model().fit(X[fit_i], y[fit_i])
    p_cal = m.predict_proba(X[cal_i])[:, 1]
    p_te = m.predict_proba(X[te_i])[:, 1]
    for mname, f in METHODS:
        for al in ALPHAS:
            k = (name, ARMS[0], mname, "%.3f" % al)
            if k in done:
                continue
            r = f(p_cal, y[cal_i], p_te, y[te_i], al)
            append_row(
                dict(
                    dataset=name,
                    arm=ARMS[0],
                    method=mname,
                    alpha=al,
                    reps=1,
                    **{kk: vv for kk, vv in r.items()}
                )
            )
    progress("%s A done" % name)

    # ---- B and C. random splits (the fit and calibration sizes matched)
    n_fit, n_cal, n_te = len(fit_i), len(cal_i), len(te_i)
    need = {}
    for mname, _f in METHODS:
        for al in ALPHAS:
            for arm in ARMS[1:]:
                if (name, arm, mname, "%.3f" % al) not in done:
                    need[(arm, mname, al)] = []
    if not need:
        log("  the controls are already computed - skipped.")
        log("")
        return
    for i in range(reps):
        rng = np.random.default_rng(S.SEED + 9100 + i)
        idx = rng.permutation(len(y))
        f_i, c_i = idx[:n_fit], idx[n_fit : n_fit + n_cal]
        t_i = idx[n_fit + n_cal : n_fit + n_cal + n_te]
        mm = S.make_model().fit(X[f_i], y[f_i])
        pc = mm.predict_proba(X[c_i])[:, 1]
        pt = mm.predict_proba(X[t_i])[:, 1]
        # C - only the test set is subsampled to the time split's positive rate (no covariate shift)
        t_c = S.subsample_to_rate(y, t_i, rate_te, rng)
        pt_c = mm.predict_proba(X[t_c])[:, 1]
        for (arm, mname, al), acc in need.items():
            f = dict(METHODS)[mname]
            if arm == ARMS[1]:
                acc.append(f(pc, y[c_i], pt, y[t_i], al))
            else:
                acc.append(f(pc, y[c_i], pt_c, y[t_c], al))
        if (i + 1) % 5 == 0 or i == 0:
            progress("%s control %d/%d" % (name, i + 1, reps))
    for (arm, mname, al), acc in need.items():
        row = dict(dataset=name, arm=arm, method=mname, alpha=al, reps=len(acc))
        for kk in acc[0]:
            vals = np.array([a[kk] for a in acc], dtype=float)
            row[kk] = float(np.nanmean(vals))
            if kk in ("cov_all", "cov_pos", "cov_neg", "set_size", "empty_rate"):
                row[kk + "_sd"] = float(np.nanstd(vals, ddof=1))
        append_row(row)
    log("  %d control repeats done" % reps)
    log("")


def z_below(cov, n, target):
    """Is the coverage below nominal - a one-sided z against the binomial standard error."""
    if n <= 0 or cov != cov:
        return float("nan")
    se = (target * (1 - target) / n) ** 0.5
    return (cov - target) / se if se > 0 else float("nan")


def judge():
    if not os.path.exists(OUT):
        log("nothing was computed - stopping.")
        return
    d = pd.read_csv(OUT)
    ref = os.path.join(RES, "conformal_prediction.csv")
    cp = pd.read_csv(ref) if os.path.exists(ref) else None

    for ds in d.dataset.unique():
        for al in sorted(d[d.dataset == ds].alpha.unique()):
            tgt = 1 - al
            log("=" * 118)
            log("%s   target coverage %.0f%%" % (ds, tgt * 100))
            log("=" * 118)
            log(
                "%-22s %-9s %15s %9s %9s %8s %8s %8s %8s"
                % (
                    "split",
                    "method",
                    "overall",
                    "positive",
                    "negative",
                    "set size",
                    "empty rate",
                    "positive z",
                    "negative z",
                )
            )
            log("-" * 118)
            for arm in ARMS:
                for mname, _f in METHODS:
                    g = d[
                        (d.dataset == ds) & (d.alpha == al) & (d.arm == arm) & (d.method == mname)
                    ]
                    if not len(g):
                        continue
                    r = g.iloc[0]
                    zp = z_below(r["cov_pos"], r["n_pos"], tgt)
                    zn = z_below(r["cov_neg"], r["n_neg"], tgt)
                    _s = r.get("cov_all_sd")
                    _c = ("%.4f±%.3f" % (r["cov_all"], _s)) if _s == _s else "%.4f" % r["cov_all"]
                    log(
                        "%-22s %-9s %15s %9.4f %9.4f %8.3f %8.4f %8.1f %8.1f"
                        % (
                            arm,
                            mname,
                            _c,
                            r["cov_pos"],
                            r["cov_neg"],
                            r["set_size"],
                            r["empty_rate"],
                            zp,
                            zn,
                        )
                    )
            log("")

    # ---- reproducing §11
    if cp is not None:
        log("reproducing §11 (does marginal on the time split match conformal_prediction.csv?)")
        worst = 0.0
        for ds in d.dataset.unique():
            for al in sorted(d[d.dataset == ds].alpha.unique()):
                q = cp[(cp.dataset == ds) & ((cp.alpha - al).abs() < 1e-9)]
                g = d[
                    (d.dataset == ds)
                    & (d.alpha == al)
                    & (d.arm == ARMS[0])
                    & (d.method == "marginal")
                ]
                if not (len(q) and len(g)):
                    continue
                dif = abs(float(q.marginal_coverage_temporal.iloc[0]) - float(g["cov_all"].iloc[0]))
                worst = max(worst, dif)
                log(
                    "  %s alpha=%.2f  §11 %.6f  here %.6f  difference %.2e"
                    % (
                        ds,
                        al,
                        float(q.marginal_coverage_temporal.iloc[0]),
                        float(g["cov_all"].iloc[0]),
                        dif,
                    )
                )
        log(
            "  largest difference %.2e - %s"
            % (worst, "same" if worst < 1e-9 else "**differs. The split has drifted**")
        )
        log("")

    # ---- verdict
    log("=" * 118)
    log("verdict")
    log("=" * 118)
    log("[how to read] **Per-class coverage is unaffected by label shift** - subsampling")
    log("          does not change the distribution within a class. What label shift")
    log("          changes is the **mixing ratio** of the two class coverages, that is")
    log("          the overall coverage. The marginal procedure has lopsided per-class")
    log("          coverage (1.0 positive, low negative), so a change in the mixing")
    log("          ratio breaks its overall coverage. Mondrian guarantees nominal")
    log("          coverage per class, so its overall coverage is at or above nominal")
    log("          **under any mixing ratio** - valid under arbitrary label shift")
    log(
        "          (Vovk 2012; Podkopaev & Ramdas 2021). So a shortfall for Mondrian in A does not reduce to label shift."
    )
    log("")

    def get(ds, al, arm, mname):
        g = d[(d.dataset == ds) & (d.alpha == al) & (d.arm == arm) & (d.method == mname)]
        return g.iloc[0] if len(g) else None

    for ds in d.dataset.unique():
        for al in sorted(d[d.dataset == ds].alpha.unique()):
            tgt = 1 - al
            b_m, b_d = get(ds, al, ARMS[1], "marginal"), get(ds, al, ARMS[1], "Mondrian")
            c_m, c_d = get(ds, al, ARMS[2], "marginal"), get(ds, al, ARMS[2], "Mondrian")
            a_m, a_d = get(ds, al, ARMS[0], "marginal"), get(ds, al, ARMS[0], "Mondrian")
            log("  %s   target %.2f" % (ds, tgt))

            # implementation check 1 - does Mondrian hold nominal per class on the exchangeable baseline?
            if b_d is not None:
                _sdp = b_d.get("cov_pos_sd")
                _sdn = b_d.get("cov_neg_sd")
                _sdp = 0.0 if _sdp != _sdp else float(_sdp)
                _sdn = 0.0 if _sdn != _sdn else float(_sdn)
                _ok = b_d["cov_pos"] + 2 * _sdp >= tgt and b_d["cov_neg"] + 2 * _sdn >= tgt
                log(
                    "    check 1  B (exchangeable) Mondrian per class %.4f / %.4f -> %s"
                    % (
                        b_d["cov_pos"],
                        b_d["cov_neg"],
                        (
                            "at nominal, as guaranteed"
                            if _ok
                            else "**below nominal - look at the implementation before interpreting**"
                        ),
                    )
                )

            # implementation check 2 - does label shift alone lower the marginal procedure's overall coverage?
            if all(x is not None for x in (b_m, c_m, b_d, c_d)):
                _dm = c_m["cov_all"] - b_m["cov_all"]
                _dd = c_d["cov_all"] - b_d["cov_all"]
                _sd = c_m.get("cov_all_sd")
                _sd = 0.0 if _sd != _sd else float(_sd)
                log(
                    "    check 2  B->C (label shift only) overall coverage marginal %+.4f, Mondrian %+.4f"
                    "  (C marginal %.4f, Mondrian %.4f) -> %s"
                    % (
                        _dm,
                        _dd,
                        c_m["cov_all"],
                        c_d["cov_all"],
                        (
                            "as the theory says - only the marginal procedure moves"
                            if abs(_dm) > abs(_dd)
                            else "not as the theory says - look at the implementation before interpreting"
                        ),
                    )
                )

            # the verdict proper - does A fall below nominal per class?
            if a_m is None or a_d is None:
                log("")
                continue
            for lab, r in (("marginal", a_m), ("Mondrian", a_d)):
                for cls, ck, nk in (
                    ("positive", "cov_pos", "n_pos"),
                    ("negative", "cov_neg", "n_neg"),
                ):
                    z = z_below(r[ck], r[nk], tgt)
                    v = (
                        "below nominal (significant, one-sided z < -1.645)"
                        if z < -1.645
                        else (
                            "at or above nominal"
                            if r[ck] >= tgt
                            else "below nominal but not significant in this sample"
                        )
                    )
                    log(
                        "    A %-8s %s coverage %.4f (n=%d, z=%+.2f) -> %s"
                        % (lab, cls, r[ck], int(r[nk]), z, v)
                    )
            _zp = z_below(a_d["cov_pos"], a_d["n_pos"], tgt)
            _zn = z_below(a_d["cov_neg"], a_d["n_neg"], tgt)
            _bad = [c for c, z in (("positive", _zp), ("negative", _zn)) if z < -1.645]
            log(
                "    → %s"
                % (
                    "**Mondrian is below nominal for the %s class too. Adding the guarantee "
                    "does not restore coverage - there is a component that does not reduce "
                    "to label shift.**" % "·".join(_bad)
                    if _bad
                    else "**Mondrian is not significantly below nominal for either class. The "
                    "'marginal coverage only' of limitation 5 is closed by a class-conditional "
                    "procedure. The prediction set size changes by %+.3f.**"
                    % (a_d["set_size"] - a_m["set_size"])
                )
            )
            log(
                "    the marginal procedure's per-class coverage is lopsided at %.4f / %.4f - "
                "the overall %.4f is their weighted mean, weighted by the held-out positive rate."
                % (a_m["cov_pos"], a_m["cov_neg"], a_m["cov_all"])
            )
            log("")
    log("saved: %s" % OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--judge-only", action="store_true")
    a = ap.parse_args()
    if a.fresh and os.path.exists(OUT):
        os.remove(OUT)
    log("Label-conditional (Mondrian) conformal prediction - limitation 5")
    log(
        "The calibration set is split by true label and a quantile taken per class. %d control repeats, seed %d"
        % (a.reps, S.SEED)
    )
    log("")
    done = done_set()
    if done and not a.judge_only:
        log(
            "%d combinations already done are skipped (resuming). Use --fresh to start over."
            % len(done)
        )
        log("")
    if not a.judge_only:
        progress("starting (%d control repeats, %d already done)" % (a.reps, len(done)))
        for name, fn in S.DATASETS:
            run(name, fn, a.reps, done)
    judge()
    log.save(Path(RES) / "mondrian_conformal_summary.txt")


if __name__ == "__main__":
    main()
