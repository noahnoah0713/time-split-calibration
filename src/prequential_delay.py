"""Does periodic retraining survive a label delay - closing limitation 25 (2026-10-21).

Why this is needed
------------------
§34 found that refitting and recalibrating every year lowers ECE by 0.1655 /
0.1759, the one prescription in this paper that works. But §34 puts a
compound into the training window assuming its hepatotoxicity or
cardiotoxicity label was already settled in its approval year. In reality
labels accumulate over time (§12, label maturity). So the recovery in §34 is
an upper bound, and limitation 25 records that while adding that introducing
a label delay would need external data and cannot be done here.

Half of that is wrong. Knowing the real delay would need external data, but
sweeping the delay as an assumption can be done with this data. When the
training window for year T is built, replacing approval_year < T with

    approval_year <= T - 1 - d

admits only the compounds whose labels have had d years to mature. Sweeping
d over 0, 1, 2, 3 and 5 shows at what delay the recovery of §34 disappears,
and turns 'this is an upper bound' into 'this much survives a delay of d
years'.

Design
------
  P0        the fixed model, fitted once on everything before 2010. It does
            not depend on d and is the common baseline for every delay.
            (Strictly, P0's training labels were not all mature in 2010
            either, but it is left as it is to match §34 one for one - the
            summary records this.)
  P1(d)     refit each year, no recalibration, delay d.
  P2(d)     refit each year plus Platt recalibration within the window, delay d.

The evaluated compounds are held the same across every d. A larger d leaves
some years with a training window below MIN_FIT, which are skipped. Comparing
those directly would change the denominator and confuse a delay effect with
an evaluation-set effect. So the evaluable years of each d are found first,
the intersection is taken, and every arm is measured on those compounds only.
The paired bootstrap then becomes valid.

A correctness check: d=0 is run once more without the year restriction and
compared with the P1, P2 and P0 ECEs of §34. It is the same procedure, so the
difference has to be 0.

There is no control arm. The comparison against an exchangeable baseline was
made by §34 at d=0, and the question here is the slope in d, answered by the
paired difference against d=0.

Usage
-----
    python src/prequential_delay.py                # delays 0,1,2,3,5
    python src/prequential_delay.py --delays 0,2,5
    python src/prequential_delay.py --quick        # a plumbing check (delays 0,2)
"""

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared as S

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

OUT = RES / "prequential_delay.csv"
DELTA = RES / "prequential_delay_delta.csv"
SUMM = RES / "prequential_delay_summary.txt"
CHECK = RES / "prequential_delay_check.csv"

CALIB_FRAC = 0.25  # as in §34
N_BOOT = 2000  # as in §34
MIN_FIT = 100  # as in §34
DELAYS_DEFAULT = (0, 1, 2, 3, 5)

_lines = []


def log(m=""):
    print(m)
    _lines.append(m)


def logit(p):
    # the same expression as §34, promoted to float64 (the 2026-10-20 precision fix).
    p = np.clip(np.asarray(p, dtype=np.float64), S.EPS, 1 - S.EPS)
    return np.log(p / (1 - p))


def platt(p_cal, y_cal, p_te):
    if len(np.unique(y_cal)) < 2:
        return np.asarray(p_te, dtype=np.float64)
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(logit(p_cal).reshape(-1, 1), np.asarray(y_cal))
    return lr.predict_proba(logit(p_te).reshape(-1, 1))[:, 1]


def prequential(X, y, yr, years, recal, delay):
    """Expanding-window predictions by year. The window is approval_year <= T - 1 - delay."""
    ps, idxs, sizes = [], [], []
    for T in years:
        te = np.where(yr == T)[0]
        tr = np.where(yr <= T - 1 - delay)[0]
        if len(te) == 0 or len(tr) < MIN_FIT or len(np.unique(y[tr])) < 2:
            continue
        if not recal:
            m = S.make_model().fit(X[tr], y[tr])
            p = m.predict_proba(X[te])[:, 1]
        else:
            srt = tr[np.lexsort((tr, yr[tr]))]
            n_cal = int(len(srt) * CALIB_FRAC)
            fit_i, cal_i = srt[:-n_cal], srt[-n_cal:]
            if len(fit_i) < MIN_FIT or len(np.unique(y[cal_i])) < 2:
                m = S.make_model().fit(X[tr], y[tr])
                p = m.predict_proba(X[te])[:, 1]
            else:
                m = S.make_model().fit(X[fit_i], y[fit_i])
                p = platt(m.predict_proba(X[cal_i])[:, 1], y[cal_i], m.predict_proba(X[te])[:, 1])
        ps.append(p)
        idxs.append(te)
        sizes.append((int(T), len(tr), len(te)))
    if not ps:
        return np.array([]), np.array([], dtype=int), sizes
    return np.concatenate(ps), np.concatenate(idxs), sizes


def paired_delta(y, p_new, p_old, n_boot=N_BOOT, seed=S.SEED):
    """dECE = new - old on the same compounds. Negative is an improvement. The procedure of §34."""
    r = np.random.default_rng(seed)
    y = np.asarray(y)
    n = len(y)
    v = []
    for _ in range(n_boot):
        i = r.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        v.append(S.ece(y[i], p_new[i]) - S.ece(y[i], p_old[i]))
    if not v:
        return float("nan"), float("nan"), float("nan"), 0
    a = np.sort(np.array(v))
    return (float(a.mean()), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)), len(a))


def metrics(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    out = {
        "ece": S.ece(y, p),
        "mean_pred": float(p.mean()),
        "obs_rate": float(y.mean()),
        "n": int(len(y)),
    }
    out["auroc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    try:
        out["slope"] = S.calib_slope(y, p)
    except Exception:
        out["slope"] = float("nan")
    return out


def ref34():
    """The P0, P1 and P2 ECEs of §34 - the reference for the correctness check."""
    f = RES / "prequential_retraining.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    d = d[d.rep == 0]
    out = {}
    for _, r in d.iterrows():
        if str(r.arm).startswith(("P0", "P1", "P2")):
            out[(r.dataset, str(r.arm)[:2])] = float(r.ece)
    return out


def run(name, fn, delays, ref):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values
    tr_m, te_m = S.temporal_masks(df)
    pre, post = np.where(tr_m)[0], np.where(te_m)[0]
    years_all = sorted(set(int(v) for v in yr[post]))

    log("=" * 110)
    log(
        "%s   %d before 2010 / %d after   %d evaluation years (%d-%d)"
        % (name, len(pre), len(post), len(years_all), years_all[0], years_all[-1])
    )
    log("=" * 110)

    # ---- correctness check: does d=0 reproduce §34 (without the year restriction)?
    p1f, i1f, szf = prequential(X, y, yr, years_all, False, 0)
    p2f, i2f, _ = prequential(X, y, yr, years_all, True, 0)
    assert np.array_equal(i1f, i2f), "P1 and P2 evaluate different compounds"
    m0 = S.make_model().fit(X[pre], y[pre])
    p0f = m0.predict_proba(X[i1f])[:, 1]
    chk = [("P0", S.ece(y[i1f], p0f)), ("P1", S.ece(y[i1f], p1f)), ("P2", S.ece(y[i1f], p2f))]
    log("  [correctness] does d=0 reproduce §34?")
    worst = 0.0
    for arm, v in chk:
        r0 = ref.get((name, arm))
        if r0 is None:
            log("    %s  here %.6f   no §34 value" % (arm, v))
            continue
        worst = max(worst, abs(v - r0))
        log("    %s  §34 %.6f  here %.6f  difference %.2e" % (arm, r0, v, abs(v - r0)))
    log("    largest difference %.2e - %s" % (worst, "same" if worst < 1e-12 else "**differs**"))
    log()
    # written to CSV so the report does not have to put these numbers in prose.
    chk_rows = []
    for arm, v in chk:
        r0 = ref.get((name, arm))
        chk_rows.append(
            dict(
                dataset=name,
                arm=arm,
                ref_s34=(float(r0) if r0 is not None else float("nan")),
                here=float(v),
                abs_diff=(abs(v - r0) if r0 is not None else float("nan")),
            )
        )

    # ---- the evaluable years of each delay, and their intersection
    year_sets, cache = {}, {}
    for d in delays:
        a1, j1, s1 = prequential(X, y, yr, years_all, False, d)
        a2, j2, _ = prequential(X, y, yr, years_all, True, d)
        assert np.array_equal(j1, j2), "the compounds evaluated differ at delay %d" % d
        cache[d] = (a1, a2, j1, s1)
        year_sets[d] = set(int(t) for t, _, _ in s1)
        log("  delay %d years - %d evaluable years, %d compounds" % (d, len(s1), len(j1)))
    common = sorted(set.intersection(*year_sets.values())) if year_sets else []
    log(
        "  %d years common to every delay%s"
        % (len(common), (" (%d–%d)" % (common[0], common[-1])) if common else "")
    )
    if not common:
        log("  **no year is common to every delay - no comparison is possible.**")
        return [], [], chk_rows
    log()

    # ---- measure again, restricted to the common years
    keep_mask = np.isin(yr, common)
    rows = []
    store = {}
    for d in delays:
        a1, a2, j1, _ = cache[d]
        sel = np.isin(j1, np.where(keep_mask)[0])
        idx = j1[sel]
        ys = y[idx]
        q1, q2 = a1[sel], a2[sel]
        p0 = m0.predict_proba(X[idx])[:, 1]
        store[d] = (idx, ys, p0, q1, q2)
        for arm, p in (
            ("P0. fixed model", p0),
            ("P1. refit each year", q1),
            ("P2. refit and recalibrate", q2),
        ):
            rows.append(dict(dataset=name, delay=d, arm=arm, n_years=len(common), **metrics(ys, p)))

    # the paired comparison is valid only if every delay evaluates the same compounds
    base_idx = store[delays[0]][0]
    for d in delays[1:]:
        assert np.array_equal(store[d][0], base_idx), (
            "the compounds evaluated at delay %d differ - the intersection did not take" % d
        )

    log(
        "  on the common years - %d compounds evaluated (positive rate %.4f)"
        % (len(base_idx), float(store[delays[0]][1].mean()))
    )
    log()
    log("  %-6s %9s %9s %9s %11s %11s" % ("delay", "P0 ECE", "P1 ECE", "P2 ECE", "P1−P0", "P2−P0"))
    log("  " + "-" * 62)
    deltas = []
    for d in delays:
        idx, ys, p0, q1, q2 = store[d]
        d1 = paired_delta(ys, q1, p0)
        d2 = paired_delta(ys, q2, p0)
        log(
            "  %-6d %9.4f %9.4f %9.4f %11.4f %11.4f"
            % (d, S.ece(ys, p0), S.ece(ys, q1), S.ece(ys, q2), d1[0], d2[0])
        )
        for arm, dd in (("P1. refit each year", d1), ("P2. refit and recalibrate", d2)):
            deltas.append(
                dict(
                    dataset=name,
                    delay=d,
                    arm=arm,
                    vs="P0. fixed model",
                    dece=dd[0],
                    lo=dd[1],
                    hi=dd[2],
                    n_boot=dd[3],
                    excludes_zero=bool(dd[1] * dd[2] > 0),
                )
            )
    log()
    log("  against delay 0 - how much of the recovery is lost (positive is worse)")
    for d in delays[1:]:
        for ai, arm in ((3, "P1. refit each year"), (4, "P2. refit and recalibrate")):
            _, ys, _, _, _ = store[d]
            new = store[d][ai]
            old = store[delays[0]][ai]
            dd = paired_delta(ys, new, old)
            log(
                "    delay %d years  %-18s dECE %+.4f [%+.4f, %+.4f]  %s"
                % (
                    d,
                    arm,
                    dd[0],
                    dd[1],
                    dd[2],
                    "significant" if dd[1] * dd[2] > 0 else "the interval includes 0",
                )
            )
            deltas.append(
                dict(
                    dataset=name,
                    delay=d,
                    arm=arm,
                    vs="the same arm at a delay of %d years" % delays[0],
                    dece=dd[0],
                    lo=dd[1],
                    hi=dd[2],
                    n_boot=dd[3],
                    excludes_zero=bool(dd[1] * dd[2] > 0),
                )
            )
    log()
    return rows, deltas, chk_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delays", type=str, default="")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.delays:
        delays = tuple(int(v) for v in a.delays.split(","))
    elif a.quick:
        delays = (0, 2)
    else:
        delays = DELAYS_DEFAULT
    delays = tuple(sorted(set(delays)))
    assert delays[0] == 0, "delay 0 is the reference and has to be included"

    t0 = time.time()
    log("Label delay sensitivity - limitation 25")
    log(
        "delays %s years, calibration fraction %.2f, %d bootstrap draws, minimum window %d, seed %d"
        % (",".join(str(d) for d in delays), CALIB_FRAC, N_BOOT, MIN_FIT, S.SEED)
    )
    log()
    ref = ref34()
    rows, deltas, checks = [], [], []
    for name, fn in S.DATASETS:
        r, dl, ck = run(name, fn, delays, ref)
        rows += r
        deltas += dl
        checks += ck
    pd.DataFrame(rows).to_csv(OUT, index=False)
    pd.DataFrame(deltas).to_csv(DELTA, index=False)
    pd.DataFrame(checks).to_csv(CHECK, index=False)
    log("=" * 110)
    log("how to read")
    log("=" * 110)
    log(
        "A negative P2-P0 whose interval excludes 0 means the prescription still works at that delay."
    )
    log("A dECE against delay 0 growing positive means the delay is eating the recovery.")
    log("P0 is the common baseline and does not depend on the delay - it is fitted once")
    log("on everything before 2010, and strictly its labels were not all mature in 2010")
    log("either. It is left that way to match §34 one for one, and that stands as a limitation.")
    log()
    log("took %.1f min" % ((time.time() - t0) / 60))
    SUMM.write_text("\n".join(_lines), encoding="utf-8")
    print("\nsaved: %s\n      %s\n      %s\n      %s" % (OUT, DELTA, CHECK, SUMM))


if __name__ == "__main__":
    main()
