"""Does calibration break further as the prediction horizon lengthens - ratios by band.

Why this is needed (what §13.4 left unfinished)
-----------------------------------------------
§13.4 splits the held-out set into approval-year bands and reports their
ECEs. DILIrank goes from 0.3136 in 2010-2013 to 0.6158 from 2018, nearly
double. But that section says of itself: "a per-band control cannot be
defined, so no ratio was computed and only the trend in absolute ECE is
reported."

That one line is the largest piece of unfinished business in the paper.
Absolute ECEs cannot be compared directly, because n and the positive rate
differ by band. The 2018-on band holds n=57 at a positive rate of 0.1404,
which is a different task from 2010-2013 (n=50, 0.5200). A lower positive
rate raises ECE automatically (the law of §19). So nothing currently
separates a horizon effect from a prevalence effect.

The referee asks whether it gets worse with time or whether the positive
rate simply fell. This script answers by building a control for each band.

Design
------
Each band gets a random-split control at its own n and positive rate.
  R1  same n, positive rate not matched
  R2  same n + same positive rate (held-out side only)
  R3  same n + same positive rate + the training rate matched too
That gives a ratio per band and makes the bands comparable. The ratio also
carries an interval from a held-out bootstrap (the method of §26, numerator
only).

R2 and R3 are what separate horizon from prevalence. If their ratios climb
across the bands, 'it gets worse as the horizon lengthens' holds
independently of the positive rate. If they do not, the trend of §13.4 is a
consequence of the falling positive rate and has to be written that way.

Usage
-----
    python src/horizon_ratio.py                 # 200 control repeats
    python src/horizon_ratio.py --reps 20       # a quick check
    python src/horizon_ratio.py --edges 2014,2018

Output
------
    results/horizon_ratio.csv
    results/horizon_ratio_summary.txt
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _shared as S

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
log = S.Log()

N_BOOT = 4000
MIN_N = 30  # no ratio is computed for a band smaller than this
OUT = os.path.join(RES, "horizon_ratio.csv")
PROG = os.path.join(RES, "horizon_ratio_progress.txt")

# 2026-10-20: this script is the heaviest - 3 bands x 3 controls x N repeats
# x 2 datasets. The first run was interrupted, and because it saved only once
# at the very end, the finished bands were lost too. Each band is now appended
# as it finishes, and a re-run skips any (dataset, band) already present.


def progress(m):
    with open(PROG, "a", encoding="utf-8") as f:
        f.write("%s  %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), m))


def append_row(row):
    """Append one band to the CSV at once, so an interruption keeps what is done."""
    df = pd.DataFrame([row])
    if os.path.exists(OUT):
        df.to_csv(OUT, mode="a", header=False, index=False, encoding="utf-8")
    else:
        df.to_csv(OUT, index=False, encoding="utf-8")


def already_done():
    """The set of (dataset, band) already finished."""
    if not os.path.exists(OUT):
        return set()
    try:
        d = pd.read_csv(OUT)
    except Exception:
        return set()
    if "dataset" not in d.columns or "window" not in d.columns:
        return set()
    return set(zip(d.dataset.astype(str), d.window.astype(str)))


def boot_ratio_num(y, p, ctrl, n_boot, seed):
    """A ratio interval from resampling the numerator (the band's held-out set) only. The predictions are fixed."""
    if not (ctrl == ctrl) or ctrl <= 0:
        return float("nan"), float("nan")
    r = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    n = len(y)
    v = []
    for _ in range(n_boot):
        i = r.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        v.append(S.ece(y[i], p[i]) / ctrl)
    if not v:
        return float("nan"), float("nan")
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def run(name, fn, edges, reps, done):
    df = S.load(os.path.join(PROC, fn))
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    yr = df["approval_year"].values
    tr_m, te_m = S.temporal_masks(df)
    tr, te = np.where(tr_m)[0], np.where(te_m)[0]
    rate_tr = float(y[tr].mean())

    m = S.make_model().fit(X[tr], y[tr])
    p_all = np.full(len(y), np.nan)
    p_all[te] = m.predict_proba(X[te])[:, 1]

    # the bands - [CUTOFF, e1), [e1, e2), [e2, inf)
    bounds = [S.CUTOFF] + list(edges) + [int(yr.max()) + 1]
    wins = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = te[(yr[te] >= a) & (yr[te] < b)]
        wins.append(("%d-%d" % (a, b - 1), a, b, idx))

    log("=" * 122)
    log(
        "%s   train %d (positive rate %.4f) / held out %d   %d control repeats, %d bootstrap draws"
        % (name, len(tr), rate_tr, len(te), reps, N_BOOT)
    )
    log("=" * 122)
    log(
        "%-12s %6s %9s %9s %9s %9s %9s %9s %-18s"
        % (
            "band",
            "n",
            "pos rate",
            "AUROC",
            "ECE",
            "R1 ratio",
            "R2 ratio",
            "R3 ratio",
            "R3 ratio 95%CI",
        )
    )
    log("-" * 122)

    rows = []
    for lab, a, b, idx in wins:
        if (name, lab) in done:
            log("%-12s already computed - skipped (resuming)" % lab)
            continue
        if len(idx) < MIN_N or len(np.unique(y[idx])) < 2:
            log("%-12s %6d  too few or one class only - skipped" % (lab, len(idx)))
            continue
        n_w = len(idx)
        rate_w = float(y[idx].mean())
        ece_w = S.ece(y[idx], p_all[idx])
        auc_w = float(roc_auc_score(y[idx], p_all[idx]))

        ctrl = {}
        for tag, mt, mr in (("R1", False, False), ("R2", True, False), ("R3", True, True)):
            E = []
            for i in range(reps):
                r = np.random.default_rng(S.SEED + i)
                perm = r.permutation(len(y))
                ti, ri = perm[:n_w], perm[n_w:]
                if mt:
                    ti = S.subsample_to_rate(y, ti, rate_w, r)
                if mr:
                    ri = S.subsample_to_rate(y, ri, rate_tr, r)
                if len(np.unique(y[ti])) < 2 or len(np.unique(y[ri])) < 2:
                    continue
                if len(ti) < 20 or len(ri) < 100:
                    continue
                mm = S.make_model().fit(X[ri], y[ri])
                E.append(S.ece(y[ti], mm.predict_proba(X[ti])[:, 1]))
            ctrl[tag] = (float(np.mean(E)) if E else float("nan"), len(E))
        lo3, hi3 = boot_ratio_num(y[idx], p_all[idx], ctrl["R3"][0], N_BOOT, S.SEED + 3)
        row = {
            "dataset": name,
            "window": lab,
            "year_from": a,
            "year_to": b - 1,
            "n": n_w,
            "pos_rate": rate_w,
            "gap_vs_train": rate_w - rate_tr,
            "auroc": auc_w,
            "ece": ece_w,
        }
        for tag in ("R1", "R2", "R3"):
            c, nv = ctrl[tag]
            row["%s_ece" % tag.lower()] = c
            row["%s_n_rep" % tag.lower()] = nv
            row["%s_ratio" % tag.lower()] = ece_w / c if c == c and c > 0 else float("nan")
        row["r3_ratio_lo"] = lo3
        row["r3_ratio_hi"] = hi3
        row["r3_excludes_one"] = bool(lo3 == lo3 and lo3 > 1.0)
        rows.append(row)
        append_row(row)
        progress("%s %s done (n=%d, R3 ratio %.2f)" % (name, lab, n_w, row["r3_ratio"]))
        log(
            "%-12s %6d %9.4f %9.4f %9.4f %9.2f %9.2f %9.2f [%5.2f, %5.2f]"
            % (
                lab,
                n_w,
                rate_w,
                auc_w,
                ece_w,
                row["r1_ratio"],
                row["r2_ratio"],
                row["r3_ratio"],
                lo3,
                hi3,
            )
        )
    log("")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--edges", type=str, default="2014,2018")
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="ignore the existing results and recompute from the start",
    )
    ap.add_argument(
        "--judge-only",
        action="store_true",
        help="reprint the verdict from the saved CSV only (no model fitting)",
    )
    a = ap.parse_args()
    if a.fresh and os.path.exists(OUT):
        os.remove(OUT)
    edges = [int(x) for x in a.edges.split(",") if x.strip()]

    log("Does calibration break further as the prediction horizon lengthens - ratios by band")
    log("§13.4 reported the trend in absolute ECE only. A control matched on n and")
    log(
        "positive rate is built for each band, separating the horizon effect from the prevalence effect."
    )
    log(
        "band edges %s, %d control repeats, %d bootstrap draws, seed %d"
        % (edges, a.reps, N_BOOT, S.SEED)
    )
    log("")

    done = already_done()
    if done:
        log("%d bands already done are skipped (resuming). Use --fresh to start over." % len(done))
        log("")
    if a.judge_only:
        log("recomputing the verdict only (no model fitting).")
        log("")
    else:
        progress("starting (%d control repeats, %d bands already done)" % (a.reps, len(done)))
        for name, fn in S.DATASETS:
            run(name, fn, edges, a.reps, done)
    # the verdict is computed by re-reading the whole incrementally saved CSV
    if not os.path.exists(OUT):
        log("no band was computed - stopping.")
        return
    out = pd.read_csv(OUT)

    log("=" * 122)
    log("verdict")
    log("=" * 122)
    log("[how to read] Absolute ECE climbing across the bands does not on its own mean")
    log("              'because the horizon lengthened'. A falling positive rate raises")
    log("              ECE through the law of §19 alone. **The rate-matched R2 and R3")
    log("              ratios have to climb** before a horizon effect can be claimed.")
    log("")
    for d, g in out.groupby("dataset", sort=False):
        g = g.sort_values("year_from")
        log("  %s" % d)
        log("    absolute ECE  %s" % " → ".join("%.4f" % v for v in g.ece))
        log("    positive rate %s" % " → ".join("%.4f" % v for v in g.pos_rate))
        log("    R1 ratio      %s" % " → ".join("%.2f" % v for v in g.r1_ratio))
        log("    R2 ratio      %s" % " → ".join("%.2f" % v for v in g.r2_ratio))
        log("    R3 ratio      %s" % " → ".join("%.2f" % v for v in g.r3_ratio))
        # fixed 2026-10-20: this used to print 'there is a separate horizon effect'
        # from monotonicity alone. That was wrong. A change smaller than the interval
        # width cannot settle a trend. DICTrank's R3 ratio moves by +0.035 while the
        # half-width is 0.3-0.6 - inside the noise. The change is now compared with
        # the half-width of the intervals of the two end bands.
        _e_up = bool(g.ece.iloc[-1] > g.ece.iloc[0])
        _d3 = float(g.r3_ratio.iloc[-1] - g.r3_ratio.iloc[0])
        _hw = (
            0.5
            * float(
                (g.r3_ratio_hi.iloc[0] - g.r3_ratio_lo.iloc[0])
                + (g.r3_ratio_hi.iloc[-1] - g.r3_ratio_lo.iloc[-1])
            )
            / 2.0
        )
        _mono3 = bool(all(x < yv for x, yv in zip(g.r3_ratio, g.r3_ratio[1:])))
        log(
            "    absolute ECE rises %s / R3 ratio change %+.3f (monotone %s) / mean half-width of the end bands %.3f"
            % ("yes" if _e_up else "no", _d3, "yes" if _mono3 else "no", _hw)
        )
        if abs(_d3) < _hw:
            log(
                "    -> **the R3 ratio changes by %+.3f, less than the half-width of %.3f. This sample"
                % (_d3, _hw)
            )
            log("      cannot settle a horizon trend.** The rise in absolute ECE goes together")
            log(
                "      with the falling positive rate, so the §13.4 trend must not be used as a horizon effect."
            )
        elif _d3 > 0:
            log(
                "    -> **the ratio climbs beyond the interval width even after matching the rate.**"
            )
            log("      A horizon effect can be claimed separately.")
        else:
            log("    -> **matching the rate makes the ratio fall instead.** The §13.4 trend is")
            log("      a consequence of the falling positive rate.")
        log(
            "    bands whose R3 interval excludes 1: %d/%d" % (int(g.r3_excludes_one.sum()), len(g))
        )
        log("")
    log(
        "  **the bands are small** (smallest %d). The per-band ratio intervals are wide, so read "
        "only the direction of the trend and do not compare point estimates." % int(out.n.min())
    )
    log("")
    log("saved: %s" % os.path.join(RES, "horizon_ratio.csv"))
    log.save(Path(RES) / "horizon_ratio_summary.txt")


if __name__ == "__main__":
    main()
