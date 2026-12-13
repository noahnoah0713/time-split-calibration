"""Remove the arbitrariness from the 'useful improvement' threshold - limitation 23.

Why this is needed
------------------
§29 sorts the negative results of the remedies into three verdicts.

  (a) the whole interval is below 0 - the improvement is significant
  (b) even the largest improvement the interval allows falls short of 25% of the gap
  (c) the interval cannot yet rule out a useful improvement

The 25% is a number I chose. Limitation 23 records it as 'chosen in advance
but arbitrary', and recording it is not enough. The referee asks whether 30%
would change the conclusion.

What this script does
---------------------
It sweeps the threshold U from 0.05 to 0.60 and counts where each arm's
verdict flips. The point is that the flip of any arm is set by a single
number:

    U* = (the largest improvement the interval allows) / (the gap to close)
       = (-lower bound of d) / gap

U > U* gives (b), U < U* gives (c). So reporting U* per arm lets the reader
read off the verdict under any threshold, and there is no threshold left to
choose.

No model is refitted - only the d intervals and gaps stored by §29 are used,
so this takes seconds.

Usage
-----
    python src/useful_threshold_sweep.py

Output
------
    results/useful_threshold_sweep.csv        U* per arm
    results/useful_threshold_grid.csv         verdict counts by threshold
    results/useful_threshold_sweep_summary.txt
"""

import os
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

# This script only does arithmetic - no rdkit, sklearn or xgboost. So it does
# not pull in _shared and implements its own logging. The point is that it has
# to run where the modelling environment is absent.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


class _Log(object):
    def __init__(self):
        self.lines = []

    def __call__(self, m=""):
        print(m, flush=True)
        self.lines.append(str(m))

    def save(self, path):
        Path(path).write_text("\n".join(self.lines) + "\n", encoding="utf-8")


log = _Log()

GRID = [round(0.05 * k, 2) for k in range(1, 13)]  # 0.05 ~ 0.60
REF = 0.25  # the threshold §29 used


def verdict(lo, hi, gap, U):
    """The same rule as verdict() in §29, with U swapped in."""
    if hi < 0:
        return "a"
    if lo > 0:
        return "a'"
    if gap != gap or gap <= 0:
        return "c"
    return "b" if (-lo) < U * gap else "c"


def main():
    log("Removing the arbitrariness from the 'useful improvement' threshold - limitation 23")
    log(
        "Sweeps the §29 threshold of %.0f%% over %.0f%%-%.0f%% and counts where the verdicts flip."
        % (REF * 100, min(GRID) * 100, max(GRID) * 100)
    )
    log("No model is refitted - only the stored d intervals and gaps are used.")
    log("")

    p = os.path.join(RES, "remedy_power.csv")
    assert os.path.exists(p), "remedy_power.csv is missing - run §29 first"
    d = pd.read_csv(p)
    pa = os.path.join(RES, "remedy_power_ad.csv")
    ad = pd.read_csv(pa) if os.path.exists(pa) else None

    # ---- the flip point U* per arm ----
    rows = []
    for _, r in d.iterrows():
        gap = float(r.gap_to_control)
        lo, hi = float(r.delta_lo), float(r.delta_hi)
        fixed = (hi < 0) or (lo > 0)  # arms whose verdict is fixed regardless of U
        ustar = (-lo) / gap if gap > 0 else float("nan")
        rows.append(
            {
                "dataset": r.dataset,
                "remedy": r.remedy,
                "deployable": r.deployable,
                "delta": float(r.delta),
                "delta_lo": lo,
                "delta_hi": hi,
                "gap_to_control": gap,
                "u_star": ustar,
                "u_independent": bool(fixed),
                "verdict_at_ref": verdict(lo, hi, gap, REF),
            }
        )
    U = pd.DataFrame(rows)
    U.to_csv(os.path.join(RES, "useful_threshold_sweep.csv"), index=False, encoding="utf-8")

    log(
        "%-10s %-36s %-14s %9s %-10s"
        % ("dataset", "remedy", "deployment", "U*", "verdict at %.0f%%" % (REF * 100))
    )
    log("-" * 96)
    for _, r in U.iterrows():
        log(
            "%-10s %-36s %-14s %9s %-10s"
            % (
                r.dataset,
                r.remedy,
                r.deployable,
                "—" if r.u_independent else "%.3f" % r.u_star,
                "(%s)" % r.verdict_at_ref,
            )
        )
    log("")

    # ---- verdict counts by threshold ----
    grid = []
    for u in GRID:
        v = [
            verdict(float(r.delta_lo), float(r.delta_hi), float(r.gap_to_control), u)
            for _, r in d.iterrows()
        ]
        grid.append(
            {
                "useful": u,
                "n_ga": v.count("a"),
                "n_ga_bad": v.count("a'"),
                "n_na": v.count("b"),
                "n_da": v.count("c"),
            }
        )
    G = pd.DataFrame(grid)
    G.to_csv(os.path.join(RES, "useful_threshold_grid.csv"), index=False, encoding="utf-8")
    log("%8s %8s %8s %8s %8s" % ("reference", "(a)", "(a')", "(b)", "(c)"))
    log("-" * 96)
    for _, r in G.iterrows():
        mark = "  ← §29" if abs(float(r.useful) - REF) < 1e-9 else ""
        log(
            "%7.0f%% %8d %8d %8d %8d%s" % (r.useful * 100, r.n_ga, r.n_ga_bad, r.n_na, r.n_da, mark)
        )
    log("")

    # ---- verdict ----
    log("=" * 96)
    log("verdict")
    log("=" * 96)
    _fixed = U[U.u_independent]
    log(
        "  **arms whose verdict is fixed regardless of the threshold: %d/%d.** Their intervals exclude 0, so"
        % (len(_fixed), len(U))
    )
    log(
        "  every threshold gives (a) or (a') - %s."
        % ", ".join(
            "%s %s" % (r.dataset, str(r.remedy).split(".")[0]) for _, r in _fixed.iterrows()
        )
    )
    log("")
    _var = U[~U.u_independent].sort_values("u_star")
    log(
        "  **U\\* for the %d arms the threshold does bite on** (above it the verdict is (b), below it (c)):"
        % len(_var)
    )
    for _, r in _var.iterrows():
        log(
            "      %-10s %-36s U* = %.3f  -> (%s) at a threshold of %.0f%%"
            % (r.dataset, r.remedy, r.u_star, r.verdict_at_ref, REF * 100)
        )
    log("")
    if len(_var):
        lo_u, hi_u = float(_var.u_star.min()), float(_var.u_star.max())
        log(
            "  U\\* is spread over %.3f-%.3f, so there is no need to settle on one threshold -"
            % (lo_u, hi_u)
        )
        log("  **reporting U\\* per arm lets the reader apply their own.**")
        log("")
        # arms whose (b)/(c) verdict changes with the threshold
        for u in (0.10, 0.20, 0.25, 0.30, 0.50):
            chg = [
                (r.dataset, r.remedy)
                for _, r in _var.iterrows()
                if (verdict(r.delta_lo, r.delta_hi, r.gap_to_control, u) != r.verdict_at_ref)
            ]
            log(
                "    %d arms change verdict between a threshold of %.0f%% and %.0f%%%s"
                % (
                    len(chg),
                    u * 100,
                    REF * 100,
                    (
                        (": " + ", ".join("%s %s" % (a, str(b).split(".")[0]) for a, b in chg))
                        if chg
                        else ""
                    ),
                )
            )
    log("")
    log(
        "  **a sentence for the text** - setting the 'useful improvement' threshold at %.0f%% is an "
        "arbitrary choice, but" % (REF * 100)
    )
    log("  U\\* is reported for every arm, so **the conclusion does not hang on it.** Lowering the")
    log(
        "  threshold to %.0f%% or raising it to %.0f%% leaves the %d (a) and (a') verdicts unchanged."
        % (min(GRID) * 100, max(GRID) * 100, len(_fixed))
    )
    log("")

    if ad is not None:
        # the filter arms take their 'gap' from that dataset's §29 gap, so they read on the same scale
        _gapd = {r.dataset: float(r.gap_to_control) for _, r in d.iterrows()}
        ad = ad.copy()
        ad["u_star"] = [abs(float(r.delta_lo)) / _gapd[r.dataset] for _, r in ad.iterrows()]
        ad["n_incl_zero"] = [(float(r.delta_lo) < 0 < float(r.delta_hi)) for _, r in ad.iterrows()]
        ad.to_csv(os.path.join(RES, "useful_threshold_sweep_ad.csv"), index=False, encoding="utf-8")
        log(
            "  The %d applicability-filter settings were converted the same way - %d of "
            "%d have an interval including 0 and U* runs %.3f-%.3f (§29.3). The larger the share discarded, the higher U* "
            "- because the power disappears."
            % (len(ad), int(ad.n_incl_zero.sum()), len(ad), ad.u_star.min(), ad.u_star.max())
        )
        for _, r in ad.sort_values(["dataset", "drop_frac"]).iterrows():
            log("      %-10s discarded %.1f  U* = %.3f" % (r.dataset, r.drop_frac, r.u_star))
        log("")
    log("saved: %s" % os.path.join(RES, "useful_threshold_sweep.csv"))
    log("      %s" % os.path.join(RES, "useful_threshold_grid.csv"))
    log.save(Path(RES) / "useful_threshold_sweep_summary.txt")


if __name__ == "__main__":
    main()
