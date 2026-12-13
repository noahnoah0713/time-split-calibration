"""
Brier decomposition on the set before the label-conflict filter - the
sensitivity analysis behind Results §15.

Why this is needed
------------------
Structure-based deduplication folds salts and stereoisomers onto a common
parent, and occasionally that puts two entries with opposite labels in one
group. Rather than keeping an arbitrary member, the rule removes the whole
conflicted group (one group in DILIrank, thirteen in DICTrank). Showing that
the rule did not manufacture the result means running the same decomposition
on the set before the filter and comparing the calibration share.

What it does
------------
  before : dilirank2_with_year_preconflict.csv (797) /
           dictrank_processed_preconflict.csv  (932)
  after  : dilirank2_with_year.csv (796) / dictrank_processed.csv (919)

  For each of the four sets: fit the time split, decompose, average the
  random baseline over N_REPEATS, take the calibration share. The two 'after'
  rows reproduce the reported values (86.1% / 82.5%).

  The decomposition, the control and the share formula are imported from
  brier_decomposition.py and year_sensitivity.py rather than reimplemented.
  The random baseline is R1, which does not match prevalence, the same
  baseline the reported 86.1% / 82.5% use.

Usage
-----
    conda activate pharmml
    python src/prefilter_share.py

Output
------
    results/prefilter_share.csv
    results/prefilter_share_summary.txt
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from brier_decomposition import N_REPEATS, SEED  # noqa: E402
import year_sensitivity as Y  # noqa: E402

PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

SETS = [
    ("DILIrank", "before the filter", "dilirank2_with_year_preconflict.csv"),
    ("DILIrank", "after the filter (reported)", "dilirank2_with_year.csv"),
    ("DICTrank", "before the filter", "dictrank_processed_preconflict.csv"),
    ("DICTrank", "after the filter (reported)", "dictrank_processed.csv"),
]

lines = []


def log(m=""):
    print(m, flush=True)
    lines.append(str(m))


def main():
    log("Brier decomposition before and after the label-conflict filter - Results §15")
    log("=" * 78)
    log(
        f"cut-off {Y.CUTOFF} | random baseline averaged over {N_REPEATS} (prevalence not matched = R1) | seed {SEED}"
    )
    log()

    rows = []
    for name, tag, fn in SETS:
        path = PROC / fn
        if not path.exists():
            raise SystemExit(f"[stop] input file missing: {path}")
        df = Y.load(path)
        n_test = int((df["approval_year"].values >= Y.CUTOFF).sum())
        log(
            f"{name:<10} {tag:<14} n={len(df):<5} held-out {n_test}  computing the random baseline ..."
        )
        rel_r, res_r, ece_r, _ = Y.random_baseline(df, n_test)
        r = Y.evaluate(df, rel_r, res_r, ece_r)
        r = {"dataset": name, "variant": tag, "source_file": fn, **r}
        rows.append(r)

    out = pd.DataFrame(rows)
    out.to_csv(RES / "prefilter_share.csv", index=False)

    log()
    log("=" * 78)
    log("results")
    log("=" * 78)
    log(
        f"{'dataset':<10}{'variant':<16}{'n':>6}{'held-out':>7}{'AUROC':>9}"
        f"{'ECE':>9}{'random ECE':>11}{'ratio':>8}{'share%':>9}"
    )
    log("-" * 78)
    for r in rows:
        log(
            f"{r['dataset']:<10}{r['variant']:<16}{r['n']:>6}{r['n_test']:>7}"
            f"{r['AUROC']:>9.4f}{r['ECE']:>9.4f}{r['ECE_random_mean']:>11.4f}"
            f"{r['ece_ratio']:>8.2f}{r['pct_from_reliability']:>9.1f}"
        )
    log("-" * 78)
    log()
    log("verdict")
    for name in ("DILIrank", "DICTrank"):
        pre = next(r for r in rows if r["dataset"] == name and r["variant"] == "before the filter")
        cur = next(
            r for r in rows if r["dataset"] == name and r["variant"].startswith("after the filter")
        )
        d = cur["pct_from_reliability"] - pre["pct_from_reliability"]
        direction = "up" if d > 0 else ("down" if d < 0 else "unchanged")
        log(
            f"  {name}  calibration share  before {pre['pct_from_reliability']:.1f}%"
            f"  ->  after {cur['pct_from_reliability']:.1f}%   ({d:+.1f} pp, {direction})"
        )
    log()
    log("  [how to read] If the two datasets move in opposite directions, the")
    log("                filter was not chosen to favour the reported result. If")
    log("                they both move the same way, the text has to say so.")
    log()
    log("saved: " + str(RES / "prefilter_share.csv"))
    log("      " + str(RES / "prefilter_share_summary.txt"))

    (RES / "prefilter_share_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
