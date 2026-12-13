"""
Count the compound overlap between the two datasets (2026-09-28).

Why this is a separate script
-----------------------------
The overlap figures in §18 'methodological choices' - the number of shared
compounds, the two percentages and the exclusive counts - were worked out by
hand while writing, and the recount of 2026-09-28 did not reproduce them
(appendix B-8). Those numbers set how strongly 'reproduced in two datasets'
can be claimed, so the machine recounts them every time.

It uses neither rdkit nor xgboost: the ikey14 column is already in the
preprocessed files and pandas alone finishes the job, so the count can be
checked in any environment.

Key
---
ikey14 = the first 14 characters of the InChIKey, the skeleton block. The
upstream pipeline already deduplicated on this key, so it is unique inside
each dataset (checked and printed below). Counting on the full 27-character
key separates stereoisomers and lowers the shared count; that number is
printed too.

Run
---
    python src/overlap_count.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

CUTOFF = 2010
DATASETS = [("DILIrank", "dilirank2_with_year.csv"), ("DICTrank", "dictrank_processed.csv")]

lines = []


def log(m=""):
    print(m, flush=True)
    lines.append(str(m))


def load(path):
    df = pd.read_csv(path).dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    return df.reset_index(drop=True)


def main():
    frames, keys = {}, {}
    log("compound overlap between the two datasets")
    log(f"key: ikey14 (first 14 characters of the InChIKey), cut-off {CUTOFF}")
    log("=" * 88)
    for name, f in DATASETS:
        df = load(PROC / f)
        frames[name] = df
        keys[name] = set(df["ikey14"].dropna())
        dup = len(df) - df["ikey14"].nunique()
        log(
            f"  {name:10s} {len(df)} rows   distinct ikey14 "
            f"{df['ikey14'].nunique()}   missing "
            f"{int(df['ikey14'].isna().sum())}   duplicates within the set {dup}"
        )

    a, b = [n for n, _ in DATASETS]
    shared = keys[a] & keys[b]
    log("")
    log(f"  {len(shared)} shared compounds")
    log(
        f"    {len(shared)/len(frames[a])*100:.1f}% of {a}"
        f"  /  {len(shared)/len(frames[b])*100:.1f}% of {b}"
    )

    # count on the full 27-character key too, where both files carry inchikey
    if all("inchikey" in frames[n].columns for n in (a, b)):
        k27 = {n: set(frames[n]["inchikey"].dropna()) for n in (a, b)}
        s27 = k27[a] & k27[b]
        log(
            f"  [note] {len(s27)} shared on the full 27-character InChIKey"
            f"  ({len(s27)/len(frames[a])*100:.1f}% / "
            f"{len(s27)/len(frames[b])*100:.1f}%)"
        )

    rows = []
    log("")
    log("time-split distribution of the exclusive compounds")
    log("-" * 88)
    log(
        f"{'dataset':10s} {'excl.':>6s} {'train':>7s} {'pos rate':>7s} "
        f"{'held-out':>7s} {'pos':>5s} {'neg':>5s} {'pos rate':>7s}"
    )
    for name in (a, b):
        df = frames[name]
        other = keys[b] if name == a else keys[a]
        ex = df[~df["ikey14"].isin(other)]
        tr = ex[ex.approval_year < CUTOFF]
        te = ex[ex.approval_year >= CUTOFF]
        log(
            f"{name:10s} {len(ex):6d} {len(tr):7d} "
            f"{tr.y.mean()*100:6.1f}% {len(te):7d} {int(te.y.sum()):5d} "
            f"{len(te)-int(te.y.sum()):5d} {te.y.mean()*100:6.1f}%"
        )
        rows.append(
            dict(
                dataset=name,
                n_analysis=len(df),
                n_unique_key=int(df["ikey14"].nunique()),
                n_shared=len(shared),
                shared_pct=len(shared) / len(df) * 100,
                n_exclusive=len(ex),
                n_exclusive_train=len(tr),
                n_exclusive_test=len(te),
                n_exclusive_test_pos=int(te.y.sum()),
                n_exclusive_test_neg=len(te) - int(te.y.sum()),
                pos_rate_exclusive_train=float(tr.y.mean()),
                pos_rate_exclusive_test=float(te.y.mean()),
                n_shared_train=int((df["ikey14"].isin(shared) & (df.approval_year < CUTOFF)).sum()),
                n_shared_test=int((df["ikey14"].isin(shared) & (df.approval_year >= CUTOFF)).sum()),
            )
        )

    pd.DataFrame(rows).to_csv(RES / "compound_overlap.csv", index=False)
    log("")
    log("[how to read] A high share of shared compounds means the two estimates")
    log("              are correlated: only the label (hepatotoxicity against")
    log("              cardiotoxicity) differs, while structure, approval year and")
    log("              time-split membership coincide. The n of the exclusive")
    log("              held-out compounds is the sample size available for an")
    log("              independent replication.")
    log("")
    log(f"saved: {RES/'compound_overlap.csv'}")
    (RES / "compound_overlap_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
