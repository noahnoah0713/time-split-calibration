"""
Remove compounds whose labels conflict.

What is filtered
----------------
After structure standardisation, duplicates are removed on the first 14
characters of the InChIKey. Those 14 characters drop stereochemistry and the
salt, so different products fold onto one row. Where the folded rows carry
different labels (y), keep="first" amounts to choosing the label by coin toss.

  e.g. VANCOMYCIN y=1  /  vancomycin hydrochloride y=0
       ACYCLOVIR  y=0  /  ACYCLOVIR SODIUM        y=1
       Ferric pyrophosphate citrate / Gallium citrate / Lithium citrate
       / Sodium citrate  -> all four fold onto the citrate ion (labels 1,0,1,0)

There is no way to know which label is right, so no member is chosen and the
whole group leaves the analysis. The rule is applied without looking at the
results: every conflicted group goes, whichever label would suit the paper.

Note: this filter does not decide what is correct; it leaves what is unknown
      unknown. The removed list goes in the supplement and the rule is stated
      as it stands in Methods.

Usage
-----
    python src/apply_label_conflict_filter.py

  Idempotent: running it again gives the same result, and it backs up once.
  Run it after apply_structure_filter.py.

Output
------
    data/processed/*_preconflict.csv          (backed up once)
    data/processed/dilirank2_with_year.csv    (edited in place)
    data/processed/dictrank_processed.csv     (edited in place)
    results/label_conflict_filter_log.txt
    results/label_conflict_groups.csv         every removed group
"""

import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rdkit import Chem, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")
# standardisation and conflict detection are imported from the analysis and audit scripts
from baseline import standardize  # noqa: E402
from check_labels import build_dictrank_prededup  # noqa: E402

log_lines = []


def log(m=""):
    print(m)
    log_lines.append(str(m))


def ikey14(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return Chem.MolToInchiKey(m)[:14] if m else None


def conflicted_keys(pre, name):
    """The ikey14 keys whose labels conflict before deduplication, with detail."""
    d = pre.dropna(subset=["y", "smiles_raw"]).copy()
    d["_std"] = d["smiles_raw"].apply(standardize)
    d = d.dropna(subset=["_std"])
    d["_k"] = d["_std"].apply(ikey14)
    d = d.dropna(subset=["_k"])
    g = d.groupby("_k")["y"].nunique()
    keys = set(g[g > 1].index)
    detail = d[d["_k"].isin(keys)][["CompoundName", "y", "_k"]].copy()
    detail.insert(0, "dataset", name)
    return keys, detail.sort_values(["_k", "CompoundName"])


def apply_to(path, keys, name):
    """Drop the rows of a processed CSV that belong to a conflicted key. Idempotent."""
    if not path.exists():
        log(f"[skipped] {name}: {path.name} missing")
        return 0
    backup = path.with_name(path.stem + "_preconflict.csv")
    df = pd.read_csv(path)
    if "ikey14" not in df.columns:
        log(f"[skipped] {name}: no ikey14 column")
        return 0

    drop = df[df["ikey14"].isin(keys)]
    if not len(drop):
        log(f"{name}: nothing to remove (already applied or not applicable) - {len(df)} rows kept")
        return 0

    if not backup.exists():
        df.to_csv(backup, index=False)
        log(f"{name}: original backed up -> {backup.name}")

    log(f"\n{name}   {len(df)} -> {len(df) - len(drop)}   ({len(drop)} removed)")
    held = drop[drop["approval_year"] >= 2010] if "approval_year" in drop else drop
    log(f"  train {len(drop)-len(held)}, held-out {len(held)}")
    cols = [c for c in ["CompoundName", "approval_year", "y", "ikey14"] if c in drop.columns]
    log(drop[cols].to_string(index=False))

    df[~df["ikey14"].isin(keys)].reset_index(drop=True).to_csv(path, index=False)
    return len(drop)


def main():
    log("label-conflict filter: remove groups that fold onto one structure with disagreeing labels")
    log("=" * 74)
    log("Rule: a conflicted group is removed in full; neither side is adopted.")
    log("      The rule is applied without looking at the results.")
    log()

    details, total = [], 0

    # ---------------------------------------------------------- DILIrank
    pre = PROC / "dilirank2_with_smiles.csv"
    if pre.exists():
        keys, det = conflicted_keys(pd.read_csv(pre), "DILIrank")
        log(f"DILIrank: {len(keys)} conflicted groups")
        details.append(det)
        total += apply_to(PROC / "dilirank2_with_year.csv", keys, "DILIrank")
    else:
        log(f"[skipped] DILIrank: {pre.name} missing")
    log()

    # ---------------------------------------------------------- DICTrank
    fr = build_dictrank_prededup()
    if fr is not None:
        keys, det = conflicted_keys(fr, "DICTrank")
        log(f"DICTrank: {len(keys)} conflicted groups")
        details.append(det)
        total += apply_to(PROC / "dictrank_processed.csv", keys, "DICTrank")
    else:
        log("[skipped] DICTrank: source data or SMILES cache missing")

    if details:
        pd.concat(details, ignore_index=True).to_csv(RES / "label_conflict_groups.csv", index=False)

    log()
    log("=" * 74)
    log(f"{total} removed in total")
    log()
    log("To undo this, copy *_preconflict.csv back over the original names.")
    if total:
        log("Every downstream analysis has to be re-run once this filter is applied.")
    log(f"full record of the removed groups: {RES/'label_conflict_groups.csv'}")
    log("  (for the supplement; state the rule as it stands in Methods)")

    (RES / "label_conflict_filter_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'label_conflict_filter_log.txt'}")


if __name__ == "__main__":
    main()
