"""
Apply the structure filter: drop compounds with no carbon after standardisation.

Why this is needed:
    The standardiser keeps the largest fragment that contains carbon. Where no
    fragment contains any, it simply keeps the largest one. Inorganics, metal
    complexes and radiodiagnostics take that branch, which produces:

        Ferumoxytol          -> [O-2]
        Arsenic trioxide     -> [O-2]
        Sodium nitroprusside -> [C-]#N
        Cisplatin            -> [Cl][Pt][Cl]
        Sterile water        -> O

    A Morgan fingerprint is a hash of atom environments. It is defined for
    these structures but means nothing. Removing such compounds from the
    applicability domain of a QSAR model is standard practice.

What it does:
    Removes every row of the two processed CSVs whose standardised structure
    holds no carbon atom. The originals are backed up once as *_prefilter.csv.

    A small molecule with carbon is kept: hydroxyurea (76), DMSO (78) and
    ethanol (46) have thin fingerprints but correct structures. Cutting by
    size would throw away real toxic drugs for no reason.

    Re-running on already filtered files is safe; nothing is removed.

Note:
    Re-running map_approval_year.py or dictrank_pipeline.py rebuilds the
    processed CSVs, so this script has to be run again after either of them.

Usage:
    python src/apply_structure_filter.py

Output:
    data/processed/*_prefilter.csv   (backed up once)
    results/structure_filter_log.txt
"""

from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

CUTOFF = 2010
TARGETS = [("DILIrank", "dilirank2_with_year.csv"), ("DICTrank", "dictrank_processed.csv")]

log_lines = []


def log(m=""):
    print(m)
    log_lines.append(str(m))


def has_carbon(smi):
    """Does the standardised SMILES hold a carbon atom?"""
    if not isinstance(smi, str) or not smi:
        return False
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return False
    return any(a.GetSymbol() == "C" for a in m.GetAtoms())


def main():
    log("structure filter: dropping compounds with no carbon after standardisation")
    log("=" * 70)

    total_removed = 0
    for name, fn in TARGETS:
        path = PROC / fn
        if not path.exists():
            log(f"{name}: {fn} missing - skipped")
            continue

        backup = PROC / fn.replace(".csv", "_prefilter.csv")
        df = pd.read_csv(path)

        if not backup.exists():
            df.to_csv(backup, index=False)
            log(f"{name}: original backed up -> {backup.name}")
        else:
            log(f"{name}: a backup already exists ({backup.name}) - not overwritten")

        before = len(df)
        keep = df["smiles"].apply(has_carbon)
        removed = df[~keep].copy()
        df2 = df[keep].reset_index(drop=True)

        log("")
        log(f"{name}   {before} -> {len(df2)}   ({len(removed)} removed)")

        if len(removed):
            cols = [
                c for c in ["CompoundName", "approval_year", "y", "smiles"] if c in removed.columns
            ]
            r = removed[cols].copy()
            if "approval_year" in r.columns:
                r["group"] = [
                    "held-out" if pd.notna(v) and v >= CUTOFF else "train"
                    for v in r["approval_year"]
                ]
                n_ho = int((r["group"] == "held-out").sum())
                log(f"  train {len(r)-n_ho}, held-out {n_ho}")
            log(r.to_string(index=False))

        df2.to_csv(path, index=False)
        total_removed += len(removed)
        log("")

    log("=" * 70)
    log(f"{total_removed} removed in total")
    log("")
    log("To undo this, copy *_prefilter.csv back over the original names.")
    log("Every downstream analysis has to be re-run once this filter is applied.")

    (RES / "structure_filter_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'structure_filter_log.txt'}")


if __name__ == "__main__":
    main()
