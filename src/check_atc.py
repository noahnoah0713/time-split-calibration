"""
Audit the ATC assignments - is the KEGG name matching trustworthy?

Background
----------
The stratification by ATC class, and above all the claim that performance
collapses in the antineoplastic L class, rests entirely on the chain
compound name -> KEGG -> ATC. So far that matching has been checked by eye
on five known answers. Codes were attached to 778 of 796 compounds, and
whether they are right has never been looked at.

What this script checks
-----------------------
  [1] the distribution of matching methods
      lookup() in atc_kegg.py tries only two things:
        (a) the fully normalised name is a KEGG key    -> a strong match
        (b) the name with the salt stripped is a key   -> a weaker match
      There is no fuzzy matching, so the risk of landing on the wrong drug
      is low, but the (b)-only matches are worth counting separately.

  [2] cross-checking the two datasets
      Where the same molecule (by the first 14 characters of the InChIKey)
      appears in both datasets, the two names should still give the same
      ATC. A disagreement is a matching error. Since the names are written
      differently, this is a real test.

  [3] the unassigned list
      Compounds with no code. They drop out of the stratification entirely,
      so the list is recorded.

  [4] a list for human review (results/atc_review_L.csv)
      Every L (antineoplastic and immune) assignment, which is what the
      paper's subgroup claim rests on. There are a few dozen, so five
      minutes by eye settles them. This is the real output of the script,
      because there is no automatic way to tell right from wrong.

What this script cannot check (know this)
-----------------------------------------
  - Where KEGG gives one drug several ATC codes, atc_kegg.py keeps only the
    alphabetically first, sorted(...)[0]. A drug with both D and L is
    recorded as D. The cache holds only the code that was kept, so this
    cannot be traced back here.
  - Building the KEGG name keys collapsed collisions with
    drop_duplicates("key"). Where two different drugs normalise to one key,
    the first wins. This too cannot be recovered from the cache.
  Both would need rest.kegg.jp fetched again, and that host is blocked on
  the current network (403). To check them, add rest.kegg.jp to the
  allowlist, delete data/processed/kegg_atc_map.csv and re-run atc_kegg.py.
  Until then, do not use the L-class result in the paper as anything more
  than hypothesis-generating.

Usage
-----
    python src/check_atc.py

Output
------
    results/atc_audit.csv        matching method and assigned code per compound
    results/atc_review_L.csv     every L assignment (for human review)
    results/atc_audit_summary.txt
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
# the matching rules are imported from the analysis script, not reimplemented
from atc_kegg import ATC_NAMES, norm, strip_salt  # noqa: E402

DATASETS = [
    ("DILIrank", PROC / "dilirank2_with_year.csv"),
    ("DICTrank", PROC / "dictrank_processed.csv"),
]

log_lines = []


def log(m=""):
    print(m)
    log_lines.append(str(m))


def classify(name, kmap):
    """Return (atc, matching method, the key that matched)."""
    n, s = norm(name), strip_salt(name)
    if n in kmap:
        return kmap[n], "exact", n
    if s in kmap:
        return kmap[s], "salt_stripped", s
    return None, "unmatched", ""


def main():
    cache = PROC / "kegg_atc_map.csv"
    if not cache.exists():
        raise SystemExit(f"[stop] {cache} does not exist. " f"Run python src/atc_kegg.py first.")
    m = pd.read_csv(cache)
    kmap = dict(zip(m["key"], m["atc"]))

    log("ATC assignment audit")
    log("=" * 74)
    log(f"{len(kmap):,} KEGG name keys (cache: {cache.name})")
    log()

    rows = []
    for name, path in DATASETS:
        if not path.exists():
            log(f"[skipped] {name}: {path} missing")
            continue
        df = pd.read_csv(path).dropna(subset=["y", "smiles", "approval_year"])
        for r in df.itertuples():
            cmp_ = str(getattr(r, "CompoundName"))
            atc, how, key = classify(cmp_, kmap)
            rows.append(
                {
                    "dataset": name,
                    "compound": cmp_,
                    "ikey14": getattr(r, "ikey14", None),
                    "atc": atc,
                    "atc1": atc[0] if atc else None,
                    "atc1_name": ATC_NAMES.get(atc[0], "") if atc else "",
                    "match_type": how,
                    "matched_key": key,
                    "norm_name": norm(cmp_),
                    "salt_stripped": strip_salt(cmp_),
                    "approval_year": int(getattr(r, "approval_year")),
                    "y": int(getattr(r, "y")),
                }
            )

    if not rows:
        raise SystemExit("[stop] there is no dataset to audit.")
    a = pd.DataFrame(rows)

    # ------------------------------------------------ [1] matching method
    log("[1] distribution of matching methods")
    for ds, g in a.groupby("dataset"):
        n = len(g)
        vc = g["match_type"].value_counts()
        log(f"    {ds}  (n={n})")
        for k in ("exact", "salt_stripped", "unmatched"):
            v = int(vc.get(k, 0))
            log(f"      {k:14s} {v:4d}  ({v/n:5.1%})")
    log()
    log("    exact         = the fully normalised name matches a KEGG key. The safest.")
    log("    salt_stripped = matches only once the salt is stripped. Usually fine, but")
    log("                    an error if what was stripped was part of the active moiety.")
    log()

    # ------------------------------------------------ [2] cross-check
    log("[2] do the molecules present in both datasets get the same ATC?")
    log("    (the same molecule written two ways should still give the same code)")
    have = a[a["ikey14"].notna() & a["atc"].notna()]
    piv = have.pivot_table(index="ikey14", columns="dataset", values="atc", aggfunc="first")
    n_conflict = 0
    if {"DILIrank", "DICTrank"} <= set(piv.columns):
        both = piv.dropna()
        same = both["DILIrank"] == both["DICTrank"]
        same1 = both["DILIrank"].str[0] == both["DICTrank"].str[0]
        n_conflict = int((~same1).sum())
        log(f"    molecules in both with a code on each side: {len(both)}")
        log(f"      full code agrees   : {int(same.sum())}")
        log(f"      level 1 agrees     : {int(same1.sum())}")
        log(f"      level 1 disagrees  : {n_conflict}")
        if n_conflict:
            bad = both[~same1].copy()
            nm = have.drop_duplicates(["ikey14", "dataset"]).pivot_table(
                index="ikey14", columns="dataset", values="compound", aggfunc="first"
            )
            bad = bad.join(nm, rsuffix="_name")
            log(
                "      !! these molecules were given different level-1 classes by the two datasets:"
            )
            log(bad.head(30).to_string())
    else:
        log("    only one dataset has it, so no cross-check is possible")
    log()

    # ------------------------------------------------ [3] unassigned
    log("[3] compounds with no ATC (excluded from the stratification)")
    for ds, g in a.groupby("dataset"):
        un = g[g["match_type"] == "unmatched"]
        log(f"    {ds}: {len(un)}")
        if len(un):
            log("      " + ", ".join(un["compound"].head(30).tolist()))
    log()

    # ------------------------------------------------ [4] the L review list
    log("[4] L (antineoplastic and immune) assignments - the list for human review")
    L = a[a["atc1"] == "L"].copy()
    log(f"    {len(L)} in total")
    for ds, g in L.groupby("dataset"):
        held = g[g["approval_year"] >= 2010]
        log(f"    {ds}: {len(g)} ({len(held)} of them held out)")
        log(
            "      matching methods: "
            + ", ".join(f"{k} {v}" for k, v in g["match_type"].value_counts().items())
        )
    L.sort_values(["dataset", "compound"]).to_csv(RES / "atc_review_L.csv", index=False)
    log()
    log("    -> open results/atc_review_L.csv and check line by line whether each")
    log("       really is an antineoplastic. There is no automatic way.")
    log("       The held-out entries (approved from 2010) matter most: the paper's")
    log("       L-class claim rests on that sample.")
    log()

    a.to_csv(RES / "atc_audit.csv", index=False)

    # ------------------------------------------------ verdict
    log("=" * 74)
    log("verdict")
    log("=" * 74)
    n_un = int((a["match_type"] == "unmatched").sum())
    n_salt = int((a["match_type"] == "salt_stripped").sum())
    log(
        f"  {n_un} unassigned | {n_salt} matched after stripping a salt | "
        f"{n_conflict} level-1 disagreements between datasets"
    )
    log()
    if n_conflict == 0:
        log("  Every molecule written two ways received the same level-1 class,")
        log("  so the matching is not sensitive to how the name is written.")
    else:
        log("  !! There are level-1 disagreements. Check the table above and fix them.")
    log()
    log("  What could not be checked (the limits of this script):")
    log("    - where KEGG gives a drug several ATC codes, only the alphabetically first is kept")
    log("    - where two KEGG name keys collide, the first drug wins")
    log("    Both need rest.kegg.jp fetched again, and it is blocked (403).")
    log("    Until then, describe the L-class result as hypothesis-generating only.")
    log(
        "    (L is not significant after the multiple-comparison correction either, so the conclusion is the same.)"
    )

    (RES / "atc_audit_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'atc_audit.csv'}")
    log(f"      {RES/'atc_review_L.csv'}")
    log(f"      {RES/'atc_audit_summary.txt'}")


if __name__ == "__main__":
    main()
