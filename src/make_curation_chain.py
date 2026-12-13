# -*- coding: utf-8 -*-
"""Collect the exclusion path from the source data to the analysis set from the
result files and write it as a CSV.

Why this script exists - so the numbers of the exclusion path are not copied
into the figure by hand. Each stage's count comes from exactly one of two
places.

  (a) results/label_audit_summary.txt - the audit file built by reading the
      source spreadsheet again. The distinct key count, the concern
      exclusions, the number eligible for binarisation, the total lost in
      later stages and the analysis set size are all there, and
      src/verify9.py checks those values against the document.
  (b) the row counts of the per-stage snapshots kept in data/processed/.

The two lines check each other. If the per-stage losses do not sum to the
'lost in later stages' total of (a), the script stops.

The two pipelines run in a different order. DILIrank applied the structure,
duplicate and label filters first and matched the approval year last, while
DICTrank matched the approval year right after deduplication. The figure
follows each one's own order - forcing them into one line would stop being
what happened. DICTrank kept no snapshot of the structure and duplicate
stages, so that stretch is drawn as a single step.
"""

import io
import os
import re
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(RES, "curation_chain.csv")


def rows(name):
    return len(pd.read_csv(os.path.join(PROC, name)))


def audit():
    """Read the two ends and the total from label_audit_summary.txt."""
    t = io.open(os.path.join(RES, "label_audit_summary.txt"), encoding="utf-8").read()
    blocks = t.split("DILIrank")[1].split("DICTrank")
    out = {}
    for ds, b in (("DILIrank", blocks[0]), ("DICTrank", blocks[1])):
        m = re.search(
            r"distinct keys (\d+) rows\s*\n\s*- removed by concern \(ambiguous and the like\) (\d+) rows",
            b,
        )
        assert m, ds
        uniq, amb = int(m.group(1)), int(m.group(2))
        m2 = re.search(r"= eligible for binarisation (\d+) rows", b)
        m3 = re.search(r"- lost in later stages (\d+) rows", b)
        m4 = re.search(r"= analysis set (\d+) rows", b)
        assert m2 and m3 and m4, ds
        out[ds] = dict(
            uniq=uniq,
            amb=amb,
            labelled=int(m2.group(1)),
            later=int(m3.group(1)),
            final=int(m4.group(1)),
        )
        assert out[ds]["uniq"] - amb == out[ds]["labelled"], ds
        assert out[ds]["labelled"] - out[ds]["later"] == out[ds]["final"], ds
    return out


def main():
    a = audit()

    # ---- DILIrank: a snapshot survives for every stage
    wsm = pd.read_csv(os.path.join(PROC, "dilirank2_with_smiles.csv"))
    lab = wsm.dropna(subset=["y"])
    assert len(lab) == a["DILIrank"]["labelled"], (len(lab), a["DILIrank"]["labelled"])
    n_struct = int(lab["smiles_raw"].notna().sum())
    n_dedup = rows("dilirank2_clean.csv")
    n_carbon = rows("dilirank2_with_year_preconflict.csv")
    n_conf = rows("dilirank2_with_year.csv")
    wy = pd.read_csv(os.path.join(PROC, "dilirank2_with_year.csv"))
    n_year = int(pd.to_numeric(wy["approval_year"], errors="coerce").notna().sum())

    dili = [
        ("unique records in the source file", a["DILIrank"]["uniq"], "", "label_audit_summary.txt"),
        (
            "labelled, ambiguous concern excluded",
            a["DILIrank"]["labelled"],
            "ambiguous concern",
            "label_audit_summary.txt",
        ),
        ("structure obtained", n_struct, "no structure found", "dilirank2_with_smiles.csv"),
        ("distinct skeletons", n_dedup, "duplicate skeleton", "dilirank2_clean.csv"),
        (
            "carbon-containing",
            n_carbon,
            "no carbon after standardisation",
            "dilirank2_with_year_preconflict.csv",
        ),
        (
            "labels agree within a skeleton",
            n_conf,
            "conflicting labels in a group",
            "dilirank2_with_year.csv",
        ),
        (
            "analysis set",
            n_year,
            "no matched approval year",
            "dilirank2_with_year.csv (approval_year)",
        ),
    ]

    # ---- DICTrank: no snapshot of the structure and duplicate stages. Everything up to the approval year is one step.
    d_year = rows("dictrank_processed_prefilter.csv")
    d_carbon = rows("dictrank_processed_preconflict.csv")
    d_final = rows("dictrank_processed.csv")
    dict_ = [
        ("unique records in the source file", a["DICTrank"]["uniq"], "", "label_audit_summary.txt"),
        (
            "labelled, ambiguous concern excluded",
            a["DICTrank"]["labelled"],
            "ambiguous concern",
            "label_audit_summary.txt",
        ),
        (
            "structure obtained, skeletons distinct, approval year matched",
            d_year,
            "no structure, duplicate skeleton, or no matched approval year",
            "dictrank_processed_prefilter.csv",
        ),
        (
            "carbon-containing",
            d_carbon,
            "no carbon after standardisation",
            "dictrank_processed_preconflict.csv",
        ),
        ("analysis set", d_final, "conflicting labels in a group", "dictrank_processed.csv"),
    ]

    recs = []
    for ds, steps in (("DILIrank", dili), ("DICTrank", dict_)):
        prev = None
        removed_after_label = 0
        for i, (step, n, why, src) in enumerate(steps):
            rm = 0 if prev is None else prev - n
            assert rm >= 0, (ds, step, prev, n)
            if i >= 1:
                removed_after_label += rm if i >= 2 else 0
            recs.append(
                dict(dataset=ds, order=i + 1, step=step, n=n, removed=rm, reason=why, source=src)
            )
            prev = n
        # check 1: the last row is the analysis set
        assert prev == a[ds]["final"], (ds, prev, a[ds]["final"])
        # check 2: the losses after binarisation sum to the total in the audit file
        assert removed_after_label == a[ds]["later"], (ds, removed_after_label, a[ds]["later"])

    df = pd.DataFrame(recs)
    df.to_csv(OUT, index=False)
    print("saved: results/curation_chain.csv")
    for ds in ("DILIrank", "DICTrank"):
        g = df[df.dataset == ds]
        print("  %-9s %s" % (ds, " -> ".join(str(x) for x in g.n.tolist())))
        print(
            "            losses after binarisation sum to %d (audit file %d) - they agree"
            % (int(g.removed[1:].sum()) - int(g.removed.iloc[1]), a[ds]["later"])
        )


# ---------------------------------------------------------------- reproduction check
# `python src/make_curation_chain.py --recheck`
#
# What this looks at - the DICTrank curation is run again from the source data
# and the SMILES cache with the current code, and **the set of compounds it
# produces is compared with the stored analysis set**. The verdict is the set, not the intermediate counts.
#
# Why not the intermediate counts - checked 2026-10-26:
# dictrank_pipeline.standardize returns None when no fragment holds carbon.
# When the stored file was built, that rule was a separate filter further
# down (which is why structure_filter_log.txt says "0 removed, already
#
#   then   1,087 -> 968 (duplicates) -> 953 (year) -> 932 (carbon) -> 919 (label conflict)
#   now    1,087 -> 1,057 (carbon removed in standardisation) -> 945 (duplicates)
#                 -> 932 (year) -> 919 (label conflict)
#
# Both paths pass through 932 and end at 919, with the same compounds left.
# So the 1,087 and 968 in Methods are the counts of the path taken then, and
# the results do not change. This check keeps confirming that.
#
# It takes a few minutes (it reads the Drugs@FDA bulk files) and is left out of routine re-runs.
def recheck():
    import json

    import rdkit
    from rdkit import Chem, RDLogger

    sp = os.path.join(ROOT, "src")
    if sp not in sys.path:
        sys.path.insert(0, sp)
    from dictrank_pipeline import load_fda_years, map_year, standardize

    RDLogger.DisableLog("rdApp.*")

    d = pd.read_excel(
        os.path.join(ROOT, "data", "raw", "dictrank_dataset_508.xlsx"), sheet_name="Table S1"
    )
    d.columns = [c.strip() for c in d.columns]
    d = d.rename(columns={"Active Ingredient(s)": "CompoundName", "DICT _ Concern": "concern"})
    n_raw = len(d)
    d["y"] = d["concern"].astype(str).str.lower().str.strip().map({"most": 1, "less": 1, "no": 0})
    d = d.dropna(subset=["y", "CompoundName"]).copy()
    n_lab = len(d)

    cache = json.load(io.open(os.path.join(PROC, "smiles_cache.json"), encoding="utf-8"))
    d["smiles_raw"] = [
        (cache.get(str(n).strip()) or {}).get("smiles_raw") for n in d["CompoundName"]
    ]
    d = d.dropna(subset=["smiles_raw"])
    n_smi = len(d)

    d["smiles"] = d["smiles_raw"].apply(standardize)
    d = d.dropna(subset=["smiles"])
    n_std = len(d)

    d["ikey14"] = d["smiles"].apply(lambda x: Chem.MolToInchiKey(Chem.MolFromSmiles(x))[:14])
    pre = d.copy()
    d = d.drop_duplicates("ikey14").reset_index(drop=True)
    n_ded = len(d)

    mf, ms, mfw = load_fda_years()
    d["approval_year"] = d["CompoundName"].astype(str).apply(lambda n: map_year(n, mf, ms, mfw))
    d = d.dropna(subset=["approval_year"])
    n_year = len(d)

    grp = pre.groupby("ikey14")["y"].nunique()
    bad = set(grp[grp > 1].index)
    fresh = d[~d["ikey14"].isin(bad)]

    cur = pd.read_csv(os.path.join(PROC, "dictrank_processed.csv"))
    a = set(fresh["ikey14"].astype(str))
    b = set(cur["ikey14"].astype(str))
    same = a == b

    L = []
    w = L.append
    w(
        "DICTrank curation reproduction check - re-run from the source and compared with the analysis set"
    )
    w("=" * 70)
    w(
        "environment: RDKit %s / pandas %s / Python %s"
        % (rdkit.__version__, pd.__version__, sys.version.split()[0])
    )
    w("")
    w("  source rows                   %5d" % n_raw)
    w("  after binarisation            %5d" % n_lab)
    w("  SMILES found (cache hit)      %5d   (Methods: 1087)" % n_smi)
    w("  passed standardisation        %5d" % n_std)
    w("  deduplicated (14-char key)    %5d   (the path taken then: 968)" % n_ded)
    w("  approval year found           %5d" % n_year)
    w("  after removing conflicted keys %5d" % len(fresh))
    w("")
    w("  stored analysis set           %5d" % len(cur))
    w("  compounds in both             %5d" % len(a & b))
    w("  only in the reproduction      %5d" % len(a - b))
    w("  only in the stored set        %5d" % len(b - a))
    w("")
    if same:
        w("verdict: the sets of compounds are identical. Re-running from the source with")
        w("      the current code gives the same analysis set. The intermediate counts")
        w(
            "      differ because the carbon rule moved from a separate filter into standardisation, and that does not change the result."
        )
    else:
        w("verdict: the sets of compounds differ. This has to be settled before submission.")
    txt = "\n".join(L) + "\n"
    io.open(os.path.join(RES, "curation_chain_recheck.txt"), "w", encoding="utf-8").write(txt)
    print(txt)
    print("saved: results/curation_chain_recheck.txt")
    return 0 if same else 1


if __name__ == "__main__":
    if "--recheck" in sys.argv:
        sys.exit(recheck())
    else:
        main()
