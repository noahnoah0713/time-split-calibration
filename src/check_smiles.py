"""
Audit the name-to-structure matching of the SMILES.

Why this is needed:
    Structures are fetched from PubChem by querying the compound *name*. An
    ambiguous name or an overlapping synonym quietly brings back the wrong
    molecule. Nothing errors; the row simply becomes a different compound, so
    it never surfaces without a check of its own.

What is checked (all offline, no network):
    1) different drug names collapsing onto one structure
       deduplication then drops one of them silently.
    2) different drug names receiving the same PubChem CID
       the name queries resolved to one compound.
    3) structures disagreeing for compounds present in both datasets
    4) molecules that are very small after standardisation (ions, solvents,
       bare elements)
    5) standardisation changing the parent molecule
       stripping a salt is expected, but a change with no salt in the name is
       suspicious.
    6) PubChem lookups that failed, or that returned no CID

Usage:
    python src/check_smiles.py

Output:
    results/smiles_audit.csv
    results/smiles_audit_summary.txt
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

MIN_MW = 100  # report anything lighter than this
MIN_HEAVY = 6  # report anything with fewer heavy atoms than this

SALT_TOKENS = {
    "hydrochloride",
    "hcl",
    "sulfate",
    "sulphate",
    "sodium",
    "potassium",
    "calcium",
    "magnesium",
    "maleate",
    "tartrate",
    "citrate",
    "acetate",
    "mesylate",
    "besylate",
    "tosylate",
    "fumarate",
    "succinate",
    "phosphate",
    "nitrate",
    "bromide",
    "chloride",
    "iodide",
    "oxalate",
    "malate",
    "lactate",
    "gluconate",
    "stearate",
    "palmitate",
    "carbonate",
    "bitartrate",
    "dihydrochloride",
    "hydrobromide",
    "monohydrate",
    "dihydrate",
    "trihydrate",
    "anhydrous",
    "hemihydrate",
    "pamoate",
    "napsylate",
    "embonate",
    "disodium",
    "dipotassium",
    "hyclate",
    "dimaleate",
    "hemifumarate",
    "camsylate",
    "besilate",
    "salt",
    "hydrate",
    "meglumine",
    "trometamol",
    "tromethamine",
    "benzoate",
    "pidolate",
    "camphorsulfonate",
    "edisylate",
    "xinafoate",
    "valerate",
    "propionate",
}

log_lines = []


def log(m=""):
    print(m)
    log_lines.append(str(m))


def norm(s):
    if not isinstance(s, str):
        return ""
    s = s.lower().strip()
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def has_salt_token(name):
    return any(t in norm(name).split() for t in SALT_TOKENS)


def skeleton(smiles):
    """The first 14 characters of the InChIKey (skeleton hash), or None."""
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def main():
    log("SMILES name-to-structure audit")
    log("=" * 74)

    cache_f = PROC / "smiles_cache.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    n_null = sum(1 for v in cache.values() if not v)
    log(
        f"{n_null:,} of the {len(cache):,} cached PubChem lookups failed "
        f"({n_null/max(len(cache),1):.1%})"
    )
    log("")

    datasets = [
        ("DILIrank", PROC / "dilirank2_with_year.csv"),
        ("DICTrank", PROC / "dictrank_processed.csv"),
    ]

    rows = []
    per_ds = {}
    for ds, path in datasets:
        if not path.exists():
            log(f"{ds}: {path.name} missing - skipped")
            continue
        df = pd.read_csv(path)
        df = df.dropna(subset=["smiles"]).copy()
        recs = []
        for _, r in df.iterrows():
            nm = str(r["CompoundName"])
            std = r["smiles"]
            m = Chem.MolFromSmiles(std) if isinstance(std, str) else None
            c = cache.get(nm) or {}
            raw = c.get("smiles_raw")
            recs.append(
                {
                    "dataset": ds,
                    "compound": nm,
                    "pubchem_cid": c.get("pubchem_cid"),
                    "mw_std": Descriptors.MolWt(m) if m else None,
                    "heavy_std": m.GetNumHeavyAtoms() if m else None,
                    "skel_std": skeleton(std),
                    "skel_raw": skeleton(raw) if raw else None,
                    "salt_in_name": has_salt_token(nm),
                    "smiles_std": std,
                }
            )
        d = pd.DataFrame(recs)
        per_ds[ds] = d
        rows.extend(recs)

        log("=" * 74)
        log(f"{ds}   ({len(d)} with a structure)")
        log("=" * 74)

        # 1) different names -> one structure
        g = defaultdict(set)
        for _, r in d.iterrows():
            if r["skel_std"]:
                g[r["skel_std"]].add(r["compound"])
        dup = {k: v for k, v in g.items() if len(v) > 1}
        log(f"\n[1] different names collapsing onto one structure: {len(dup)}")
        if dup:
            log("    (deduplication keeps one row per group)")
            for k, v in list(dup.items())[:25]:
                log(f"    {k}  <-  {sorted(v)}")

        # 2) different names -> one CID
        gc = defaultdict(set)
        for _, r in d.iterrows():
            if pd.notna(r["pubchem_cid"]):
                gc[int(r["pubchem_cid"])].add(r["compound"])
        dupc = {k: v for k, v in gc.items() if len(v) > 1}
        log(f"\n[2] different names receiving the same PubChem CID: {len(dupc)}")
        for k, v in list(dupc.items())[:25]:
            log(f"    CID {k}  <-  {sorted(v)}")

        # 4) molecules that are too small
        small = d[(d.mw_std.notna()) & ((d.mw_std < MIN_MW) | (d.heavy_std < MIN_HEAVY))]
        log(
            f"\n[4] below {MIN_MW} molecular weight or {MIN_HEAVY} heavy atoms after standardisation: "
            f"{len(small)}"
        )
        if len(small):
            log(
                small[["compound", "mw_std", "heavy_std", "smiles_std"]]
                .sort_values("mw_std")
                .to_string(index=False)
            )

        # 5) standardisation changed the parent but the name carries no salt
        chg = d[
            (d.skel_raw.notna())
            & (d.skel_std.notna())
            & (d.skel_raw != d.skel_std)
            & (~d.salt_in_name)
        ]
        log(f"\n[5] skeleton changed by standardisation with no salt in the name: {len(chg)}")
        if len(chg):
            log("    (normal for a salt or hydrate; otherwise the fragment choice may be wrong)")
            log(chg[["compound", "mw_std", "skel_raw", "skel_std"]].head(40).to_string(index=False))

        # 6) no CID
        nocid = d[d.pubchem_cid.isna()]
        log(f"\n[6] no PubChem CID: {len(nocid)}")
        if len(nocid) and len(nocid) <= 40:
            log(nocid[["compound"]].to_string(index=False))
        log("")

    # 3) cross-check the two datasets
    if len(per_ds) == 2:
        a, b = per_ds["DILIrank"].copy(), per_ds["DICTrank"].copy()
        a["k"] = a.compound.map(norm)
        b["k"] = b.compound.map(norm)
        m = (
            a[["k", "compound", "skel_std"]]
            .rename(columns={"compound": "name_dili", "skel_std": "skel_dili"})
            .merge(
                b[["k", "compound", "skel_std"]].rename(
                    columns={"compound": "name_dict", "skel_std": "skel_dict"}
                ),
                on="k",
            )
            .drop_duplicates("k")
        )
        bad = m[(m.skel_dili.notna()) & (m.skel_dict.notna()) & (m.skel_dili != m.skel_dict)]
        log("=" * 74)
        log(f"[3] structures of the {len(m)} names present in both datasets")
        log(f"    disagreeing: {len(bad)}")
        if len(bad):
            log(bad[["name_dili", "skel_dili", "skel_dict"]].to_string(index=False))

    out = pd.DataFrame(rows)
    out.to_csv(RES / "smiles_audit.csv", index=False)
    (RES / "smiles_audit_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log("")
    log(f"saved: {RES/'smiles_audit.csv'}")
    log(f"      {RES/'smiles_audit_summary.txt'}")


if __name__ == "__main__":
    main()
