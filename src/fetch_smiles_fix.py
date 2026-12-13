"""
SMILES lookup, corrected.

The earlier run left SMILES empty because it did not follow a change in the
PubChem response key: the request asks for IsomericSMILES but the response
comes back under SMILES.

The CIDs are already in the cache, so this fills the gap quickly by looking
them up in batches by CID. Only the entries with no CID are queried by name
again.

Usage:
    python src/fetch_smiles_fix.py

Output:
    data/processed/dilirank2_with_smiles.csv
    data/processed/smiles_failed.csv
"""

import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

IN_CSV = PROC / "dilirank2_normalized.csv"
CACHE = PROC / "smiles_cache.json"
OUT_CSV = PROC / "dilirank2_with_smiles.csv"
FAILED = PROC / "smiles_failed.csv"

BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
PROPS = "SMILES,ConnectivitySMILES,MolecularFormula,MolecularWeight,InChIKey"
BATCH = 100
SLEEP = 0.3


def pick_smiles(p: dict):
    """Handle both the new and the old key name."""
    for k in ("SMILES", "IsomericSMILES", "ConnectivitySMILES", "CanonicalSMILES"):
        if p.get(k):
            return p[k]
    return None


def fetch_by_cids(cids: list[int]) -> dict[int, dict]:
    """Look up a list of CIDs in one batch (POST)."""
    out = {}
    for i in range(0, len(cids), BATCH):
        chunk = cids[i : i + BATCH]
        try:
            r = requests.post(
                f"{BASE}/compound/cid/property/{PROPS}/JSON",
                data={"cid": ",".join(map(str, chunk))},
                timeout=60,
            )
            if r.status_code == 200:
                for p in r.json()["PropertyTable"]["Properties"]:
                    out[p["CID"]] = {
                        "smiles_raw": pick_smiles(p),
                        "formula": p.get("MolecularFormula"),
                        "mw": p.get("MolecularWeight"),
                        "inchikey": p.get("InChIKey"),
                    }
            else:
                print(f"  batch {i//BATCH + 1} failed: HTTP {r.status_code}")
        except requests.RequestException as e:
            print(f"  batch {i//BATCH + 1} error: {e}")
        print(f"  batch {i//BATCH + 1}/{(len(cids)-1)//BATCH + 1} done " f"({len(out)} so far)")
        time.sleep(SLEEP)
    return out


def fetch_by_name(name: str) -> dict | None:
    """Look one name up on its own."""
    url = f"{BASE}/compound/name/{requests.utils.quote(name)}" f"/property/{PROPS}/JSON"
    try:
        r = requests.get(url, timeout=20)
        if r.status_code == 200:
            p = r.json()["PropertyTable"]["Properties"][0]
            return {
                "pubchem_cid": p.get("CID"),
                "smiles_raw": pick_smiles(p),
                "formula": p.get("MolecularFormula"),
                "mw": p.get("MolecularWeight"),
                "inchikey": p.get("InChIKey"),
            }
    except requests.RequestException:
        pass
    return None


def main() -> None:
    df = pd.read_csv(IN_CSV)
    names = df["CompoundName"].astype(str).str.strip().tolist()

    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    print(f"cached entries: {len(cache)}")

    # 1) collect the CIDs from the cache
    name2cid = {n: v["pubchem_cid"] for n, v in cache.items() if v and v.get("pubchem_cid")}
    no_cid = [n for n in dict.fromkeys(names) if n not in name2cid]

    print(f"with a CID:     {len(name2cid)}")
    print(f"without a CID:  {len(no_cid)}\n")

    # 2) batch lookup by CID
    if name2cid:
        print("batch lookup by CID ...")
        cid_data = fetch_by_cids(sorted(set(name2cid.values())))
        for n, cid in name2cid.items():
            if cid in cid_data:
                cache[n] = {"pubchem_cid": cid, **cid_data[cid]}
        print()

    # 3) the ones with no CID go back through the name query
    if no_cid:
        print(f"querying by name again ... ({len(no_cid)})")
        for i, n in enumerate(no_cid, 1):
            res = fetch_by_name(n)
            if res:
                cache[n] = res
            time.sleep(SLEEP)
            if i % 25 == 0 or i == len(no_cid):
                print(f"  [{i}/{len(no_cid)}]")
        print()

    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1))

    # 4) merge
    for f in ["pubchem_cid", "smiles_raw", "formula", "mw", "inchikey"]:
        df[f] = [(cache.get(n) or {}).get(f) for n in names]

    df.to_csv(OUT_CSV, index=False)

    ok = df["smiles_raw"].notna().sum()
    print("=" * 55)
    print(f"SMILES found: {ok}/{len(df)}  ({ok/len(df):.1%})")
    print(f"saved: {OUT_CSV}")

    miss = df[df["smiles_raw"].isna()]
    if len(miss):
        cols = [c for c in ["LTKBID", "CompoundName", "label", "Comment"] if c in df.columns]
        miss[cols].to_csv(FAILED, index=False)
        print(f"\n{len(miss)} still missing -> {FAILED}")
        print("examples:")
        for n in miss["CompoundName"].head(20):
            print("   -", n)

    # for reference: the rows that will be binarised
    if "y" in df.columns:
        b = df.dropna(subset=["y"])
        bok = b["smiles_raw"].notna().sum()
        print(
            f"\n[note] of the {len(b)} with Ambiguous removed, {bok} have SMILES "
            f"({bok/len(b):.1%})"
        )


if __name__ == "__main__":
    main()
