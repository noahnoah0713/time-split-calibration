"""
DILIrank 2.0 compound names -> SMILES from PubChem.

Usage:
    python src/fetch_smiles.py

Input:   data/processed/dilirank2_normalized.csv
Outputs: data/processed/dilirank2_with_smiles.csv
         data/processed/smiles_cache.json   (written as it goes, so an
                                            interrupted run can resume)
         data/processed/smiles_failed.csv   (the lookups that failed, for
                                            checking by hand)

A second run skips whatever is already in the cache and carries on from there.
"""

import json
import time
from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]  # ~/research/dilirank
PROC = ROOT / "data" / "processed"

IN_CSV = PROC / "dilirank2_normalized.csv"
OUT_CSV = PROC / "dilirank2_with_smiles.csv"
CACHE = PROC / "smiles_cache.json"
FAILED = PROC / "smiles_failed.csv"

# ---------------------------------------------------------------- settings
BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
SLEEP = 0.25  # PubChem asks for no more than five requests a second
TIMEOUT = 20
RETRY = 2


def load_cache() -> dict:
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    return {}


def save_cache(cache: dict) -> None:
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1))


def query_pubchem(name: str) -> dict | None:
    """Look a compound name up in PubChem. A dict on success, None on failure."""
    url = (
        f"{BASE}/compound/name/{requests.utils.quote(name)}/property/"
        f"CanonicalSMILES,IsomericSMILES,MolecularFormula,MolecularWeight,"
        f"InChIKey/JSON"
    )
    for attempt in range(RETRY + 1):
        try:
            r = requests.get(url, timeout=TIMEOUT)
            if r.status_code == 200:
                props = r.json()["PropertyTable"]["Properties"][0]
                return {
                    "pubchem_cid": props.get("CID"),
                    "smiles_raw": props.get("IsomericSMILES") or props.get("CanonicalSMILES"),
                    "formula": props.get("MolecularFormula"),
                    "mw": props.get("MolecularWeight"),
                    "inchikey": props.get("InChIKey"),
                }
            if r.status_code == 404:
                return None  # the name is not there, so a retry gains nothing
            time.sleep(1.0)  # a transient error such as a 503
        except requests.RequestException:
            time.sleep(1.0)
    return None


def main() -> None:
    df = pd.read_csv(IN_CSV)
    names = df["CompoundName"].astype(str).str.strip().tolist()

    cache = load_cache()
    todo = [n for n in dict.fromkeys(names) if n not in cache]

    print(f"unique compounds:  {len(set(names))}")
    print(f"already cached:   {len(cache)}")
    print(f"to look up:       {len(todo)}")
    print(f"about {len(todo) * SLEEP / 60:.0f} minutes\n")

    for i, name in enumerate(todo, 1):
        cache[name] = query_pubchem(name)
        time.sleep(SLEEP)

        if i % 25 == 0 or i == len(todo):
            hit = sum(1 for v in cache.values() if v)
            print(f"  [{i}/{len(todo)}] {hit} found so far")
            save_cache(cache)

    save_cache(cache)

    # ------------------------------------------------------ merge the results
    fields = ["pubchem_cid", "smiles_raw", "formula", "mw", "inchikey"]
    for f in fields:
        df[f] = [(cache.get(n) or {}).get(f) for n in names]

    df.to_csv(OUT_CSV, index=False)

    ok = df["smiles_raw"].notna().sum()
    ng = len(df) - ok
    print(f"\n{'='*50}")
    print(f"found:  {ok}/{len(df)}  ({ok/len(df):.1%})")
    print(f"failed: {ng}")
    print(f"saved:  {OUT_CSV}")

    if ng:
        cols = ["LTKBID", "CompoundName", "label", "Comment"]
        cols = [c for c in cols if c in df.columns]
        df.loc[df["smiles_raw"].isna(), cols].to_csv(FAILED, index=False)
        print(f"failures written to: {FAILED}")
        print("\nexamples of names that failed:")
        for n in df.loc[df["smiles_raw"].isna(), "CompoundName"].head(15):
            print("   -", n)


if __name__ == "__main__":
    main()
