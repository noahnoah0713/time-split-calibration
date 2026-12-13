"""
DILIrank 2.0 - performance stratified by ATC therapeutic class.

ATC codes are looked up in PubChem, then held-out performance (compounds
approved from 2010) is broken down by therapeutic class. A structure-based
auxiliary stratification (kinase inhibitors and the like) runs alongside it,
in case the ATC match rate is low.

Usage:
    python src/atc_analysis.py

Outputs:
    data/processed/atc_cache.json
    results/atc_stratified.csv
    results/atc_summary.txt
"""

import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

CACHE = PROC / "atc_cache.json"
SEED, CUTOFF = 42, 2010
SLEEP = 0.25

ATC_NAMES = {
    "A": "Alimentary and metabolism",
    "B": "Blood",
    "C": "Cardiovascular",
    "D": "Dermatologicals",
    "G": "Genito-urinary and sex hormones",
    "H": "Systemic hormones",
    "J": "Anti-infectives",
    "L": "Antineoplastic and immune",
    "M": "Musculo-skeletal",
    "N": "Nervous system",
    "P": "Antiparasitics",
    "R": "Respiratory",
    "S": "Sensory organs",
    "V": "Various",
}

log_lines = []


def log(m=""):
    print(m)
    log_lines.append(str(m))


# ------------------------------------------------------------- ATC lookup
def fetch_atc(name: str):
    """PubChem compound name -> list of ATC codes."""
    try:
        u = (
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            f"{requests.utils.quote(name)}/cids/JSON"
        )
        r = requests.get(u, timeout=20)
        if r.status_code != 200:
            return []
        cid = r.json()["IdentifierList"]["CID"][0]

        u2 = (
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/"
            f"{cid}/JSON?heading=ATC+Code"
        )
        r2 = requests.get(u2, timeout=25)
        if r2.status_code != 200:
            return []
        codes = re.findall(r"\b([A-V]\d{2}[A-Z]{2}\d{2})\b", r2.text)
        return sorted(set(codes))
    except Exception:
        return []


def load_atc(names):
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [n for n in dict.fromkeys(names) if n not in cache]
    if todo:
        log(f"{len(todo)} compounds to look up (about {len(todo)*SLEEP*2/60:.0f} minutes)")
        for i, n in enumerate(todo, 1):
            cache[n] = fetch_atc(n)
            time.sleep(SLEEP)
            if i % 25 == 0 or i == len(todo):
                hit = sum(1 for v in cache.values() if v)
                log(f"  [{i}/{len(todo)}] {hit} found so far")
                CACHE.write_text(json.dumps(cache, ensure_ascii=False))
        CACHE.write_text(json.dumps(cache, ensure_ascii=False))
    return cache


# ------------------------------------------------------------- model
def featurize(smiles):
    fps, desc = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        fps.append(np.array(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048), dtype=np.int8))
        desc.append(
            [
                Descriptors.MolWt(m),
                Descriptors.MolLogP(m),
                Descriptors.TPSA(m),
                Descriptors.NumHDonors(m),
                Descriptors.NumHAcceptors(m),
                Descriptors.NumRotatableBonds(m),
            ]
        )
    return np.hstack([np.array(fps), np.array(desc)])


def make_model():
    return XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
    )


def main():
    df = pd.read_csv(PROC / "dilirank2_with_year.csv")
    df = df.dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    df = df.reset_index(drop=True)

    log("=" * 60)
    log("Performance stratified by ATC therapeutic class")
    log("=" * 60)

    cache = load_atc(df["CompoundName"].astype(str).tolist())
    df["atc"] = df["CompoundName"].astype(str).map(lambda n: cache.get(n, []))
    df["atc1"] = df["atc"].map(lambda c: c[0][0] if c else None)

    ok = df["atc1"].notna().sum()
    log(f"\nATC found: {ok}/{len(df)} ({ok/len(df):.1%})\n")

    # fit the model (temporal split)
    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    tr = df["approval_year"].values < CUTOFF
    te = ~tr
    m = make_model().fit(X[tr], y[tr])
    prob = m.predict_proba(X[te])[:, 1]

    test = df[te].copy()
    test["prob"] = prob
    overall = roc_auc_score(test["y"], test["prob"])
    log(f"held-out AUROC overall: {overall:.4f} (n={len(test)})\n")

    # -------------------------------------------------- by first-level ATC
    log("--- performance by first-level ATC (held out) ---")
    rows = []
    for code, grp in test.dropna(subset=["atc1"]).groupby("atc1"):
        if len(grp) < 10:
            continue
        pos = grp["y"].mean()
        auc = roc_auc_score(grp["y"], grp["prob"]) if grp["y"].nunique() == 2 else np.nan
        rows.append(
            {
                "atc": code,
                "name": ATC_NAMES.get(code, code),
                "n": len(grp),
                "pos_rate": pos,
                "auroc": auc,
                "delta": overall - auc if pd.notna(auc) else np.nan,
            }
        )
        log(
            f"  {code} {ATC_NAMES.get(code,''):12s} n={len(grp):3d} "
            f"positive {pos:5.0%}  AUROC "
            f"{f'{auc:.4f}' if pd.notna(auc) else '  N/A '}"
        )

    if rows:
        out = pd.DataFrame(rows).sort_values("auroc")
        out.to_csv(RES / "atc_stratified.csv", index=False)
        log("\n  weakest classes:")
        for _, r in out.head(3).iterrows():
            if pd.notna(r["auroc"]):
                log(
                    f"    {r['atc']} {r['name']}: {r['auroc']:.4f} "
                    f"({r['auroc']-overall:+.4f} against overall)"
                )

    # -------------------------------------------------- antineoplastics
    log("\n--- antineoplastics (L) against the rest ---")
    is_L = test["atc1"] == "L"
    for tag, mask in [("Antineoplastic (L)", is_L), ("the rest", test["atc1"].notna() & ~is_L)]:
        g = test[mask]
        if len(g) >= 10 and g["y"].nunique() == 2:
            log(
                f"  {tag:22s} n={len(g):3d} positive {g['y'].mean():5.0%} "
                f"AUROC {roc_auc_score(g['y'], g['prob']):.4f}"
            )
        else:
            log(f"  {tag:22s} n={len(g):3d} (too few)")

    # -------------------------------------------------- structure-based strata
    log("\n--- structure-based auxiliary stratification ---")

    def flags(s):
        mol = Chem.MolFromSmiles(s)
        return {
            "MW>500": Descriptors.MolWt(mol) > 500,
            "aromatic rings>=4": Chem.rdMolDescriptors.CalcNumAromaticRings(mol) >= 4,
            "N atoms>=6": sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "N") >= 6,
        }

    fl = pd.DataFrame([flags(s) for s in test["smiles"]], index=test.index)
    for col in fl.columns:
        for tag, mask in [(f"{col} true", fl[col]), (f"{col} false", ~fl[col])]:
            g = test[mask]
            if len(g) >= 20 and g["y"].nunique() == 2:
                log(f"  {tag:16s} n={len(g):3d} " f"AUROC {roc_auc_score(g['y'], g['prob']):.4f}")

    (RES / "atc_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'atc_stratified.csv'}, {RES/'atc_summary.txt'}")


if __name__ == "__main__":
    main()
