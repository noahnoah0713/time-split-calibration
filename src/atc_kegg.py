"""
Stratification by ATC therapeutic class and by structure (KEGG, both datasets).

The ATC entries in PubChem are often missing and the responses parse badly,
so KEGG is used instead. KEGG gives the whole drug-to-ATC mapping in two
requests:

  http://rest.kegg.jp/list/drug      : every drug ID and its names
  http://rest.kegg.jp/link/atc/drug  : drug -> ATC links

Usage:
    python src/atc_kegg.py

DILIrank and DICTrank are run through the same procedure. The DICTrank
stratified tests used to live inside dictrank_pipeline.py, and because that
script rebuilds the processed CSVs it was left off the re-run list after the
structure filter. So the DICTrank p-values alone were still pre-filter
values. Moving them here keeps both datasets at the same point in time.

Output:
    data/processed/kegg_atc_map.csv
    results/atc_stratified.csv
    results/atc_tests.csv      <- read by the multiple-comparison correction
    results/atc_summary.txt
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

SEED, CUTOFF = 42, 2010
N_BOOT = 2000
rng = np.random.default_rng(SEED)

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

SALT_WORDS = {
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
}

log_lines = []


def log(m=""):
    print(m)
    log_lines.append(str(m))


def norm(s) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower().strip()
    s = re.sub(r"\([^)]*\)", " ", s)  # strip (USP), (TN) and the like
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def strip_salt(s: str) -> str:
    t = norm(s).split()
    while len(t) > 1 and t[-1] in SALT_WORDS:
        t.pop()
    return " ".join(t)


# --------------------------------------------------------- bulk KEGG fetch
def build_kegg_map() -> dict:
    cache = PROC / "kegg_atc_map.csv"
    if cache.exists():
        m = pd.read_csv(cache)
        log(f"using the cached KEGG mapping: {len(m):,} rows")
        return dict(zip(m["key"], m["atc"]))

    log("fetching the drug-to-ATC mapping from KEGG ...")
    names = requests.get("http://rest.kegg.jp/list/drug", timeout=60).text
    links = requests.get("http://rest.kegg.jp/link/atc/drug", timeout=60).text

    # drug ID -> ATC codes
    d2a = {}
    for line in links.strip().split("\n"):
        if "\t" not in line:
            continue
        did, atc = line.split("\t")
        d2a.setdefault(did.replace("dr:", ""), []).append(atc.replace("atc:", ""))
    log(f"  drugs with an ATC code: {len(d2a):,}")

    # drug ID -> names
    rows = []
    for line in names.strip().split("\n"):
        if "\t" not in line:
            continue
        did, nm = line.split("\t", 1)
        did = did.replace("dr:", "")
        if did not in d2a:
            continue
        atc = sorted(d2a[did])[0]  # one representative code
        for piece in nm.split(";"):
            for key in {norm(piece), strip_salt(piece)}:
                if len(key) >= 4:
                    rows.append({"key": key, "atc": atc})

    m = pd.DataFrame(rows).drop_duplicates("key")
    m.to_csv(cache, index=False)
    log(f"  {len(m):,} name keys built -> {cache.name}")
    return dict(zip(m["key"], m["atc"]))


def lookup(name: str, kmap: dict):
    for k in (norm(name), strip_salt(name)):
        if k in kmap:
            return kmap[k]
    return None


# --------------------------------------------------------------- model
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


def boot_auc_diff(y1, p1, y2, p2):
    """Two-sided bootstrap p for the AUROC difference between two independent subgroups."""
    i1, i2 = np.arange(len(y1)), np.arange(len(y2))
    diffs = []
    for _ in range(N_BOOT):
        s1 = rng.choice(i1, len(i1), replace=True)
        s2 = rng.choice(i2, len(i2), replace=True)
        if len(np.unique(y1[s1])) < 2 or len(np.unique(y2[s2])) < 2:
            continue
        diffs.append(roc_auc_score(y1[s1], p1[s1]) - roc_auc_score(y2[s2], p2[s2]))
    if not diffs:
        return np.nan
    d = np.array(diffs)
    return 2 * min((d <= 0).mean(), (d >= 0).mean())


def fit_temporal(df):
    """Fit on the time split and return the held-out frame (with prob) and the overall AUROC."""
    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    tr = df["approval_year"].values < CUTOFF
    te = ~tr
    model = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(X[tr], y[tr])
    test = df[te].copy()
    test["prob"] = model.predict_proba(X[te])[:, 1]
    return test


def struct_feats(s):
    m = Chem.MolFromSmiles(s)
    return {
        "MW>500": Descriptors.MolWt(m) > 500,
        "aromatic rings>=4": rdMolDescriptors.CalcNumAromaticRings(m) >= 4,
        "N>=6": sum(1 for a in m.GetAtoms() if a.GetSymbol() == "N") >= 6,
        "logP>=3": Descriptors.MolLogP(m) >= 3,
    }


def analyse(name, df, kmap, rows_strat, rows_tests):
    """ATC and structural strata for one dataset. Test results are appended to rows_tests."""
    log("=" * 62)
    log(f"{name}  n={len(df)}")
    log("=" * 62)

    df = df.copy()
    df["atc"] = df["CompoundName"].astype(str).map(lambda n: lookup(n, kmap))
    df["atc1"] = df["atc"].str[0]
    ok = df["atc1"].notna().sum()
    log(f"  ATC found: {ok}/{len(df)} ({ok/len(df):.1%})")

    log(
        "  ATC level-1 distribution: "
        + ", ".join(f"{k}{v}" for k, v in df["atc1"].value_counts().items())
    )

    test = fit_temporal(df)
    overall = roc_auc_score(test["y"], test["prob"])
    log(
        f"  AUROC over the whole held-out set: {overall:.4f} (n={len(test)}, "
        f"{test['atc1'].notna().sum()} with an ATC code)"
    )

    # ---------------------------------------------------- by ATC class
    log("\n  --- performance by ATC level 1 (held-out, n>=10) ---")
    for code, g in test.dropna(subset=["atc1"]).groupby("atc1"):
        if len(g) < 10:
            continue
        auc = roc_auc_score(g["y"], g["prob"]) if g["y"].nunique() == 2 else np.nan
        rows_strat.append(
            {
                "dataset": name,
                "atc": code,
                "name": ATC_NAMES.get(code, code),
                "n": len(g),
                "pos_rate": g["y"].mean(),
                "auroc": auc,
            }
        )
        log(
            f"    {code} {ATC_NAMES.get(code,''):16s} n={len(g):3d} "
            f"positive {g['y'].mean():5.0%}  "
            f"AUROC {f'{auc:.4f}' if pd.notna(auc) else ' N/A  '}"
        )

    # ---------------------------------------------------- L against the rest
    log("\n  --- antineoplastic and immune (L) against the rest ---")
    sub = test.dropna(subset=["atc1"])
    L, oth = sub[sub.atc1 == "L"], sub[sub.atc1 != "L"]
    if len(L) >= 10 and L["y"].nunique() == 2 and oth["y"].nunique() == 2:
        aL = roc_auc_score(L["y"], L["prob"])
        a_oth = roc_auc_score(oth["y"], oth["prob"])
        p = boot_auc_diff(L["y"].values, L["prob"].values, oth["y"].values, oth["prob"].values)
        log(f"    L        n={len(L):3d} positive {L['y'].mean():5.0%} AUROC {aL:.4f}")
        log(f"    the rest n={len(oth):3d} positive {oth['y'].mean():5.0%} AUROC {a_oth:.4f}")
        log(
            f"    difference {aL-a_oth:+.4f}, bootstrap p = {p:.4f}"
            f"  {'*significant*' if p < 0.05 else '(not significant)'}"
        )
        rows_tests.append(
            {
                "dataset": name,
                "family": "3_exploratory_subgroup",
                "test": "ATC L (antineoplastic) vs the rest",
                "n_a": len(L),
                "n_b": len(oth),
                "auroc_a": aL,
                "auroc_b": a_oth,
                "diff": aL - a_oth,
                "p": p,
            }
        )
    else:
        log(f"    L n={len(L)} - too few to test")

    # ---------------------------------------------------- by structure
    log("\n  --- structural strata (bootstrap test) ---")
    F = pd.DataFrame([struct_feats(s) for s in test["smiles"]], index=test.index)
    for col in F.columns:
        a, b = test[F[col]], test[~F[col]]
        if not (len(a) >= 20 and len(b) >= 20 and a["y"].nunique() == 2 and b["y"].nunique() == 2):
            log(f"    {col:10s} too few to test " f"(true n={len(a)}, false n={len(b)})")
            continue
        aa = roc_auc_score(a["y"], a["prob"])
        ab = roc_auc_score(b["y"], b["prob"])
        p = boot_auc_diff(a["y"].values, a["prob"].values, b["y"].values, b["prob"].values)
        log(
            f"    {col:10s} true n={len(a):3d} AUROC {aa:.4f} | "
            f"false n={len(b):3d} AUROC {ab:.4f} | "
            f"difference {aa-ab:+.4f}, p={p:.4f} {'*' if p < 0.05 else ''}"
        )
        rows_tests.append(
            {
                "dataset": name,
                "family": "3_exploratory_subgroup",
                "test": f"structure: {col}",
                "n_a": len(a),
                "n_b": len(b),
                "auroc_a": aa,
                "auroc_b": ab,
                "diff": aa - ab,
                "p": p,
            }
        )
    log()


def load(path):
    df = pd.read_csv(path).dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    return df.reset_index(drop=True)


def main():
    log("=" * 62)
    log("ATC and structural stratification (KEGG)")
    log("=" * 62)

    kmap = build_kegg_map()

    # check the mapping against known answers
    log("\n[mapping check]")
    for nm, exp in [
        ("Abemaciclib", "L"),
        ("Abiraterone acetate", "L"),
        ("Atorvastatin calcium", "C"),
        ("Acetaminophen", "N"),
        ("Amoxicillin", "J"),
    ]:
        got = lookup(nm, kmap)
        mark = "OK" if got and got[0] == exp else "  "
        log(f"  {mark} {nm:24s} expected {exp} / got {got}")
    log()

    rows_strat, rows_tests = [], []
    for name, path in [
        ("DILIrank", PROC / "dilirank2_with_year.csv"),
        ("DICTrank", PROC / "dictrank_processed.csv"),
    ]:
        if not path.exists():
            log(f"[skipped] {name}: {path} missing")
            continue
        analyse(name, load(path), kmap, rows_strat, rows_tests)

    if rows_strat:
        pd.DataFrame(rows_strat).sort_values(["dataset", "auroc"]).to_csv(
            RES / "atc_stratified.csv", index=False
        )
    if rows_tests:
        pd.DataFrame(rows_tests).to_csv(RES / "atc_tests.csv", index=False)

    log("=" * 62)
    log("Note: every test here is post-hoc. These p-values are uncorrected, so do not")
    log("      quote them on their own. The corrected values come from")
    log("      python src/multiple_comparison_correction.py.")

    (RES / "atc_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'atc_stratified.csv'}")
    log(f"      {RES/'atc_tests.csv'}")
    log(f"      {RES/'atc_summary.txt'}")


if __name__ == "__main__":
    main()
