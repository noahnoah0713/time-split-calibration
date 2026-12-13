"""
DICTrank (cardiotoxicity) - the time-split experiment repeated.

Checks whether what was found in DILIrank - a loss of performance under the
time split, collapsing among the antineoplastics in particular - appears in
another toxicity endpoint.

The SMILES and ATC caches of the DILIrank pipeline are reused.

Note - this script *rebuilds* data/processed/dictrank_processed.csv. Running
it after apply_structure_filter.py undoes the filter, so it is left off the
re-run list in rerun_all.sh and is run only when rebuilding from the source
data.

That is why the permutation test and the ATC stratification, which used to
live here, were the only results left at pre-filter values. Both have moved.

    permutation test     -> src/permutation_test.py  (both datasets, 1,000 draws)
    ATC stratification   -> src/atc_kegg.py          (both datasets)

Usage:
    python src/dictrank_pipeline.py

Output:
    data/processed/dictrank_processed.csv
    results/dictrank_results.txt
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
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

SEED, CUTOFF = 42, 2010
# the permutation count is managed by src/permutation_test.py
rng = np.random.default_rng(SEED)

# ATC_NAMES moved to src/atc_kegg.py along with the stratification.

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
    "acid",
    "alfa",
    "beta",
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


def strip_salt(s):
    t = norm(s).split()
    while len(t) > 1 and t[-1] in SALT_WORDS:
        t.pop()
    return " ".join(t)


def first_word(s):
    t = norm(s).split()
    return t[0] if t else ""


# ------------------------------------------------------------ SMILES
def pick_smiles(p):
    for k in ("SMILES", "IsomericSMILES", "ConnectivitySMILES", "CanonicalSMILES"):
        if p.get(k):
            return p[k]
    return None


def fetch_smiles(names):
    cache_f = PROC / "smiles_cache.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    log(f"existing SMILES cache: {len(cache)} entries (reused from DILIrank)")

    todo = [
        n
        for n in dict.fromkeys(names)
        if n not in cache or not (cache.get(n) or {}).get("smiles_raw")
    ]
    log(f"to look up: {len(todo)}")

    base = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
    props = "SMILES,MolecularFormula,MolecularWeight,InChIKey"
    for i, n in enumerate(todo, 1):
        try:
            r = requests.get(
                f"{base}/compound/name/{requests.utils.quote(n)}" f"/property/{props}/JSON",
                timeout=20,
            )
            if r.status_code == 200:
                p = r.json()["PropertyTable"]["Properties"][0]
                cache[n] = {
                    "pubchem_cid": p.get("CID"),
                    "smiles_raw": pick_smiles(p),
                    "inchikey": p.get("InChIKey"),
                }
            else:
                cache[n] = None
        except requests.RequestException:
            cache[n] = None
        time.sleep(0.25)
        if i % 50 == 0 or i == len(todo):
            log(f"  [{i}/{len(todo)}]")
            cache_f.write_text(json.dumps(cache, ensure_ascii=False))
    cache_f.write_text(json.dumps(cache, ensure_ascii=False))
    return cache


# ------------------------------------------------------------ approval year
def load_fda_years():
    rawd = RAW / "drugsfda"
    prod = pd.read_csv(
        rawd / "Products.txt", sep="\t", dtype=str, encoding="latin-1", on_bad_lines="skip"
    )
    subm = pd.read_csv(
        rawd / "Submissions.txt", sep="\t", dtype=str, encoding="latin-1", on_bad_lines="skip"
    )
    subm = subm[subm["SubmissionStatus"] == "AP"].copy()
    subm["date"] = pd.to_datetime(subm["SubmissionStatusDate"], errors="coerce")
    subm = subm.dropna(subset=["date"])
    first = subm.groupby("ApplNo")["date"].min().reset_index().rename(columns={"date": "first_ap"})
    prod = prod.merge(first, on="ApplNo").dropna(subset=["ActiveIngredient"])
    prod["ActiveIngredient"] = prod["ActiveIngredient"].str.split(";")
    prod = prod.explode("ActiveIngredient")
    prod["ing"] = prod["ActiveIngredient"].str.strip()
    ing = prod.groupby("ing")["first_ap"].min().reset_index()
    ing["year"] = ing["first_ap"].dt.year
    ing["k_full"] = ing["ing"].apply(norm)
    ing["k_salt"] = ing["ing"].apply(strip_salt)
    ing["k_first"] = ing["ing"].apply(first_word)

    def mk(c):
        return ing.sort_values("year").drop_duplicates(c).set_index(c)["year"].to_dict()

    return mk("k_full"), mk("k_salt"), mk("k_first")


def map_year(name, m_full, m_salt, m_first):
    n1, n2, n3 = norm(name), strip_salt(name), first_word(name)
    if n1 in m_full:
        return m_full[n1]
    if n2 in m_salt:
        return m_salt[n2]
    if n2 in m_full:
        return m_full[n2]
    if n3 and n3 in m_first:
        return m_first[n3]
    return None


# ------------------------------------------------------------ shared
def standardize(smi):
    if not isinstance(smi, str):
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if not frags:
        return None
    # no carbon-bearing fragment means an inorganic or a metal complex, so it is dropped (the rule of baseline.py)
    org = [f for f in frags if any(a.GetSymbol() == "C" for a in f.GetAtoms())]
    if not org:
        return None
    best = max(org, key=lambda m: m.GetNumHeavyAtoms())
    try:
        return Chem.MolToSmiles(best)
    except Exception:
        return None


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


# (boot_diff moved to src/atc_kegg.py with the ATC stratification)


# ------------------------------------------------------------------ main
def main():
    log("=" * 62)
    log("DICTrank (cardiotoxicity) - the time-split experiment repeated")
    log("=" * 62)

    df = pd.read_excel(RAW / "dictrank_dataset_508.xlsx", sheet_name="Table S1")
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"Active Ingredient(s)": "CompoundName", "DICT _ Concern": "concern"})
    log(f"source: {len(df)} rows")

    df["label"] = df["concern"].astype(str).str.lower().str.strip()
    log("\nlabel distribution:")
    log(df["label"].value_counts().to_string())

    # binarise: most + less = positive, no = negative, ambiguous removed
    df["y"] = df["label"].map({"most": 1, "less": 1, "no": 0})
    df = df.dropna(subset=["y", "CompoundName"]).copy()
    df["y"] = df["y"].astype(int)
    log(
        f"\nafter binarisation: {len(df)} rows ({df.y.sum()} positive, {len(df)-df.y.sum()} negative)"
    )

    # SMILES
    log("\n--- fetching SMILES ---")
    names = df["CompoundName"].astype(str).str.strip().tolist()
    cache = fetch_smiles(names)
    df["smiles_raw"] = [(cache.get(n) or {}).get("smiles_raw") for n in names]
    df = df.dropna(subset=["smiles_raw"])
    df["smiles"] = df["smiles_raw"].apply(standardize)
    df = df.dropna(subset=["smiles"])
    log(f"SMILES found: {len(df)} rows")

    df["ikey14"] = df["smiles"].apply(lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14])
    n0 = len(df)
    # A snapshot is kept from *before* deduplication. src/check_labels.py uses it
    # to check that no label was thrown away as different compounds folded onto one row.
    df.to_csv(PROC / "dictrank_prededup.csv", index=False)

    df = df.drop_duplicates("ikey14").reset_index(drop=True)
    log(f"deduplicated: {n0} -> {len(df)} rows")

    # approval year
    log("\n--- mapping approval years ---")
    mf, ms, mfw = load_fda_years()
    df["approval_year"] = df["CompoundName"].astype(str).apply(lambda n: map_year(n, mf, ms, mfw))
    df = df.dropna(subset=["approval_year"])
    df["approval_year"] = df["approval_year"].astype(int)
    log(f"approval year found: {len(df)} rows")

    # ATC
    kf = PROC / "kegg_atc_map.csv"
    if kf.exists():
        km = pd.read_csv(kf)
        kmap = dict(zip(km["key"], km["atc"]))
        df["atc1"] = (
            df["CompoundName"]
            .astype(str)
            .apply(
                lambda n: (
                    (kmap.get(norm(n)) or kmap.get(strip_salt(n)) or [None])[0]
                    if (kmap.get(norm(n)) or kmap.get(strip_salt(n)))
                    else None
                )
            )
        )
        log(f"ATC found: {df['atc1'].notna().sum()}/{len(df)}")

    df.to_csv(PROC / "dictrank_processed.csv", index=False)

    # ---------------------------------------------------- time split
    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    tr = df["approval_year"].values < CUTOFF
    te = ~tr
    log(f"\ntrain (to {CUTOFF-1}): N={tr.sum()}, positive {y[tr].mean():.1%}")
    log(f"held out ({CUTOFF} on): N={te.sum()}, positive {y[te].mean():.1%}")

    if te.sum() < 30 or len(np.unique(y[te])) < 2:
        log("\nheld-out set too small - stopping")
        (RES / "dictrank_results.txt").write_text("\n".join(log_lines), encoding="utf-8")
        return

    m = make_model().fit(X[tr], y[tr])
    prob = m.predict_proba(X[te])[:, 1]
    yte = y[te]
    auc_t = roc_auc_score(yte, prob)
    pred = (prob >= 0.5).astype(int)

    log("\n--- time-split results ---")
    log(f"  AUROC  {auc_t:.4f}")
    log(f"  AUPRC  {average_precision_score(yte, prob):.4f}")
    log(f"  BalAcc {balanced_accuracy_score(yte, pred):.4f}")
    log(f"  MCC    {matthews_corrcoef(yte, pred):.4f}")

    # the permutation test is computed by src/permutation_test.py, the single source.
    log("\n--- permutation test (quoting src/permutation_test.py) ---")
    pt_path = RES / "permutation_test.csv"
    perm = None
    if pt_path.exists():
        _pt = pd.read_csv(pt_path)
        _r = _pt[_pt.dataset == "DICTrank"]
        if len(_r):
            perm = _r.iloc[0]
    if perm is None:
        log("  (not yet available) running python src/permutation_test.py fills this in.")
    else:
        log(f"  {int(perm.n_perm_valid)} random splits (valid)")
        log(f"  mean random AUROC {perm.null_mean:.4f} (SD {perm.null_sd:.4f})")
        log(f"  ΔAUROC {perm.null_mean - auc_t:+.4f}")
        log(
            f"  p (Phipson-Smyth) = {perm.p_permutation:.4f}  "
            f"{'*significant*' if perm.p_permutation < 0.05 else '(not significant)'}"
        )
        if abs(float(perm.auroc_temporal) - auc_t) > 5e-4:
            log(
                f"  [note] the time-split AUROC in permutation_test.csv "
                f"({perm.auroc_temporal:.4f}) differs from the {auc_t:.4f} computed here. "
                f"Check that both scripts are reading the same CSV."
            )

    # ATC stratification
    # The ATC stratification moved to src/atc_kegg.py. Both datasets have to run
    # through the same KEGG mapping and the same procedure to be comparable, and
    # this script is off the re-run list, so values kept here would always lag.
    log("\n--- ATC stratification ---")
    log("  moved to src/atc_kegg.py (see results/atc_tests.csv)")

    log("\n" + "=" * 62)
    log("summary against DILIrank")
    log("=" * 62)
    # The DILIrank numbers used to be written in here by hand. Re-running the
    # analysis would leave stale values, so they are read from the result file.
    if pt_path.exists():
        _pt = pd.read_csv(pt_path)
        for _ds in ("DILIrank", "DICTrank"):
            _r = _pt[_pt.dataset == _ds]
            if not len(_r):
                log(f"  [{_ds}]  no row in permutation_test.csv")
                continue
            _r = _r.iloc[0]
            log(
                f"  [{_ds}]  random {_r.null_mean:.3f} / "
                f"time split {_r.auroc_temporal:.3f} / "
                f"Δ {_r.delta_auroc:+.3f} / p={_r.p_permutation:.4f}"
            )
    else:
        log("  permutation_test.csv does not exist yet, so the comparison cannot be built.")
        log("  Run python src/permutation_test.py.")

    (RES / "dictrank_results.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'dictrank_results.txt'}")


if __name__ == "__main__":
    main()
