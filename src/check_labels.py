"""
Audit the label binarisation - tracing y back to the source data.

Why this is needed
------------------
Both datasets fold a multi-level toxicity grade into 0/1. If that mapping
is wrong, every number in the paper is wrong at once. And until now the
mapping had never been checked against the source: the intermediate CSVs
were taken on trust.

This script trusts no intermediate product. It opens the source spreadsheet
itself, applies the rules again and matches them row by row against the y of
the CSV the analysis actually used.

The rules audited
-----------------
  DILIrank 2.0  the vDILI-Concern column
      vMost-DILI-concern  -> y = 1
      vLess-DILI-concern  -> y = 1
      vNo-DILI-concern    -> y = 0
      Ambiguous-DILI-concern -> removed
      (the capitalisation varies: vMOST, vNo-DILI-Concern and so on)

  DICTrank      the DICT _ Concern column
      most -> 1 / less -> 1 / no -> 0 / ambiguous -> removed

  Both datasets treat most and less together as positive. That choice is a
  design decision, not an error; check only that Methods states it. What is
  audited here is whether the stated rule was carried out.

What else is checked
--------------------
  - a cross-tabulation of the severity column (SeverityClass / DIC Severity
    Level) against the concern column, to see they do not contradict
  - at which stage a row present in the source left the analysis set
    (ambiguous / SMILES lookup failed / duplicate / structure filter)
  - rows in the analysis set that cannot be found in the source (serious if any)
  - labels quietly overwritten when structural deduplication (the first 14
    characters of the InChIKey) folded different compounds together. Those
    14 characters drop stereochemistry, so enantiomers fold onto one row.

Usage
-----
    python src/check_labels.py

Output
------
    results/label_audit.csv          the row-by-row comparison
    results/label_audit_summary.txt
"""

import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

DILI_XLSX = RAW / "Drug Induced Liver Injury Rank (DILIrank 2.0) Dataset  FDA.xlsx"
DICT_XLSX = RAW / "dictrank_dataset_508.xlsx"

POSITIVE = {"most", "less"}
NEGATIVE = {"no"}
EXCLUDE = {"ambiguous"}

log_lines = []


def log(m=""):
    print(m)
    log_lines.append(str(m))


def concern_token(v):
    """'vMOST-DILI-concern', 'less', 'Ambiguous-DILI-concern' -> 'most'/'less'/'no'/'ambiguous'."""
    if not isinstance(v, str):
        return None
    s = v.strip().lower()
    s = s.replace("-dili-concern", "").replace("_", " ").strip()
    if s.startswith("v"):
        s = s[1:]
    s = s.strip()
    return s if s in (POSITIVE | NEGATIVE | EXCLUDE) else f"?{s}"


def expected_y(tok):
    if tok in POSITIVE:
        return 1
    if tok in NEGATIVE:
        return 0
    return None  # ambiguous or uninterpretable -> to be removed


def compare(name, raw, proc, key, concern_col, severity_col):
    """Match raw (the source) and proc (the analysis set) on key and compare y."""
    log("=" * 74)
    log(f"{name}")
    log("=" * 74)

    raw = raw.copy()
    raw["_tok"] = raw[concern_col].map(concern_token)
    raw["_y_expected"] = raw["_tok"].map(expected_y)

    log(f"\n[1] distribution of the concern column over the {len(raw)} source rows")
    vc = raw["_tok"].value_counts(dropna=False)
    for k, v in vc.items():
        mark = ""
        if isinstance(k, str) and k.startswith("?"):
            mark = "   <-- a value the rules do not cover. Needs checking"
        log(f"    {str(k):12s} {v:5d}{mark}")

    unknown = raw[raw["_tok"].astype(str).str.startswith("?")]
    if len(unknown):
        log(
            f"\n    !! {len(unknown)} rows hold a value the rules do not cover. Check them in the table below:"
        )
        log(unknown[[key, concern_col]].head(20).to_string(index=False))

    n_pos = int((raw["_y_expected"] == 1).sum())
    n_neg = int((raw["_y_expected"] == 0).sum())
    n_drop = int(raw["_y_expected"].isna().sum())
    log(
        f"\n[2] after applying the rules: {n_pos} positive, {n_neg} negative, {n_drop} removed "
        f"(total {n_pos+n_neg+n_drop} / {len(raw)} source rows)"
    )

    # cross-checked against the severity column
    if severity_col and severity_col in raw.columns:
        log(
            f"\n[3] {severity_col} against concern "
            f"(a contradiction scatters rather than concentrating in one cell)"
        )
        ct = pd.crosstab(raw[severity_col].astype(str), raw["_tok"])
        log(ct.to_string())
    else:
        log("\n[3] no severity column - the cross-check is skipped")

    # ---- compared with the analysis set
    log(f"\n[4] row-by-row comparison with the {len(proc)} rows of the analysis set (key: {key})")
    r = raw[[key, concern_col, "_tok", "_y_expected"]].copy()
    r[key] = r[key].astype(str).str.strip()

    p = proc[[key, "y"]].copy()
    p[key] = p[key].astype(str).str.strip()
    p = p.rename(columns={"y": "y_actual"})

    n_raw_rows = len(r)
    dup_raw = int(r[key].duplicated().sum())
    dup_proc = int(p[key].duplicated().sum())
    n_conflict = 0
    if dup_raw or dup_proc:
        log(f"    [note] duplicate keys - {dup_raw} in the source, {dup_proc} in the analysis set.")
        # If duplicate keys carry different labels, 'keep the first row' becomes an
        # arbitrary choice. That is checked first.
        g = r.groupby(key)["_y_expected"].nunique(dropna=False)
        conflict_keys = g[g > 1].index.tolist()
        n_conflict = len(conflict_keys)
        if n_conflict:
            log(
                f"    !! {n_conflict} of those keys carry different labels across their duplicate rows."
                f"  <-- keeping the first row becomes an arbitrary choice. Check these:"
            )
            log(
                r[r[key].isin(conflict_keys)][[key, concern_col, "_tok", "_y_expected"]]
                .sort_values(key)
                .head(30)
                .to_string(index=False)
            )
        else:
            log("    every duplicate key carries the same label - keeping the first row is safe.")
        r = r.drop_duplicates(key)
        p = p.drop_duplicates(key)

    m = p.merge(r, on=key, how="left", indicator=True)

    orphan = m[m["_merge"] == "left_only"]
    if len(orphan):
        log(
            f"    !! rows in the analysis set not found in the source: {len(orphan)}"
            f"  <-- serious. Check below:"
        )
        log(orphan[[key]].head(20).to_string(index=False))
    else:
        log("    every row of the analysis set was found in the source (no orphans)")

    ok = m[m["_merge"] == "both"].copy()
    ok["y_actual"] = ok["y_actual"].astype(float)
    mism = ok[ok["y_actual"] != ok["_y_expected"]]
    log(f"    y disagreements: {len(mism)} / {len(ok)} comparable")
    if len(mism):
        log("    !! the source rule and the analysis set's y differ on these rows:")
        log(
            mism[[key, concern_col, "_tok", "_y_expected", "y_actual"]]
            .head(30)
            .to_string(index=False)
        )

    # ---- the attrition path
    log("\n[5] the path from the source to the analysis set")
    eligible = r[r["_y_expected"].notna()]
    in_proc = set(p[key])
    lost = eligible[~eligible[key].isin(in_proc)]
    if n_raw_rows != len(r):
        log(f"    source {n_raw_rows} rows ({n_raw_rows - len(r)} folded as duplicate keys)")
    log(f"    distinct keys {len(r)} rows")
    log(f"      - removed by concern (ambiguous and the like) {len(r) - len(eligible)} rows")
    log(f"      = eligible for binarisation {len(eligible)} rows")
    log(f"      - lost in later stages {len(lost)} rows")
    log("        (SMILES lookup failed / approval year unmatched / structural")
    log("         deduplication / carbon-free filter - each has its own log)")
    log(f"      = analysis set {len(p)} rows")

    out = m.drop(columns=["_merge"]).copy()
    out.insert(0, "dataset", name)
    out["mismatch"] = out["y_actual"] != out["_y_expected"]
    return out, len(mism), len(orphan), len(unknown), n_conflict


def build_dictrank_prededup():
    """Rebuild DICTrank's 'before deduplication' table from the source and the SMILES cache.

    Re-running dictrank_pipeline.py rebuilds the processed CSV, which undoes
    the structure filter and forces a full re-run. One audit does not
    warrant that, so the same table is rebuilt from the same inputs that
    script uses (the source spreadsheet plus
    data/processed/smiles_cache.json). No network, and no file is touched.
    """
    cache_path = PROC / "smiles_cache.json"
    if not (DICT_XLSX.exists() and cache_path.exists()):
        return None
    import json

    cache = json.loads(cache_path.read_text())

    raw = pd.read_excel(DICT_XLSX, sheet_name="Table S1")
    raw.columns = [str(c).strip() for c in raw.columns]
    raw = raw.rename(columns={"Active Ingredient(s)": "CompoundName", "DICT _ Concern": "concern"})
    raw["_tok"] = raw["concern"].map(concern_token)
    raw["y"] = raw["_tok"].map(expected_y)
    raw = raw.dropna(subset=["y", "CompoundName"]).copy()

    def smi(n):
        v = cache.get(str(n).strip())
        return v.get("smiles_raw") if isinstance(v, dict) else None

    raw["smiles_raw"] = raw["CompoundName"].map(smi)
    return raw.dropna(subset=["smiles_raw"]).reset_index(drop=True)


def check_structure_merge(name, path, smiles_col="smiles_raw", frame=None):
    """Find where structural deduplication folded different compounds together.

    baseline.py deduplicates on the first 14 characters of the InChIKey.
    Those 14 carry the skeleton only and drop stereochemistry and the salt,
    so enantiomers and combination products can fold onto one row. When the
    two folded rows carry different labels, keep='first' amounts to picking
    the label arbitrarily.
    """
    log("-" * 74)
    log(f"[6] {name} - compounds folded together by structural deduplication")
    log("-" * 74)
    if frame is None and not path.exists():
        log(f"    skipped: {path.name} missing (the pre-deduplication table is needed)")
        return 0
    try:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from baseline import standardize
    except Exception as e:  # noqa: BLE001
        log(f"    skipped: {type(e).__name__} {e}")
        return 0

    d = (
        (frame.copy() if frame is not None else pd.read_csv(path))
        .dropna(subset=["y", smiles_col])
        .copy()
    )
    d["_std"] = d[smiles_col].apply(standardize)
    d = d.dropna(subset=["_std"])
    d["_k"] = d["_std"].apply(
        lambda x: (
            Chem.MolToInchiKey(Chem.MolFromSmiles(x))[:14] if Chem.MolFromSmiles(x) else None
        )
    )
    d = d.dropna(subset=["_k"])

    g = d.groupby("_k")
    coll = g.filter(lambda x: len(x) > 1)
    n_group = coll["_k"].nunique()
    log(f"    {len(d)} rows passed standardisation")
    log(
        f"    different names sharing a 14-character key: {n_group} groups "
        f"/ {len(coll)} rows  -> deduplication removes {len(coll)-n_group} rows"
    )

    conf = g.filter(lambda x: len(x) > 1 and x["y"].nunique() > 1)
    n_conf_group = conf["_k"].nunique() if len(conf) else 0
    if n_conf_group:
        log(
            f"    !! of those, groups whose labels (y) differ: {n_conf_group} groups "
            f"/ {len(conf)} rows"
        )
        log("       one label was discarded in the fold. Check these:")
        log(
            conf[["CompoundName", "y", "_k"]]
            .sort_values(["_k", "CompoundName"])
            .to_string(index=False)
        )
        log()
        log("       options: (a) state it in Methods and leave it")
        log("                (b) remove those pairs from the analysis")
        log("                (c) deduplicate on the full 27-character InChIKey")
        log("                    (the salt is already stripped in standardisation, so")
        log("                     this separates stereoisomers only; it needs a full re-run)")
    else:
        log("    every folded group carries the same label - no label was discarded.")
    log()
    return n_conf_group


def main():
    log("Label binarisation audit - tracing y back from the source spreadsheet")
    log("No intermediate CSV is used. The source is read again directly.")
    log()

    problems = []
    frames = []

    # ------------------------------------------------------- DILIrank
    if DILI_XLSX.exists() and (PROC / "dilirank2_with_year.csv").exists():
        raw = pd.read_excel(DILI_XLSX, skiprows=1)
        raw.columns = [str(c).strip() for c in raw.columns]
        proc = pd.read_csv(PROC / "dilirank2_with_year.csv")
        proc = proc.dropna(subset=["y", "smiles", "approval_year"])
        f, nm, no_, nu, nc = compare(
            "DILIrank", raw, proc, "LTKBID", "vDILI-Concern", "SeverityClass"
        )
        frames.append(f)
        problems.append(("DILIrank", nm, no_, nu, nc))
        log()
    else:
        log("[skipped] DILIrank: the source or the processed CSV is missing")

    # ------------------------------------------------------- DICTrank
    if DICT_XLSX.exists() and (PROC / "dictrank_processed.csv").exists():
        raw = pd.read_excel(DICT_XLSX, sheet_name="Table S1")
        raw.columns = [str(c).strip() for c in raw.columns]
        raw = raw.rename(
            columns={"Active Ingredient(s)": "CompoundName", "DICT _ Concern": "concern"}
        )
        proc = pd.read_csv(PROC / "dictrank_processed.csv")
        proc = proc.dropna(subset=["y", "smiles", "approval_year"])
        f, nm, no_, nu, nc = compare(
            "DICTrank", raw, proc, "CompoundName", "concern", "DIC Severity Level"
        )
        frames.append(f)
        problems.append(("DICTrank", nm, no_, nu, nc))
        log()
    else:
        log("[skipped] DICTrank: the source or the processed CSV is missing")

    n_merge = check_structure_merge("DILIrank", PROC / "dilirank2_with_smiles.csv")
    dict_pre = PROC / "dictrank_prededup.csv"
    if dict_pre.exists():
        n_merge += check_structure_merge("DICTrank", dict_pre)
    else:
        # Without a saved snapshot, the table is rebuilt from the source and the SMILES cache.
        fr = build_dictrank_prededup()
        if fr is None:
            log("-" * 74)
            log("[6] DICTrank - skipped: the source or the SMILES cache is missing")
            log("-" * 74)
            log()
        else:
            n_merge += check_structure_merge("DICTrank", dict_pre, frame=fr)

    if not frames:
        raise SystemExit("[stop] there is no dataset to audit.")

    pd.concat(frames, ignore_index=True).to_csv(RES / "label_audit.csv", index=False)

    log("=" * 74)
    log("verdict")
    log("=" * 74)
    total = 0
    log(f"  groups where structural deduplication discarded a label: {n_merge}")
    for name, nm, no_, nu, nc in problems:
        total += nm + no_ + nu + nc
        log(
            f"  {name:9s} y disagreements {nm} | not found in the source {no_} | "
            f"concern values outside the rules {nu} | duplicate-key label conflicts {nc}"
        )
    log()
    if total == 0:
        log("  => the label binarisation matches the source exactly.")
        log("     (What this audit guarantees is that the stated rule was carried out.")
        log("      Whether treating most+less as positive is the right choice is a")
        log("      separate question, to be argued in Methods and Discussion.)")
    else:
        log("  => problems were found. Put no number in the paper before checking the")
        log("     table above and fixing them.")

    (RES / "label_audit_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'label_audit.csv'}")
    log(f"      {RES/'label_audit_summary.txt'}")
    if total:
        sys.exit(1)


if __name__ == "__main__":
    main()
