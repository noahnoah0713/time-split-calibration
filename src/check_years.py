"""
Audit the assigned approval years.

Why this is needed:
    Submissions.txt in Drugs@FDA holds almost no approvals from before 1982.
    For an older drug the 'earliest approval' therefore lands on a later
    supplement or a new formulation, and the assigned year can be far more
    recent than the truth. A compound that slips into the held-out set (2010
    onwards) that way makes time-split performance look better than it is.

What is checked:
    1) compounds assigned a year later than the label's release year
       (logically impossible)
    2) the gap between the assigned year and the earliest year found under a
       looser name key (a large gap means an earlier approval of the same
       ingredient was missed)
    3) year disagreements for compounds present in both datasets
    4) the whole held-out set (2010 onwards), for review by eye

Usage:
    python src/check_years.py

Output:
    results/year_audit.csv          per compound
    results/year_audit_summary.txt  summary
"""

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "drugsfda"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

CUTOFF = 2010
LABEL_FREEZE = {"DILIrank": 2025, "DICTrank": 2023}
BIG_GAP = 5  # report once the assigned year and the earliest year are this far apart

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


def load_fda():
    prod = pd.read_csv(
        RAW / "Products.txt", sep="\t", dtype=str, encoding="latin-1", on_bad_lines="skip"
    )
    subm = pd.read_csv(
        RAW / "Submissions.txt", sep="\t", dtype=str, encoding="latin-1", on_bad_lines="skip"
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
    return ing


def min_year_tight(ing, name):
    """The earliest year found under the strict keys only (full normalisation,
    salt stripped).

    The first-word key is not used: it produces false positives in bulk, such
    as 'Sodium zirconium cyclosilicate' matching 'sodium' and landing on 1946.
    """
    n1, n2 = norm(name), strip_salt(name)
    m = (ing.k_full == n1) | (ing.k_salt == n2) | (ing.k_full == n2)
    s = ing.loc[m, "year"]
    return int(s.min()) if len(s) else None


def main():
    log("approval year audit")
    log("=" * 70)
    ing = load_fda()
    log(
        f"{len(ing):,} distinct Drugs@FDA ingredients, years {int(ing.year.min())}-{int(ing.year.max())}"
    )
    log(
        f"ingredients recorded as approved before 1982: {(ing.year < 1982).sum():,} "
        f"({(ing.year < 1982).mean():.1%})"
    )
    log(
        "  -> that this share is low is itself the evidence that old approval records are missing.\n"
    )

    rows = []
    for ds, path, col in [
        ("DILIrank", PROC / "dilirank2_with_year.csv", "CompoundName"),
        ("DICTrank", PROC / "dictrank_processed.csv", "CompoundName"),
    ]:
        if not path.exists():
            log(f"{ds}: {path.name} missing - skipped")
            continue
        df = pd.read_csv(path).dropna(subset=["approval_year"]).copy()
        df["approval_year"] = df["approval_year"].astype(int)
        freeze = LABEL_FREEZE[ds]
        log("=" * 70)
        log(f"{ds}   (n={len(df)}, label released {freeze})")
        log("=" * 70)

        for _, r in df.iterrows():
            nm = str(r[col])
            mn = min_year_tight(ing, nm)
            rows.append(
                {
                    "dataset": ds,
                    "compound": nm,
                    "assigned_year": r["approval_year"],
                    "min_year_tight": mn,
                    "gap": (r["approval_year"] - mn) if mn is not None else None,
                    "after_label_freeze": r["approval_year"] > freeze,
                    "in_heldout": r["approval_year"] >= CUTOFF,
                }
            )

        sub = pd.DataFrame([x for x in rows if x["dataset"] == ds])
        bad = sub[sub.after_label_freeze]
        log(f"\n[1] assigned later than the label release year: {len(bad)}")
        if len(bad):
            log(bad[["compound", "assigned_year"]].to_string(index=False))

        gapped = sub[(sub.gap.notna()) & (sub.gap >= BIG_GAP)]
        log(
            f"\n[2] assigned {BIG_GAP} or more years after the earliest year found under a loose key: {len(gapped)}"
        )
        if len(gapped):
            g = gapped.sort_values("gap", ascending=False)
            log(
                g[["compound", "assigned_year", "min_year_tight", "gap", "in_heldout"]]
                .head(30)
                .to_string(index=False)
            )
            cross = g[(g.assigned_year >= CUTOFF) & (g.min_year_tight < CUTOFF)]
            log(
                f"\n    of those, crossing the cut-off (assigned>=2010, earliest<2010): {len(cross)}"
            )
            if len(cross):
                log(cross[["compound", "assigned_year", "min_year_tight"]].to_string(index=False))

        ho = sub[sub.in_heldout].sort_values("assigned_year", ascending=False)
        log(
            f"\n[3] the whole held-out set ({CUTOFF} onwards), {len(ho)} compounds, for review by eye"
        )
        log("    (an old drug here is a matching error; phenobarbital, vancomycin and")
        log("     amantadine are the kind of classic drug to look for)")
        log(ho[["compound", "assigned_year"]].to_string(index=False))
        log("")

    audit = pd.DataFrame(rows)

    # do the years agree for compounds present in both datasets?
    a = audit[audit.dataset == "DILIrank"].copy()
    b = audit[audit.dataset == "DICTrank"].copy()
    a["k"] = a.compound.map(norm)
    b["k"] = b.compound.map(norm)
    m = (
        a[["k", "assigned_year"]]
        .rename(columns={"assigned_year": "yr_dili"})
        .merge(b[["k", "assigned_year"]].rename(columns={"assigned_year": "yr_dict"}), on="k")
        .drop_duplicates("k")
    )
    log("=" * 70)
    log(f"[4] year agreement for the {len(m)} compounds present in both datasets")
    dis = m[m.yr_dili != m.yr_dict]
    log(f"    disagreeing: {len(dis)}")
    if len(dis):
        log(dis.to_string(index=False))

    # save the corrections that cross the cut-off on their own, for the sensitivity analysis
    fix = audit[
        (audit.min_year_tight.notna())
        & (audit.assigned_year >= CUTOFF)
        & (audit.min_year_tight < CUTOFF)
    ].copy()
    fix = fix[["dataset", "compound", "assigned_year", "min_year_tight"]]
    fix = fix.rename(columns={"min_year_tight": "suggested_year"})
    fix["suggested_year"] = fix["suggested_year"].astype(int)
    fix.to_csv(RES / "year_corrections.csv", index=False)
    log("=" * 70)
    log(
        f"[5] {len(fix)} correction candidates crossing the cut-off -> results/year_corrections.csv"
    )
    log(
        "    By their assigned year these compounds are held-out, but they really belong to training."
    )
    log("    Sensitivity analysis: apply these years, re-run the time split and check the")
    log("    conclusion holds. Review every one by eye before applying them.")
    if len(fix):
        log(fix.to_string(index=False))

    # count which rule attached each approval year.
    # Why this matters - the cut-off is set by the approval year, and not every
    # year was attached by an exact ingredient-name match. map_approval_year.py
    # attaches some by relaxed rules (salt stripped, first word, substring) and
    # nothing in the documents said so (2026-10-23).
    mt_rows = []
    for ds, path in (
        ("DILIrank", PROC / "dilirank2_with_year.csv"),
        ("DICTrank", PROC / "dictrank_processed.csv"),
    ):
        if not path.exists():
            continue
        df = pd.read_csv(path).dropna(subset=["approval_year"])
        if "year_match" not in df.columns:
            # The DICTrank pipeline uses the same three rules but does not record which
            # one matched. Nothing is invented to fill that in.
            continue
        for mt, g in df.groupby("year_match"):
            yrs = g["approval_year"].astype(int)
            mt_rows.append(
                {
                    "dataset": ds,
                    "match_type": mt,
                    "n": len(g),
                    "n_pre_cutoff": int((yrs < CUTOFF).sum()),
                    "n_post_cutoff": int((yrs >= CUTOFF).sum()),
                    "min_year": int(yrs.min()),
                    "max_year": int(yrs.max()),
                }
            )
    if mt_rows:
        mt = pd.DataFrame(mt_rows).sort_values(["dataset", "n"], ascending=[True, False])
        mt.to_csv(RES / "year_match_types.csv", index=False)
        log("=" * 70)
        log("[6] how the approval years were matched -> results/year_match_types.csv")
        log(mt.to_string(index=False))

    audit.to_csv(RES / "year_audit.csv", index=False)
    (RES / "year_audit_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'year_audit.csv'}")
    log(f"      {RES/'year_audit_summary.txt'}")


if __name__ == "__main__":
    main()
