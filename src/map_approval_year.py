"""
Drugs@FDA -> DILIrank approval years.

Products.txt (ingredient names) and Submissions.txt (approval dates) are
joined on ApplNo to give each ingredient its earliest approval year, which is
then matched against the DILIrank compound names.

Matching is tried in four stages:
  1) exact match after normalisation
  2) match after stripping a salt or ester suffix
  3) match on the first word (the base ingredient name)
  4) substring containment

Usage:
    python src/map_approval_year.py

Output:
    data/processed/dilirank2_with_year.csv
    data/processed/year_unmatched.csv
"""

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "drugsfda"
PROC = ROOT / "data" / "processed"

IN_CSV = PROC / "dilirank2_clean.csv"  # the output of baseline.py
FALLBACK = PROC / "dilirank2_with_smiles.csv"  # this one if clean is missing
OUT_CSV = PROC / "dilirank2_with_year.csv"
UNMATCHED = PROC / "year_unmatched.csv"

# salt, ester, hydrate and other suffixes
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
    "aspartate",
    "glutamate",
    "lysine",
    "meglumine",
    "tromethamine",
    "diolamine",
    "olamine",
    "benzoate",
    "salicylate",
    "propionate",
    "valerate",
    "dipropionate",
    "furoate",
    "xinafoate",
    "disodium",
    "dipotassium",
    "trisodium",
    "hyclate",
    "besilate",
    "camsylate",
    "edisylate",
    "isethionate",
    "lactobionate",
    "mucate",
    "pantothenate",
    "polistirex",
    "subsalicylate",
    "sulfoxide",
    "titrate",
    "arginine",
    "choline",
    "ethanolamine",
    "piperazine",
    "zinc",
    "aluminum",
    "micronized",
    "anhydrate",
    "hydrate",
    "salt",
    "base",
    "free",
    "monosodium",
    "monopotassium",
    "hemifumarate",
    "dimaleate",
    "hydrochlorides",
    "sulfates",
    "acid",
    "alfa",
    "beta",
    "gamma",
}


def norm(s) -> str:
    """Lower-case, strip punctuation, tidy the whitespace."""
    if not isinstance(s, str):
        return ""
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def strip_salt(s: str) -> str:
    """Strip trailing salt and modifier tokens."""
    toks = norm(s).split()
    while len(toks) > 1 and toks[-1] in SALT_WORDS:
        toks.pop()
    return " ".join(toks)


def first_word(s: str) -> str:
    t = norm(s).split()
    return t[0] if t else ""


# ------------------------------------------------------------------ load FDA
def load_fda() -> pd.DataFrame:
    prod = pd.read_csv(
        RAW / "Products.txt", sep="\t", dtype=str, encoding="latin-1", on_bad_lines="skip"
    )
    subm = pd.read_csv(
        RAW / "Submissions.txt", sep="\t", dtype=str, encoding="latin-1", on_bad_lines="skip"
    )

    print(f"Products.txt   : {len(prod):,} rows")
    print(f"Submissions.txt: {len(subm):,} rows")

    # approved (AP) with a date only
    subm = subm[subm["SubmissionStatus"] == "AP"].copy()
    subm["date"] = pd.to_datetime(subm["SubmissionStatusDate"], errors="coerce")
    subm = subm.dropna(subset=["date"])

    # earliest approval per application
    first_ap = (
        subm.groupby("ApplNo")["date"].min().reset_index().rename(columns={"date": "first_ap"})
    )

    prod = prod.merge(first_ap, on="ApplNo", how="inner")
    prod = prod.dropna(subset=["ActiveIngredient"])

    # combination products (separated by ;) are split into ingredients
    prod["ActiveIngredient"] = prod["ActiveIngredient"].str.split(";")
    prod = prod.explode("ActiveIngredient")
    prod["ing"] = prod["ActiveIngredient"].str.strip()
    prod = prod[prod["ing"].str.len() > 0]

    # earliest approval per ingredient
    ing = prod.groupby("ing")["first_ap"].min().reset_index()
    ing["year"] = ing["first_ap"].dt.year
    ing["k_full"] = ing["ing"].apply(norm)
    ing["k_salt"] = ing["ing"].apply(strip_salt)
    ing["k_first"] = ing["ing"].apply(first_word)

    print(f"distinct ingredients: {len(ing):,}")
    print(f"approval years from {int(ing.year.min())} to {int(ing.year.max())}\n")
    return ing


def build_maps(ing: pd.DataFrame):
    """One dictionary per matching stage (the earliest year wins a repeated key)."""

    def mk(col):
        return ing.sort_values("year").drop_duplicates(col).set_index(col)["year"].to_dict()

    return mk("k_full"), mk("k_salt"), mk("k_first")


def main() -> None:
    src = IN_CSV if IN_CSV.exists() else FALLBACK
    df = pd.read_csv(src)
    print(f"input: {src.name} ({len(df)} rows)\n")

    ing = load_fda()
    m_full, m_salt, m_first = build_maps(ing)
    all_keys = list(m_full.keys())

    years, methods = [], []
    for name in df["CompoundName"].astype(str):
        n1, n2, n3 = norm(name), strip_salt(name), first_word(name)

        if n1 in m_full:
            years.append(m_full[n1])
            methods.append("exact")
        elif n2 in m_salt:
            years.append(m_salt[n2])
            methods.append("salt_stripped")
        elif n2 in m_full:
            years.append(m_full[n2])
            methods.append("salt_to_full")
        elif n3 and n3 in m_first:
            years.append(m_first[n3])
            methods.append("first_word")
        else:
            # substring containment (short names mismatch easily -> 5 characters or more)
            hit = None
            if len(n2) >= 5:
                for k in all_keys:
                    if n2 in k or k in n2:
                        hit = m_full[k]
                        break
            if hit:
                years.append(hit)
                methods.append("substring")
            else:
                years.append(None)
                methods.append("unmatched")

    df["approval_year"] = years
    df["year_match"] = methods

    df.to_csv(OUT_CSV, index=False)

    # ------------------------------------------------------------ results
    ok = df["approval_year"].notna().sum()
    print("=" * 58)
    print(f"approval year matched: {ok}/{len(df)}  ({ok/len(df):.1%})")
    print("\nby matching stage:")
    print(df["year_match"].value_counts().to_string())

    yr = df["approval_year"].dropna().astype(int)
    if len(yr):
        print(f"\napproval years from {yr.min()} to {yr.max()}")
        print(f"  approved up to 2009: {(yr <= 2009).sum()}")
        print(f"  2010 onwards       : {(yr >= 2010).sum()}")

        if "y" in df.columns:
            d = df.dropna(subset=["approval_year", "y"]).copy()
            d["era"] = (d.approval_year >= 2010).map({True: "2010+", False: "~2009"})
            print("\nclass distribution by era:")
            print(pd.crosstab(d["era"], d["y"].astype(int), rownames=["era"], colnames=["DILI"]))

        # compare the Comment column (New/Unchanged) with the actual approval year
        if "Comment" in df.columns:
            d = df.dropna(subset=["approval_year"])
            print("\n[check] Comment against the actual approval year (2010 boundary)")
            print(
                pd.crosstab(
                    d["Comment"], (d.approval_year >= 2010).map({True: "2010+", False: "~2009"})
                )
            )

    miss = df[df["approval_year"].isna()]
    if len(miss):
        cols = [c for c in ["LTKBID", "CompoundName", "label", "Comment"] if c in df.columns]
        miss[cols].to_csv(UNMATCHED, index=False)
        print(f"\n{len(miss)} unmatched -> {UNMATCHED.name}")
        print("examples:")
        for n in miss["CompoundName"].head(15):
            print("   -", n)

    print(f"\nsaved: {OUT_CSV}")


if __name__ == "__main__":
    main()
