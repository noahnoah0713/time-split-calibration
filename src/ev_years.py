"""Pull the Drugs@FDA evidence behind the seven approval-year candidates
(results/year_evidence.csv).

check_years.py marks seven compounds in results/year_corrections.csv as having
an earlier approval on record. Judging those seven by eye needs the evidence -
which application, which product, when - so this script builds an evidence
table from the Drugs@FDA source files already in the project
(data/raw/drugsfda/{Products,Submissions,Applications}.txt). Nothing is
fetched from outside.

Ingredient matching imports check_years.py's own functions (norm, strip_salt,
SALT_WORDS). If the rule that produced the suggested year and the rule that
produced the evidence ever diverged, the evidence would stop being evidence,
so the definition lives in one place. The rule is: the normalised ingredient
name equals the compound name, or equals it once the salt is stripped. So
AMPHETAMINE matches AMPHETAMINE SULFATE but not AMPHETAMINE ASPARTATE,
AMPHETAMINE RESIN COMPLEX or METHAMPHETAMINE HYDROCHLORIDE.

The approval date of an application is the earliest approval (AP) record in
Submissions.txt, as in check_years.py. The table carries up to eight rows per
compound, earliest first, and the total number of matched applications
separately. Where one application has several products, the product with the
lowest product number names the row.

    python src/ev_years.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_years as CY

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "drugsfda"
RES = ROOT / "results"
N_SHOW = 8

COLS = [
    "dataset",
    "compound",
    "assigned_year",
    "suggested_year",
    "evidence_appl_no",
    "appl_type",
    "product",
    "ingredient",
    "first_approval_date",
    "year",
    "applicant",
    "n_matches",
    "nda_min_year",
    "all_min_year",
]


def load_products():
    prod = pd.read_csv(
        RAW / "Products.txt", sep="\t", dtype=str, encoding="latin-1", on_bad_lines="skip"
    )
    subm = pd.read_csv(
        RAW / "Submissions.txt", sep="\t", dtype=str, encoding="latin-1", on_bad_lines="skip"
    )
    appl = pd.read_csv(
        RAW / "Applications.txt", sep="\t", dtype=str, encoding="latin-1", on_bad_lines="skip"
    )
    subm = subm[subm["SubmissionStatus"] == "AP"].copy()
    subm["date"] = pd.to_datetime(subm["SubmissionStatusDate"], errors="coerce")
    subm = subm.dropna(subset=["date"])
    first = subm.groupby("ApplNo")["date"].min().reset_index().rename(columns={"date": "first_ap"})
    prod = prod.merge(first, on="ApplNo").dropna(subset=["ActiveIngredient"])
    prod = prod.merge(appl[["ApplNo", "ApplType", "SponsorName"]], on="ApplNo", how="left")
    prod["ProductNo_i"] = pd.to_numeric(prod["ProductNo"], errors="coerce")
    prod["ing_list"] = prod["ActiveIngredient"].str.split(";")
    ex = prod.explode("ing_list").copy()
    ex["ing"] = ex["ing_list"].str.strip()
    ex["k_full"] = ex["ing"].apply(CY.norm)
    ex["k_salt"] = ex["ing"].apply(CY.strip_salt)
    return ex


def main():
    corr = RES / "year_corrections.csv"
    if not corr.exists():
        sys.exit("run check_years.py first to build %s." % corr)
    cands = pd.read_csv(corr)
    ex = load_products()

    out = []
    for _, c in cands.iterrows():
        n1, n2 = CY.norm(c["compound"]), CY.strip_salt(c["compound"])
        m = ex[(ex.k_full == n1) | (ex.k_salt == n2) | (ex.k_full == n2)]
        if not len(m):
            print("%-10s %-28s no match" % (c["dataset"], c["compound"]))
            continue
        # fold to one row per application: the lowest product number represents it
        m = m.sort_values(["first_ap", "ApplNo", "ProductNo_i"])
        one = m.drop_duplicates("ApplNo", keep="first")
        n_all = len(one)
        y_all = int(one.first_ap.dt.year.min())
        nda = one[one.ApplType == "NDA"]
        y_nda = int(nda.first_ap.dt.year.min()) if len(nda) else ""
        for _, r in one.head(N_SHOW).iterrows():
            out.append(
                {
                    "dataset": c["dataset"],
                    "compound": c["compound"],
                    "assigned_year": c["assigned_year"],
                    "suggested_year": c["suggested_year"],
                    "evidence_appl_no": r["ApplNo"],
                    "appl_type": r["ApplType"] if isinstance(r["ApplType"], str) else "",
                    "product": r["DrugName"],
                    "ingredient": r["ing"],
                    "first_approval_date": r["first_ap"].strftime("%Y-%m-%d"),
                    "year": int(r["first_ap"].year),
                    "applicant": r["SponsorName"] if isinstance(r["SponsorName"], str) else "",
                    "n_matches": n_all,
                    "nda_min_year": y_nda,
                    "all_min_year": y_all,
                }
            )
        print(
            "%-10s %-28s assigned %s / suggested %s | %d matches, earliest NDA %s, earliest overall %s"
            % (
                c["dataset"],
                c["compound"],
                c["assigned_year"],
                c["suggested_year"],
                n_all,
                y_nda,
                y_all,
            )
        )

    df = pd.DataFrame(out, columns=COLS)
    p = RES / "year_evidence.csv"
    df.to_csv(p, index=False, encoding="utf-8")
    print()
    print("%s  (%d rows)" % (p, len(df)))


if __name__ == "__main__":
    main()
