"""Checks the numbers in the manuscript .tex prose against the current results - the non-table side.

Why this is needed
------------------
The tables are built from results/ by `src/make_tables.py`, so re-running the
analysis carries them along. The manuscript prose, though, is written by hand.
When a value changes the prose does not follow. A table and the text stating
different numbers is the easiest defect for a referee to find.

Why a token comparison cannot catch it
--------------------------------------
The first version worked like check 5 of verify9 - 'is this number in the
document found somewhere in results/'. Almost everything then comes out as
'accounted for': the tokens built from all the result files number 550,000, so a
three-decimal number coincides with some other cell by chance. That way only one
of the manuscript's stale numbers (0.825) was caught and the other fifteen all
passed. So it is built the way verify10 is - the expected value is built from a
specific row and column of a result CSV, and the manuscript writing a different
number in that place is caught.

Usage
-----
    python src/verify12.py
    python src/verify12.py --quiet     # disagreements only

This script asks 'is the manuscript current'. A disagreement means the
manuscript has to be corrected - the manuscript is wrong, not the results.
"""

import io
import os
import re
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
MAN = os.path.join(ROOT, "manuscript")
# What is checked. The documents must not be merged into one view - one file
# being current then hides another file's stale numbers. 18 stale values in the assembled copy were hidden that way.
DOCS = [
    "submission.tex",
    "main.tex",
    "results_body_v2.tex",
    "discussion_body_v1.tex",
    "methods_body.tex",
    "introduction.tex",
]
# An assembled copy that pulls in other files with \input is expanded to include them.
EXPAND = True

bad, ok, miss = [], 0, []


def cv(n):
    return pd.read_csv(os.path.join(RES, n))


def _strip(path, seen=None):
    r"""The prose, with table environments and comments taken out. \input is expanded."""
    seen = seen or set()
    if path in seen or not os.path.exists(path):
        return ""
    seen.add(path)
    keep, depth = [], 0
    for ln in io.open(path, encoding="utf-8", errors="replace").read().split("\n"):
        if ln.strip().startswith("%"):
            continue
        m = re.match(r"\s*\\input\{([^}]+)\}", ln)
        if m and EXPAND:
            sub = m.group(1)
            if not sub.endswith(".tex"):
                sub += ".tex"
            keep.append(_strip(os.path.join(MAN, sub), seen))
            continue
        if re.search(r"\\begin\{(table|tabular|longtable|sidewaystable)", ln):
            depth += 1
        if depth > 0:
            if re.search(r"\\end\{(table|tabular|longtable|sidewaystable)", ln):
                depth -= 1
            continue
        keep.append(re.sub(r"(?<!\\)%.*$", "", ln))
    return "\n".join(keep)


def load_prose():
    out = {}
    for name in DOCS:
        p = os.path.join(MAN, name)
        if os.path.exists(p):
            out[name] = _strip(p)
    return out


PROSE = load_prose()


CUR = [None]  # the document being checked now


def written(num, t):
    """Is `num` written in the prose as that number - not asked as a substring.

    Why a substring will not do. On 2026-10-23 it was wrong in both directions.

    1) False alarm. The stale q candidate "0.033" was contained in the newly
       written retraining paragraph's confidence-interval lower bound
       "$-0.033$", so a number of a different sign and a different quantity was
       caught as 'a stale value left in the manuscript'.
    2) Silent pass. Conversely the true value "0.005" is caught as a substring
       even where the manuscript writes "$p = 0.0050$", so it was counted as
       'written'. It happened to be right this time, the same number at a
       different precision, but the same looseness passes "0.0051" too.

    So numbers are compared as numbers, not as text. Every number in the prose
    is extracted and rounded to the expected value's decimal places to see
    whether they agree. A token with a sign or a digit in front of it is a
    different number and is skipped.
    """
    core, suf = num, ""
    if core.endswith("\\%"):
        core, suf = core[:-2], "\\%"
    try:
        target = float(core)
    except ValueError:
        return core in t
    dec = len(core.split(".")[1]) if "." in core else 0
    # Looking for a negative value **requires** a preceding minus sign. Looking for
    # a positive one skips a token carrying a minus sign (2026-10-26). Before, a
    # negative query never matched under any circumstances, so a value the text
    # wrote as "$-0.458$" could not be checked at all.
    neg = target < 0
    target = abs(target)
    for m in re.finditer(r"(\d+(?:\.\d+)?)" + re.escape(suf), t):
        k = m.start(1)
        prev = t[k - 1] if k else ""
        if k and (prev == "." or prev.isdigit()):
            continue
        if neg != (prev in "-\u2212"):
            continue
        tok = m.group(1)
        frac = tok.split(".")[1] if "." in tok else ""
        if len(frac) < dec:
            # Too few decimal places is not a writing of that number. "0.31" is not the
            # quantity "0.310" points at but a different quantity written to two places
            # (the Discussion's "the ECE ratio reaches 0.31" was in fact caught as a stale
            # value of the R3 ECE 0.310).
            continue
        if dec == 0 and frac:
            continue
        if round(float(tok), dec) == round(target, dec):
            return True
    return False


def claim(label, fmt, value, alt=()):
    """Is this value written in the manuscript prose.

    label  what is being measured (a human-readable name)
    fmt    the format the manuscript uses (for example "%.3f", "%.1f%%")
    value  the true value read from the current results
    alt    candidate stale values left in the manuscript. Finding one is recorded as a disagreement.
    """
    global ok
    want = fmt % value
    t = PROSE.get(CUR[0], "")
    if written(want, t):
        ok += 1
        return
    found = [a for a in alt if written(a, t)]
    if found:
        bad.append((CUR[0], label, want, ", ".join(found)))
    else:
        miss.append((CUR[0], label, want))


def checks():
    """Builds the expected values from the current results - the manuscript writing a different number there is caught."""
    pt = cv("permutation_test.csv")
    pc = cv("prevalence_control.csv")
    mc = cv("multiple_comparison_correction.csv")
    st = cv("similarity_tests.csv")
    rec = cv("recalibration_results.csv")

    OLD_N = {"DILIrank": (["157"], ["806"]), "DICTrank": (["268"], ["953"])}
    OLD_A = {"DILIrank": "0.654", "DICTrank": "0.627"}
    OLD_M = {"DILIrank": "0.744", "DICTrank": "0.696"}
    OLD_SD = {"DILIrank": "0.040", "DICTrank": "0.028"}
    OLD_P = {"DILIrank": "0.020", "DICTrank": "0.010"}
    for _, r in pt.iterrows():
        d = r.dataset
        claim("%s held-out n" % d, "%d", int(r.n_test), OLD_N[d][0])
        claim("%s analysis set n" % d, "%d", int(r.n), OLD_N[d][1])
        claim("%s time-split AUROC" % d, "%.3f", r.auroc_temporal, [OLD_A[d]])
        claim("%s random-split reference AUROC" % d, "%.3f", r.null_mean, [OLD_M[d]])
        claim("%s random-split reference SD" % d, "%.3f", r.null_sd, [OLD_SD[d]])
        claim("%s permutation p" % d, "%.3f", r.p_permutation, [OLD_P[d]])

    OLD_E = {
        ("DILIrank", "T"): "0.431",
        ("DICTrank", "T"): "0.272",
        ("DILIrank", "R1"): "0.127",
        ("DICTrank", "R1"): "0.135",
        ("DILIrank", "R2"): "0.246",
        ("DICTrank", "R2"): "0.185",
        ("DILIrank", "R3"): "0.310",
        ("DICTrank", "R3"): "0.216",
    }
    OLD_R = {
        ("DILIrank", "R1"): "3.40",
        ("DICTrank", "R1"): "2.02",
        ("DILIrank", "R2"): "1.75",
        ("DICTrank", "R2"): "1.47",
        ("DILIrank", "R3"): "1.39",
        ("DICTrank", "R3"): "1.26",
    }
    for _, r in pc.iterrows():
        d = str(r.dataset).split(" ")[0]
        nm = str(r.setting).split(".")[0]
        claim("%s %s ECE" % (d, nm), "%.3f", r.ECE, [OLD_E.get((d, nm), "")])
        if r.ece_ratio == r.ece_ratio:
            claim("%s %s ECE ratio" % (d, nm), "%.2f", r.ece_ratio, [OLD_R.get((d, nm), "")])

    # The size-mismatch correction. R2 and R3 shrink the control while the time
    # split keeps its whole held-out set, and ECE is biased upward as the sample
    # per bin falls, so the control side alone is inflated. The text reports the
    # uncorrected ratio and states that matching the size raises it, so the
    # corrected values are checked as well.
    _mn = pd.read_csv(os.path.join(RES, "matched_n_control.csv"))
    for _, _r in _mn[_mn.baseline == "R3"].iterrows():
        _d = str(_r.dataset)
        claim("%s R3 size-matched ECE ratio" % _d, "%.2f", float(_r.ratio_new))
        claim("%s R3 size-matched calibration share" % _d, "%.1f", float(_r.share_new))
    _mnd = _mn[(_mn.dataset == "DICTrank") & (_mn.baseline == "R3")].iloc[0]
    claim("DICTrank R3 size-matched p", "%.4f", float(_mnd.p_new))

    claim(
        "largest q in family 2",
        "%.3f",
        mc[mc.family == "2_prevalence_control"].q_BH.max(),
        ["0.033"],
    )

    _sp = st[st.test.str.contains("Spearman")]
    if len(_sp):
        claim(
            "Spearman between similarity and the probability of the true class",
            "%.3f",
            float(_sp.stat.iloc[0]),
            ["0.102"],
        )
        claim(
            "similarity against true-class probability, p", "%.3f", float(_sp.p.iloc[0]), ["0.204"]
        )
    _md = st[st.test.str.contains("AUROC")]
    if len(_md):
        claim("similarity median-split difference", "%.3f", float(_md.stat.iloc[0]), ["0.055"])
        claim("similarity median-split p", "%.3f", float(_md.p.iloc[0]), ["0.591"])

    for d in ("DILIrank", "DICTrank"):
        g = rec[rec.dataset.str.startswith(d)]
        claim(
            "%s uncorrected ECE (§10)" % d,
            "%.3f",
            g[g.method.str.startswith("A.")].ECE.iloc[0],
            ["0.425"] if d == "DILIrank" else [],
        )
        claim(
            "%s Oracle ECE (§10)" % d,
            "%.3f",
            g[g.method.str.startswith("E.")].ECE.iloc[0],
            ["0.049"] if d == "DILIrank" else [],
        )

    # Added 2026-10-20 - a headline number was being left out. The calibration
    # share is this paper's central number, and it was not on the comparison list,
    # so verify12 did not catch the 10-04 assembled copy carrying 88.7% / 90.7%
    # (stale values). The current text has 86.1% / 82.5%, which is right. That is not left to chance.
    bd = cv("brier_decomposition.csv")
    for _, r in bd.iterrows():
        d = str(r.dataset)
        claim(
            "%s calibration share" % d,
            "%.1f",
            float(r.pct_from_reliability_A),
            {"DILIrank": ["88.7"], "DICTrank": ["90.7"]}.get(d, []),
        )
        claim(
            "%s discrimination share" % d,
            "%.1f",
            float(r.pct_from_resolution_A),
            {"DILIrank": ["11.3"], "DICTrank": ["9.3"]}.get(d, []),
        )
    r3 = cv("brier_decomposition_r3.csv")
    for _, r in r3[r3.baseline.str.startswith("R3")].iterrows():
        claim("%s R3 calibration share" % r.dataset, "%.1f", float(r.share2_reliability))
    # Added 2026-10-26 - the abstract's headline numbers were not on the comparison
    # list. The paired improvement of 'retraining + recalibration' is 0.1654552 and
    # four places in the manuscript carried 0.166 (a double rounding of the
    # supplementary footnote's four-digit -0.1655). The three groups below are every number the abstract puts forward.
    for _, r in pt.iterrows():
        claim("%s AUROC drop" % r.dataset, "%.3f", float(r.delta_auroc))

    pre = cv("prequential_retraining_delta.csv")
    for _, r in pre[pre.arm.str.startswith("P2")].iterrows():
        claim(
            "%s retraining + recalibration ECE improvement" % r.dataset,
            "%.3f",
            abs(float(r.delta)),
            ["0.166"],
        )

    cf = cv("conformal_prediction.csv")
    for _, r in cf[cf.alpha == 0.1].iterrows():
        claim(
            "%s time-split conformal coverage" % r.dataset,
            "%.1f\\%%",
            100.0 * float(r.marginal_coverage_temporal),
        )

    # §22 decision curve - these values entered the text on 2026-10-26.
    dc = cv("decision_curve.csv")
    _dili = dc[(dc.dataset == "DILIrank")]
    for armpre, nm in (("A.", "uncorrected"), ("C.", "prior-shift correction")):
        g = _dili[_dili.arm.str.startswith(armpre)].set_index("p_t")
        for thr in (0.4, 0.5, 0.6):
            claim(
                "DILIrank net benefit %s p_t=%.1f" % (nm, thr),
                "%.3f",
                float(g.loc[thr, "net_benefit"]),
            )

    # The calibration slopes of §10's table - the cells that moved in the 2026-10-20 single-precision fix.
    for d in ("DILIrank", "DICTrank"):
        g = rec[rec.dataset.str.startswith(d)]
        for pre, nm in (("A.", "uncorrected"), ("B.", "Platt"), ("C.", "Isotonic")):
            claim(
                "%s %s calibration slope (§10)" % (d, nm),
                "%.4f",
                float(g[g.method.str.startswith(pre)].slope.iloc[0]),
                ["0.8969"] if (d == "DICTrank" and pre == "B.") else [],
            )


def main():
    if not os.path.isdir(MAN) or not any(os.path.exists(os.path.join(MAN, d)) for d in DOCS):
        # With no manuscript there is no prose to check against. Skip (2026-10-22).
        print(
            "skipped - there is no manuscript in %s (it is not included in this repository)." % MAN
        )
        return
    global ok
    quiet = "--quiet" in sys.argv
    print("manuscript prose check (the same direction as verify10 - result CSV -> manuscript)")
    print("")
    nbad = 0
    for doc in DOCS:
        if doc not in PROSE:
            continue
        CUR[0] = doc
        ok = 0
        del bad[:], miss[:]
        checks()
        _b = len(bad)
        nbad += _b
        print(
            "%-32s agree %3d / **stale %d** / not in the manuscript %d" % (doc, ok, _b, len(miss))
        )
        for _d, lab, want, got in bad:
            print("     X %-26s current %-10s manuscript %s" % (lab, want, got))
        if miss and not quiet:
            print(
                "       (%d values not written: %s%s)"
                % (len(miss), ", ".join(m[1] for m in miss[:6]), " ..." if len(miss) > 6 else "")
            )
    # ---- do the figure legends typeset (2026-10-26) ---------------------
    # In sn-jnl a \footnotetext inside a figure environment is typeset nowhere.
    # Table footnotes do appear, which makes it hard to notice. The legends of all
    # 10 figures were in fact missing from the PDF. A figure legend has to be inside the caption.
    nleg = 0
    print("")
    print("figure legend check")
    for fn in ("figures.tex", "supplementary.tex", "additional_file_1.tex"):
        q = os.path.join(MAN, fn)
        if not os.path.exists(q):
            continue
        raw = io.open(q, encoding="utf-8", errors="replace").read()
        for blk in re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", raw, re.S):
            if "\\footnotetext" in blk:
                lab = re.search(r"\\label\{([^}]+)\}", blk)
                nleg += 1
                print(
                    "     X %s's %s legend is a footnotetext inside a figure - it is not typeset"
                    % (fn, lab.group(1) if lab else "?")
                )
    if not nleg:
        print("     no footnotetext inside a figure environment that would not be typeset")
    nbad += nleg

    # ---- stale numbers that must not come back (2026-10-26) -------------
    # claim()'s alt only catches a value written as a positive, such as "0.166".
    # If the manuscript writes "$-0.166$", written() sees the preceding minus sign
    # and skips it, so it is missed. Values to be blocked regardless of sign go here.
    STALE = [
        (
            r"(?<![\d.])0\.166(?![\d])",
            "retraining + recalibration ECE improvement - the current value is 0.165",
        ),
    ]
    nstale = 0
    print("")
    print("stale numbers that must not come back")
    for doc in DOCS:
        t = PROSE.get(doc, "")
        for pat, why in STALE:
            hits = len(re.findall(pat, t))
            if hits:
                nstale += hits
                print("     X %-24s in %d places: %s" % (doc, hits, why))
    if not nstale:
        print("     %d values on the block list - none is in any document" % len(STALE))
    nbad += nstale

    # ---- figure citation check (2026-10-22) -----------------------------
    # Why - a figure the text never points at is flagged as a defect by the journal.
    # Fig4, Fig5 and Fig6 in fact had labels but 0 \ref s. Including a figure and
    # the text using that figure are different things, and until now no verifier
    # looked at it.
    figtex = os.path.join(MAN, "figures.tex")
    nfig = 0
    if os.path.exists(figtex):
        ft = io.open(figtex, encoding="utf-8").read()
        labels = re.findall(r"\\label\{(fig:[a-zA-Z0-9_]+)\}", ft)
        body = ""
        for d in DOCS:
            q = os.path.join(MAN, d)
            if os.path.exists(q) and d != "figures.tex":
                body += io.open(q, encoding="utf-8").read()
        print("")
        print("figure citations - %d labels defined" % len(labels))
        for lb in labels:
            n = len(re.findall(r"\\(?:ref|autoref|cref)\{%s\}" % re.escape(lb), body))
            if n == 0:
                nfig += 1
                print("     X %-16s is never cited in the text" % lb)
        if nfig == 0:
            print("     all are cited in the text")

    # ---------------------------------------------------------------- 7
    # Are the tables and figures cited in numbering order, and are they all cited.
    # Why - it is a journal rule. Tables are to be "numbered and cited in the text in
    # sequence", figures "numbered in the order they are first mentioned".
    # Confirmed 2026-10-24: 11 of the 20 main tables were uncited, and the 9 that
    # were cited came in a different order from their numbering (Table 10 before Table 7).
    norder = 0
    prose = ""
    for d in DOCS:
        q = os.path.join(MAN, d)
        if os.path.exists(q) and d not in ("submission.tex", "main.tex"):
            prose += _strip(q)
    # An analysis that has moved into Additional file 1 names its own tables from
    # inside that document, so a supplementary table or figure counts as mentioned
    # if either the main text or the additional file names it. The numbering-order
    # check below stays on the main text alone, which is where a citation out of
    # order misleads a reader. \input is deliberately not expanded here, so that
    # the tables' own footnotes cannot count as mentions of themselves.
    supp_prose = ""
    _q = os.path.join(MAN, "supplementary.tex")
    if os.path.exists(_q):
        supp_prose = "\n".join(
            re.sub(r"(?<!\\)%.*$", "", ln)
            for ln in io.open(_q, encoding="utf-8", errors="replace").read().split("\n")
        )
    print("")
    print("table and figure citation order")
    for kind, src, pre in (("table", "tables_main.tex", "tab"), ("figure", "figures.tex", "fig")):
        q = os.path.join(MAN, src)
        if not os.path.exists(q):
            continue
        raw = io.open(q, encoding="utf-8", errors="replace").read()
        nocom = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in raw.split("\n"))
        labs = re.findall(r"\\label\{(%s:[^}]+)\}" % pre, nocom)
        seq = []
        for m in re.finditer(r"\\(?:ref|autoref|cref)\{(%s:[^}]+)\}" % pre, prose):
            if m.group(1) in labs and m.group(1) not in seq:
                seq.append(m.group(1))
        missing = [x for x in labs if x not in seq]
        nums = [labs.index(x) + 1 for x in seq]
        if missing:
            norder += len(missing)
            print(
                "     X %d %ss are not cited in the text: %s"
                % (len(missing), kind, ", ".join(missing))
            )
        if nums != sorted(nums):
            norder += 1
            print(
                "     X %s numbering order differs from the order of appearance: %s" % (kind, nums)
            )
        if not missing and nums == sorted(nums):
            print("     %d %ss - all cited and in numbering order" % (len(labs), kind))
    nbad += norder

    # ---------------------------------------------------------------- 7b
    # A supplementary table is in another document, so \\ref does not work and the
    # main text points at it with the text "Additional file 1: Table S<n>". So the
    # table order in tables_supp.tex is the S numbering. With nobody checking that
    # correspondence, inserting one table puts every S number in the text out by
    # one. On 2026-10-24 the citation order was in fact scattered as S11, S2, S3, ...
    nsupp = 0
    print("")
    print("supplementary table numbering check")
    q = os.path.join(MAN, "tables_supp.tex")
    if os.path.exists(q):
        raw = io.open(q, encoding="utf-8", errors="replace").read()
        nocom = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in raw.split("\n"))
        slabs = re.findall(r"\\label\{(tab:[^}]+)\}", nocom)
        seq = []
        # Catches both "Table S7" and "Tables S13 and S15".
        for m in re.finditer(r"Tables?[~ ]S\d+(?:\s*(?:,|and|to|--)\s*(?:Table[~ ])?S\d+)*", prose):
            for g in re.findall(r"S(\d+)", m.group(0)):
                k = int(g)
                if k not in seq:
                    seq.append(k)
        seq_supp = []
        for m in re.finditer(
            r"Tables?[~ ]S\d+(?:\s*(?:,|and|to|--)\s*(?:Table[~ ])?S\d+)*", supp_prose
        ):
            seq_supp += [int(g) for g in re.findall(r"S(\d+)", m.group(0))]
        oob = [k for k in seq if k < 1 or k > len(slabs)]
        uncited = [i + 1 for i in range(len(slabs)) if i + 1 not in seq and i + 1 not in seq_supp]
        if oob:
            nsupp += len(oob)
            print(
                "     X points at a supplementary table that does not exist: %s (there are %d)"
                % (oob, len(slabs))
            )
        if uncited:
            nsupp += len(uncited)
            print(
                "     X %d supplementary tables are not mentioned in the text: %s"
                % (len(uncited), ", ".join("S%d (%s)" % (i, slabs[i - 1]) for i in uncited))
            )
        if seq != sorted(seq):
            nsupp += 1
            print(
                "     X supplementary table numbering order differs from the order of appearance: %s"
                % seq
            )
        if not oob and not uncited and seq == sorted(seq):
            print(
                "     %d supplementary tables - all mentioned and in numbering order" % len(slabs)
            )
    nbad += nsupp

    # ---------------------------------------------------------------- 7b-2
    # Supplementary **figures** follow the same rule as the tables. The main text
    # points at them with the text "Additional file 1: Figure S<n>", so the figure
    # order in supplementary.tex is the S numbering. On 2026-10-26 the supplementary figures grew from 1 to 3.
    nsfig = 0
    print("")
    print("supplementary figure numbering check")
    q = os.path.join(MAN, "supplementary.tex")
    if os.path.exists(q):
        raw = io.open(q, encoding="utf-8", errors="replace").read()
        nocom = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in raw.split("\n"))
        blocks = re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", nocom, re.S)
        flabs = []
        for b in blocks:
            mm = re.search(r"\\label\{(fig:[^}]+)\}", b)
            if mm:
                flabs.append(mm.group(1))
        seqf = []
        for mm in re.finditer(
            r"Figures?[~ ]S\d+(?:\s*(?:,|and|to|--)\s*(?:Figure[~ ])?S\d+)*", prose
        ):
            for g in re.findall(r"S(\d+)", mm.group(0)):
                k = int(g)
                if k not in seqf:
                    seqf.append(k)
        seqf_supp = []
        for mm in re.finditer(
            r"Figures?[~ ]S\d+(?:\s*(?:,|and|to|--)\s*(?:Figure[~ ])?S\d+)*", supp_prose
        ):
            seqf_supp += [int(g) for g in re.findall(r"S(\d+)", mm.group(0))]
        oobf = [k for k in seqf if k < 1 or k > len(flabs)]
        unc = [i + 1 for i in range(len(flabs)) if i + 1 not in seqf and i + 1 not in seqf_supp]
        if oobf:
            nsfig += len(oobf)
            print(
                "     X points at a supplementary figure that does not exist: %s (there are %d)"
                % (oobf, len(flabs))
            )
        if unc:
            nsfig += len(unc)
            print(
                "     X %d supplementary figures are not mentioned in the text: %s"
                % (len(unc), ", ".join("S%d (%s)" % (i, flabs[i - 1]) for i in unc))
            )
        if seqf != sorted(seqf):
            nsfig += 1
            print(
                "     X supplementary figure numbering order differs from the order of appearance: %s"
                % seqf
            )
        if not oobf and not unc and seqf == sorted(seqf):
            print(
                "     %d supplementary figures - all mentioned and in numbering order" % len(flabs)
            )
    nbad += nsfig

    # ---------------------------------------------------------------- 7c
    # Is there no cross-document \\ref.
    # Why - the main text and the supplement are separate documents. A supplementary
    # table's footnote pointing at a main table with \\ref prints ?? in the compiled
    # output. Moving 12 tables to the supplement on 2026-10-24 did that in 11 places.
    nx = 0
    print("")
    print("cross-document reference check")
    labs = {}
    for d in ("tables_main.tex", "tables_supp.tex", "figures.tex"):
        q = os.path.join(MAN, d)
        if os.path.exists(q):
            labs[d] = set(
                re.findall(r"\\label\{((?:tab|fig):[^}]+)\}", io.open(q, encoding="utf-8").read())
            )
    own = {
        "tables_main.tex": labs.get("tables_main.tex", set()) | labs.get("figures.tex", set()),
        "tables_supp.tex": labs.get("tables_supp.tex", set()),
    }
    for d, mine in own.items():
        q = os.path.join(MAN, d)
        if not os.path.exists(q):
            continue
        txt = io.open(q, encoding="utf-8").read()
        for m in re.finditer(r"\\ref\{((?:tab|fig):[^}]+)\}", txt):
            if m.group(1) not in mine:
                nx += 1
                print("     X %s \\ref s %s in another document" % (d, m.group(1)))
    if not nx:
        print("     every \\ref in a table footnote points inside the same document")
    nbad += nx

    # ---------------------------------------------------------------- 8
    # Does a table's column count match its format.
    # Why - tab:mondrian's format read "llllccccc"[:10]. That string is 9 characters,
    # so the slice returned 9 columns while the rows had 10, and LaTeX stopped with
    # "Extra alignment tab" (confirmed 2026-10-23). Counting the format and the rows
    # together removes the need to look.
    ncol = 0
    print("")
    print("table column count check")
    for d in ("tables_main.tex", "tables_supp.tex"):
        q = os.path.join(MAN, d)
        if not os.path.exists(q):
            continue
        t = io.open(q, encoding="utf-8").read()
        for m in re.finditer(
            r"\\label\{(tab:[^}]+)\}.*?\\begin\{tabular\}(.*?)\\end\{tabular\}",
            t,
            re.S,
        ):
            lab, rest = m.group(1), m.group(2)
            # A tabular's column format nests braces (@{}llll@{}). Without counting the
            # depth to pull it out, it breaks off at the @{.
            k, depth, end = rest.index("{"), 0, -1
            for j in range(k, len(rest)):
                if rest[j] == "{":
                    depth += 1
                elif rest[j] == "}":
                    depth -= 1
                    if depth == 0:
                        end = j
                        break
            spec, body = rest[k + 1 : end], rest[end + 1 :]
            # Count the columns in the format. @{..} >{..} <{..} are not columns, and
            # p{..} m{..} b{..} and a newcolumntype such as P{..} are one column each.
            s = re.sub(r"[@><]\{[^}]*\}", "", spec)
            s = re.sub(r"[A-Za-z]\{[^}]*\}", "X", s)
            want = len(re.sub(r"[|\s]", "", s))
            for line in body.split("\n"):
                line = line.strip()
                if not line.endswith("\\\\"):
                    continue
                # \multicolumn{n} occupies n columns.
                spans = [int(x) for x in re.findall(r"\\multicolumn\{(\d+)\}", line)]
                got = line.count("&") + 1 + sum(n - 1 for n in spans)
                if got != want:
                    ncol += 1
                    print(
                        "     X %-14s format %d columns / row %d columns  %s"
                        % (lab, want, got, line[:46])
                    )
                    break
    if ncol == 0:
        print("     every table has as many columns as its format")
    nbad += ncol

    # ---------------------------------------------------------------- 9
    # Is any non-English text left in the body.
    # Why - the tables are built from the result CSVs by src/make_tables.py, and
    # those CSVs' labels were once not English. One label missing from the
    # translation dictionary printed straight into the English submission - 10 lines
    # of the supplementary tables were like that (2026-10-23). Comments are not
    # counted.
    nko = 0
    print("")
    print("body non-English text check")
    for d in DOCS + ["tables_main.tex", "tables_supp.tex", "figures.tex", "supplementary.tex"]:
        q = os.path.join(MAN, d)
        if not os.path.exists(q):
            continue
        lines = io.open(q, encoding="utf-8").read().split("\n")
        for i, line in enumerate(lines, 1):
            bare = re.sub(r"(?<!\\)%.*$", "", line)
            if re.search(r"[\uac00-\ud7a3]", bare):
                nko += 1
                print("     X %s:%d  %s" % (d, i, bare.strip()[:70]))
    if nko == 0:
        print("     no non-English text outside the comments")
    nbad += nko

    print("")
    print("%d stale numbers in total   %d uncited figures" % (nbad, nfig))
    # A figure citation is a question of manuscript completeness, not a code defect.
    # Adding it to the failure count made every document regeneration end on red
    # throughout the writing, and that builds the habit of ignoring failures (fixed
    # 2026-10-22). It is printed visibly but does not touch the exit code. It goes on the pre-submission checklist.
    if nfig:
        print("  ^ close this before submission - a figure the text does not point at")
        print(
            "    is flagged by the editorial office. It is a manuscript problem, not a code problem."
        )
    if nbad:
        print("the manuscript is wrong - correct the manuscript, not the results.")
    return 1 if nbad else 0


if __name__ == "__main__":
    sys.exit(main())
