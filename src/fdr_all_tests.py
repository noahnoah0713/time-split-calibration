"""Bring every test left out of the §15 families back in - limitation 19.

Why this is needed
------------------
Limitation 19 reads:

    "The p-values of §12.2 and §13.5 belong to none of the families of §15
     (§15.1-4). The evidence in those two sections is therefore used as an
     effect size (the ECE ratio), with the p as support only."

'Not in a family, so used as support only' is an evasion. The referee asks
why those p-values alone were left outside the correction. So they are
brought in rather than left out, and what survives is counted. The aim is
not to keep the significance but to see whether the conclusion changes.

What is brought in
------------------
    §12.2  permutation test of the reversed time split  (reverse_split.csv)
    §13.5  permutation tests of non-temporal splits     (shift_matched_split.csv)
    §11.1  one-sided z for Mondrian conformal per-class coverage
           (mondrian_conformal.csv - the z is turned into a normal-approximation p)

The negative control rows (R. random in §13.5, the forward reference in
§12.2) are brought in as well. A larger family makes the correction more
conservative, so including them works against the result.

Three family structures
-----------------------
    existing  families 1, 2 and 3 of §15 (the reference, left as they are)
    F4        a new family of the tests that were left out
    F0        the three existing families and F4 as one family (the most conservative)

No model is refitted - only the stored p and z values are used.

Usage
-----
    python src/fdr_all_tests.py

Output
------
    results/fdr_all_tests.csv
    results/fdr_all_tests_summary.txt
"""

import math
import os
from pathlib import Path

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
ALPHA = 0.05
# the sections brought in - the output order is fixed.
SECS = ("§11.1", "§12.2", "§13.5", "§18", "§21", "§24")


class _Log(object):
    def __init__(self):
        self.lines = []

    def __call__(self, m=""):
        print(m, flush=True)
        self.lines.append(str(m))

    def save(self, path):
        Path(path).write_text("\n".join(self.lines) + "\n", encoding="utf-8")


log = _Log()


def bh(ps):
    """Benjamini-Hochberg q - the same implementation as bh() in verify9.py."""
    n = len(ps)
    idx = sorted(range(n), key=lambda i: ps[i])
    q = [0.0] * n
    prev = 1.0
    for r in range(n, 0, -1):
        i = idx[r - 1]
        v = min(prev, ps[i] * n / r)
        q[i] = v
        prev = v
    return q


def norm_sf(z):
    """P(Z > z), computed with erfc rather than scipy."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def cv(n):
    return pd.read_csv(os.path.join(RES, n))


def collect():
    """The tests to bring in: (section, dataset, test name, p, note)."""
    rows = []
    rs = cv("reverse_split.csv")
    for _, r in rs.iterrows():
        if r.p_phipson_smyth != r.p_phipson_smyth:
            continue
        rows.append(
            (
                "§12.2",
                str(r.dataset),
                "%s %s" % (str(r.direction), str(r.setting)),
                float(r.p_phipson_smyth),
                "%d permutations" % int(r.n_rep_valid),
            )
        )
    sm = cv("shift_matched_split.csv")
    for _, r in sm.iterrows():
        if r.p_phipson_smyth != r.p_phipson_smyth:
            continue
        rows.append(
            (
                "§13.5",
                str(r.dataset),
                str(r.split),
                float(r.p_phipson_smyth),
                "%d permutations" % int(r.n_rep_valid),
            )
        )
    for fn, sec, labs in (
        ("concept_shift.csv", "§18", ("arm",)),
        ("applicability_domain.csv", "§21", ("stratum",)),
        ("label_threshold.csv", "§24", ("label_def", "setting")),
    ):
        t = cv(fn)
        for _, r in t.iterrows():
            if r.p_phipson_smyth != r.p_phipson_smyth:
                continue
            rows.append(
                (
                    sec,
                    str(r.dataset),
                    " ".join(str(r[c]) for c in labs),
                    float(r.p_phipson_smyth),
                    "%d permutations" % int(r.n_rep_valid),
                )
            )
    md = cv("mondrian_conformal.csv")
    md = md[md.arm.str.startswith("A.")]
    for _, r in md.iterrows():
        tgt = 1.0 - float(r.alpha)
        for cls, ck, nk in (("positive", "cov_pos", "n_pos"), ("negative", "cov_neg", "n_neg")):
            n = float(r[nk])
            if n <= 0:
                continue
            se = (tgt * (1 - tgt) / n) ** 0.5
            z = (float(r[ck]) - tgt) / se
            rows.append(
                (
                    "§11.1",
                    str(r.dataset),
                    "%s %.0f%% target %s-class coverage" % (str(r.method), tgt * 100, cls),
                    norm_sf(-z),
                    "one-sided z=%+.2f n=%d" % (z, int(n)),
                )
            )
    return rows


def main():
    log("Bringing every test left out of the §15 families back in - limitation 19")
    log("No model is refitted. Only the stored p and z values are used. alpha = %.2f" % ALPHA)
    log("")

    mc = cv("multiple_comparison_correction.csv")
    new = collect()
    log(
        "%d tests brought in (%s), %d existing -> %d in total"
        % (
            len(new),
            " · ".join("%s %d" % (sc, sum(1 for x in new if x[0] == sc)) for sc in SECS),
            len(mc),
            len(new) + len(mc),
        )
    )
    log("")

    # ---- F4 - the tests that were left out
    q4 = bh([x[3] for x in new])

    # ---- F0 - everything in one family
    all_p = list(mc.p) + [x[3] for x in new]
    all_lab = [
        ("%s" % r.family, str(r.dataset), str(r.test), float(r.p), "seen") for _, r in mc.iterrows()
    ] + [(x[0], x[1], x[2], x[3], x[4]) for x in new]
    q0 = bh(all_p)

    out = []
    for i, (fam, ds, name, p, note) in enumerate(all_lab):
        is_new = i >= len(mc)
        out.append(
            dict(
                source=fam,
                dataset=ds,
                test=name,
                p=p,
                note=note,
                newly_included=is_new,
                q_existing=(float(mc.q_BH.iloc[i]) if not is_new else float("nan")),
                q_F4=(q4[i - len(mc)] if is_new else float("nan")),
                q_F0=q0[i],
                sig_existing=(bool(mc.significant_after_FDR.iloc[i]) if not is_new else None),
                sig_F4=((q4[i - len(mc)] <= ALPHA) if is_new else None),
                sig_F0=bool(q0[i] <= ALPHA),
            )
        )
    d = pd.DataFrame(out)
    d.to_csv(os.path.join(RES, "fdr_all_tests.csv"), index=False)

    # ---- table 1: the new family F4
    log("=" * 112)
    log("F4 - the family of tests that were left out (%d)" % len(new))
    log("=" * 112)
    log(
        "%-7s %-9s %-44s %9s %9s %9s %6s"
        % ("section", "dataset", "test", "p", "q (F4)", "q (F0)", "significant in F4")
    )
    log("-" * 112)
    g = d[d.newly_included].sort_values("p")
    for _, r in g.iterrows():
        log(
            "%-7s %-9s %-44s %9.4f %9.4f %9.4f %6s"
            % (
                r.source,
                r.dataset,
                r.test[:44],
                r.p,
                r.q_F4,
                r.q_F0,
                "yes" if r.sig_F4 else "no",
            )
        )
    log("")

    # ---- table 2: do the existing conclusions survive F0?
    log("=" * 112)
    log("F0 - what happens to the %d existing conclusions when everything is one family" % len(mc))
    log("=" * 112)
    old = d[~d.newly_included].copy()
    # The sig_existing column takes None on the new rows and becomes object dtype.
    # The ~ operator then acts as integer complement and the count came out negative (2026-10-20).
    old["sig_existing"] = old.sig_existing.astype(bool)
    old["sig_F0"] = old.sig_F0.astype(bool)
    flip = old[old.sig_existing & ~old.sig_F0]
    gain = old[~old.sig_existing & old.sig_F0]
    log("%-22s %-44s %9s %9s %9s" % ("family", "test", "p", "q (existing)", "q (F0)"))
    log("-" * 112)
    for _, r in old[old.sig_existing].sort_values("p").iterrows():
        log(
            "%-22s %-44s %9.4f %9.4f %9.4f%s"
            % (
                r.source,
                ("%s %s" % (r.dataset, r.test))[:44],
                r.p,
                r.q_existing,
                r.q_F0,
                "" if r.sig_F0 else "   <- significance lost",
            )
        )
    log("")
    log(
        "  of the %d significant under the existing families, %d lose significance under F0"
        % (int(old.sig_existing.sum()), len(flip))
    )
    log(
        "  of the %d not significant under the existing families, %d become significant under F0"
        % (int((~old.sig_existing).sum()), len(gain))
    )
    log("")

    # ---- verdict
    log("=" * 112)
    log("verdict")
    log("=" * 112)
    _n4 = int(g.sig_F4.sum())
    log(
        "1. Correcting the %d tests that were left out as one family leaves %d significant (alpha=%.2f)."
        % (len(new), _n4, ALPHA)
    )
    for src in SECS:
        _a = g[g.source == src]
        log(
            "   %s - %d of %d significant%s"
            % (
                src,
                len(_a),
                int(_a.sig_F4.sum()),
                (
                    " (%s)"
                    % ", ".join(
                        "%s %s" % (r.dataset, r.test[:30]) for _, r in _a[_a.sig_F4].iterrows()
                    )
                    if int(_a.sig_F4.sum())
                    else ""
                ),
            )
        )
    log("")
    log(
        "2. Pooling everything into one family (F0, %d tests) leaves the existing conclusions %s."
        % (
            len(all_p),
            (
                "unchanged"
                if len(flip) == 0
                else "with %d losing significance - %s"
                % (
                    len(flip),
                    ", ".join("%s %s" % (r.dataset, r.test[:30]) for _, r in flip.iterrows()),
                )
            ),
        )
    )
    log("")
    # §11.1 carries two procedures at once. The negative-class z of the marginal
    # procedure is the collapse §11 already reported, so it is strongly significant,
    # while the new claim is the Mondrian one. Pooling them would make the new claim read as significant.
    _mon = g[(g.source == "§11.1") & g.test.str.startswith("Mondrian")]
    _mar = g[(g.source == "§11.1") & g.test.str.startswith("marginal")]
    log("3. §11.1 carries two procedures and has to be read separately.")
    log(
        "   marginal: %d of %d significant (this is the coverage collapse §11 already reported)."
        % (len(_mar), int(_mar.sig_F4.sum()))
    )
    log(
        "   Mondrian: %d of %d significant%s"
        % (
            len(_mon),
            int(_mon.sig_F4.sum()),
            (
                "."
                if int(_mon.sig_F4.sum())
                else " - **the shortfall left after adding a per-class guarantee is not "
                "significant after FDR correction**. So the evidence in §11.1 is the effect "
                "size (the coverage shortfall), with z as support only."
            ),
        )
    )
    log("")
    # sensitivity - dropping the marginal rows (a smaller family, and the help of their small p disappears)
    _sub = [x for x in new if not (x[0] == "§11.1" and x[2].startswith("marginal"))]
    _qs = bh([x[3] for x in _sub])
    _mon2 = [(x, q) for x, q in zip(_sub, _qs) if x[0] == "§11.1" and x[2].startswith("Mondrian")]
    log(
        "   sensitivity - dropping the §11.1 marginal rows (what §11 already reported) from the "
        "family leaves %d tests and a Mondrian q of %s. Under either structure, %s."
        % (
            len(_sub),
            " / ".join("%.4f" % q for _x, q in sorted(_mon2, key=lambda t: t[1])[:4]),
            (
                "none becomes significant"
                if all(q > ALPHA for _x, q in _mon2)
                else "some become significant"
            ),
        )
    )
    log("")
    log(
        "4. Limitation 19 closes here - the tests that were left out were brought in "
        "rather than dropped, and what survives is recorded."
    )
    log("")
    log("saved: %s" % os.path.join(RES, "fdr_all_tests.csv"))
    log.save(os.path.join(RES, "fdr_all_tests_summary.txt"))


if __name__ == "__main__":
    main()
