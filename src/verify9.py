"""Exhaustive verification of the report (RESULTS_REPORT.md).

1. whether every number in the document with 4 or more decimals is accounted for by a results/ source or a recomputation
2. table structure (column counts agree, separator present)
3. section-number continuity and resolution of the §n.m references
4. every BH q value of §15 recomputed from full-precision p and compared
5. no unsubstituted format specifiers (%s and the like), no nan, no empty cells
6. whether re-running the generator gives a byte-identical file (detecting manual edits)

    python src/verify9.py
"""

import glob
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import pandas as pd


def _find_root():
    """The project root = the parent directory of the src/ this file is in.
    It works wherever the repository is kept. FDA_ROOT overrides it."""
    import os as _o

    r = _o.environ.get("FDA_ROOT") or _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
    r = _o.path.abspath(_o.path.expanduser(r))
    if not (_o.path.isdir(_o.path.join(r, "results")) and _o.path.isdir(_o.path.join(r, "src"))):
        raise SystemExit("project root not found (it has to hold results/ and src/): %s" % r)
    return r


ROOT = _find_root()
DOC = os.path.join(ROOT, "RESULTS_REPORT.md")
RES = os.path.join(ROOT, "results")
ND = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)

fails = []


def chk(c, m):
    if not c:
        fails.append(m)


s = io.open(DOC, encoding="utf-8").read()
s0_doc = s
body = re.sub(r"```.*?```", " ", s, flags=re.S)
lines = s.split("\n")

# ---- 1. formats and missing values --------------------------------------
for pat, name in [
    (r"%[sdf]", "unsubstituted format"),
    (r"\bnan\b", "nan"),
    (r"\bNone\b", "None"),
    (r"\bNaN\b", "NaN"),
    (r"�", "U+FFFD"),
]:
    m = re.search(pat, body)
    chk(
        m is None, "%s found: %r" % (name, body[max(0, m.start() - 50) : m.end() + 30] if m else "")
    )
chk("\t" not in s, "tab character present")
chk("\n\n\n\n" not in s, "four blank lines in a row")

# ---- 2. table structure -------------------------------------------------
i = ntab = 0
while i < len(lines):
    if (
        lines[i].startswith("|")
        and i + 1 < len(lines)
        and re.match(r"^\|[\s\-:|]+\|$", lines[i + 1])
    ):
        ntab += 1
        n = lines[i].count("|")
        j = i
        while j < len(lines) and lines[j].startswith("|"):
            chk(
                lines[j].count("|") == n,
                "table column count disagrees in %d rows: %s" % (j + 1, lines[j][:70]),
            )
            j += 1
        chk(j - i >= 3, "the table has no data rows (%d rows)" % (i + 1))
        i = j
    else:
        if lines[i].startswith("|") and not re.match(r"^\|[\s\-:|]+\|$", lines[i]):
            prev_tab = i > 0 and lines[i - 1].startswith("|")
            chk(prev_tab, "table row %d without a separator: %s" % (i + 1, lines[i][:60]))
        i += 1

# ---- 3. section numbers and references ----------------------------------
secs = [int(m.group(1)) for m in re.finditer(r"^## (\d+)\. ", s, re.M)]
chk(secs == list(range(1, len(secs) + 1)), "section numbers not contiguous: %s" % secs)
subs = {}
for m in re.finditer(r"^### (\d+)\.(\d+) ", s, re.M):
    subs.setdefault(int(m.group(1)), []).append(int(m.group(2)))
for sec, got in subs.items():
    chk(got == list(range(1, len(got) + 1)), "§%d subsections not contiguous: %s" % (sec, got))
have = set("%d" % x for x in secs) | set("%d.%d" % (a, b) for a, bs in subs.items() for b in bs)
for m in re.finditer(r"§(\d+(?:\.\d+)?)", s):
    chk(m.group(1) in have, "unresolved reference §%s" % m.group(1))
chk(len(secs) >= 19, "only %d sections" % len(secs))


# ---- 4. §15 BH recomputation --------------------------------------------
def bh(ps):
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


mc = pd.read_csv(os.path.join(RES, "multiple_comparison_correction.csv"))
for fam, g in mc.groupby("family"):
    q = bh(list(g.p))
    for (_, r), qq in zip(g.iterrows(), q):
        chk(
            abs(round(qq, 10) - round(r.q_BH, 10)) < 1e-9,
            "%s %s q recomputed %.6f != file %.6f" % (fam, r.test, qq, r.q_BH),
        )
        # make_report.py prints the exact class name fixed in §14.1 (2026-10-01).
        _tn = r.test.replace(
            "ATC L (antineoplastic)", "ATC L (antineoplastic and immunomodulating)"
        )
        chk(
            "| %s | %s | %.4f | " % (r.dataset, _tn, r.p) in s
            or "| %s | %s | %.4f |" % (r.dataset, _tn, r.p) in s.replace("**", ""),
            "§15 has no %s / %s row" % (r.dataset, _tn),
        )
ep = pd.read_csv(os.path.join(RES, "era_permutation.csv"))
era_p = float(ep.p_phipson_smyth.iloc[0])
chk(abs(era_p - 1 / 2001) < 1e-15, "the era classifier's p is not 1/2001")
chk(
    int(ep.n_perm.iloc[0]) == 2000 and int(ep.n_perm.iloc[1]) == 2000,
    "the permutation count is not 2000",
)
g1 = list(mc[mc.family == "1_primary"].p)
g2 = list(mc[mc.family == "2_prevalence_control"].p)
g3 = list(mc[mc.family == "3_exploratory_subgroup"].p)
for nm, base, want in (("family 1", g1, None), ("family 2", g2, None), ("family 3", g3, None)):
    qq = bh(base + [era_p, era_p])[len(base)]
    chk(
        ("q = %.4f" % qq) in s or ("%.4f" % qq) in s,
        "%s folded-in q %.4f is not in the document" % (nm, qq),
    )

# ---- 5. traceability of the numbers ------------------------------------
tok = set()
for f in sorted(glob.glob(os.path.join(RES, "*.csv"))):
    try:
        d = pd.read_csv(f)
    except Exception as e:
        fails.append("failed to read CSV %s: %s" % (os.path.basename(f), e))
        continue
    for c in d.columns:
        col = pd.to_numeric(d[c], errors="coerce").dropna()
        for v in col:
            tok.add(repr(float(v)))
            for nd in ND:
                tok.add("%.*f" % (nd, v))
                tok.add("%.*f" % (nd, v * 100))
for f in sorted(glob.glob(os.path.join(RES, "*.txt"))):
    t = io.open(f, encoding="utf-8", errors="replace").read()
    for m in re.finditer(r"\d+\.\d+", t):
        c = m.group(0)
        tok.add(c)
        try:
            v = float(c)
        except ValueError:
            continue
        for nd in ND:
            tok.add("%.*f" % (nd, v))


def derived():
    out = {}
    bc = pd.read_csv(os.path.join(RES, "baseline_cv_per_fold.csv"))
    pc = pd.read_csv(os.path.join(RES, "prevalence_control.csv"))
    mn = pd.read_csv(os.path.join(RES, "matched_n_control.csv"))
    r3 = pd.read_csv(os.path.join(RES, "brier_decomposition_r3.csv"))
    bd = pd.read_csv(os.path.join(RES, "brier_decomposition.csv"))
    cens = pd.read_csv(os.path.join(RES, "censoring_results.csv"))
    rec = pd.read_csv(os.path.join(RES, "recalibration_results.csv"))
    ys = pd.read_csv(os.path.join(RES, "year_sensitivity.csv"))
    gr = pd.read_csv(os.path.join(RES, "grid_calibration.csv"))
    ster = pd.read_csv(os.path.join(RES, "stereo_sensitivity.csv"))
    seed = pd.read_csv(os.path.join(RES, "seed_sensitivity.csv"))
    binn = pd.read_csv(os.path.join(RES, "ece_binning_sensitivity.csv"))
    rob = pd.read_csv(os.path.join(RES, "robustness_models.csv"))
    tie = pd.read_csv(os.path.join(RES, "tiebreak_sensitivity.csv"))
    aa = pd.read_csv(os.path.join(RES, "atc_audit.csv"))
    # permutation bounds
    for n in (201, 1001, 2001):
        out["bound 1/%d" % n] = 1.0 / n
    # §7: the uncertainty row comes from a different run, so the Murphy identity in the random
    # column does not close exactly. That 'value it does not close to' and the difference are written into the text (2026-10-01).
    conf = pd.read_csv(os.path.join(RES, "conformal_prediction.csv"))
    for d in ("DILIrank", "DICTrank"):
        b = bd[bd.dataset == d].iloc[0]
        u = r3[(r3.dataset == d) & (r3.baseline.str.startswith("R1"))].iloc[0]
        imp = b.reliability_random_mean - b.resolution_random_mean + u.unc_random
        out["%s random identity sum" % d] = imp
        out["%s random identity disagreement" % d] = abs(b.brier_random_mean - imp)
    # §13.5: the per-split prevalence shift and the ratio-against-predictor Spearman correlations (2026-10-02).
    sm9 = pd.read_csv(os.path.join(RES, "shift_matched_split.csv"))
    for _, r9 in sm9.iterrows():
        out["%s %s prevalence shift" % (r9.dataset, r9.split)] = (
            r9.pos_rate_test - r9.pos_rate_train
        )

    def _sp(a, b):
        a = pd.Series(a).rank().to_numpy(dtype=float)
        b = pd.Series(b).rank().to_numpy(dtype=float)
        a = a - a.mean()
        b = b - b.mean()
        den = ((a * a).sum() * (b * b).sum()) ** 0.5
        return float((a * b).sum() / den) if den else float("nan")

    # §17.2: the V0->V2 held-out swap effect and the size/composition shares against V2 (2026-10-04).
    dj9 = pd.read_csv(os.path.join(RES, "disjoint_subset.csv"))
    _dc = {
        v: dj9[(dj9.dataset == "DICTrank") & (dj9.variant == v)].iloc[0]
        for v in ("V0", "V1", "V1c", "V2")
    }
    _sw = _dc["V2"].auroc - _dc["V0"].auroc
    _sz = _dc["V2"].auroc - _dc["V1c"].auroc
    _cp = _dc["V1c"].auroc - _dc["V1"].auroc
    out["§17.2 held-out swap"] = _sw
    out["§17.2 size share"] = _sz
    out["§17.2 composition share"] = _cp
    out["§17.2 size share %"] = _sz / (_sz + _cp) * 100
    out["§17.2 composition share %"] = _cp / (_sz + _cp) * 100
    # §15: the smallest family-3 q when BH is re-run on the printed four-digit p (2026-10-04).
    mc9 = pd.read_csv(os.path.join(RES, "multiple_comparison_correction.csv"))
    _g9 = mc9[mc9.family == "3_exploratory_subgroup"].sort_values("p")
    _p9 = [float("%.4f" % x) for x in _g9.p]
    _m9 = len(_p9)
    _q9 = [0.0] * _m9
    _r9 = 1.0
    for _k in range(_m9, 0, -1):
        _r9 = min(_r9, _p9[_k - 1] * _m9 / _k)
        _q9[_k - 1] = _r9
    out["§15 smallest family-3 q on printed p"] = min(_q9)
    out["§13.5 rho shift AUC"] = _sp(sm9.shift_auc, sm9.ece_ratio)
    out["§13.5 rho prevalence shift"] = _sp(
        (sm9.pos_rate_test - sm9.pos_rate_train).abs(), sm9.ece_ratio
    )
    # §11: how far DICTrank's 90% random coverage falls below nominal (2026-10-01).
    _c = conf[(conf.dataset == "DICTrank") & (conf.alpha == 0.1)].iloc[0]
    out["DICTrank conf90 random shortfall from nominal"] = 0.90 - _c.marginal_coverage_random
    for d in ("DILIrank", "DICTrank"):
        gb = bc[bc.dataset == d]
        T = gb[gb.split == "temporal"].iloc[0]
        for sp in ("random_cv", "scaffold_cv"):
            gg = gb[gb.split == sp]
            out["%s %s AUROC mean" % (d, sp)] = gg.AUROC.mean()
            out["%s %s AUROC SD" % (d, sp)] = gg.AUROC.std(ddof=1)
            out["%s %s ECE mean" % (d, sp)] = gg.ECE.mean()
            out["%s %s ECE SD" % (d, sp)] = gg.ECE.std(ddof=1)
            out["%s %s ECE ratio" % (d, sp)] = T.ECE / gg.ECE.mean()
        out["%s scaffold-random AUROC difference" % d] = (
            gb[gb.split == "scaffold_cv"].AUROC.mean() - gb[gb.split == "random_cv"].AUROC.mean()
        )
        # the ECE excess, what remains, and the share removed
        Tr = pc[(pc.dataset.str.startswith(d)) & (pc.setting.str.startswith("T"))].iloc[0]
        R1 = pc[(pc.dataset.str.startswith(d)) & (pc.setting.str.startswith("R1"))].iloc[0]
        R3r = pc[(pc.dataset.str.startswith(d)) & (pc.setting.str.startswith("R3"))].iloc[0]
        ex, rm = Tr.ECE - R1.ECE, Tr.ECE - R3r.ECE
        out["%s excess" % d] = ex
        out["%s remaining" % d] = rm
        out["%s share removed" % d] = (ex - rm) / ex * 100
        # z
        for b in ("R1", "R2", "R3"):
            r = mn[(mn.dataset == d) & (mn.baseline == b)].iloc[0]
            out["%s %s z_old" % (d, b)] = (r.ece_T_full - r.ece_ctrl) / r.ece_ctrl_sd
            out["%s %s z_new" % (d, b)] = (r.ece_T_matched - r.ece_ctrl) / r.ece_ctrl_sd
            dfull = mn[(mn.dataset == d) & (mn.baseline == "R1")].delta_T_matched.iloc[0]
            out["%s %s δ_old" % (d, b)] = dfull - r.delta_ctrl
            out["%s %s δ_new" % (d, b)] = r.delta_T_matched - r.delta_ctrl
            out["%s %s share difference" % (d, b)] = r.share_new - r.share_old
        # Brier-related
        b_ = bd[bd.dataset == d].iloc[0]
        out["%s calibration/discrimination ratio" % d] = b_.d_reliability_A / b_.d_resolution_A
        out["%s bootstrap above 100" % d] = b_.frac_boot_over_100 * 100
        for k in ("resolution", "reliability", "brier"):
            out["%s %s difference" % (d, k)] = b_["%s_temporal" % k] - b_["%s_random_mean" % k]
        out["%s unc difference" % d] = (
            r3[(r3.dataset == d)].unc_temporal.iloc[0] - r3[(r3.dataset == d)].unc_random.iloc[0]
        )
        for b in ("R2", "R3"):
            rr = r3[(r3.dataset == d) & (r3.baseline.str.startswith(b))].iloc[0]
            out["%s %s 2-term 3-term difference" % (d, b)] = abs(
                rr.share2_reliability - rr.share3_reliability
            )
        # the lean
        cal = pd.read_csv(os.path.join(RES, "calibration_results.csv"))
        for st in ("random", "temporal"):
            rr = cal[(cal.dataset.str.startswith(d)) & (cal.setting == st)].iloc[0]
            out["%s %s lean" % (d, st)] = rr.mean_pred - rr.prevalence
            out["%s %s BalAcc improvement" % (d, st)] = rr["BalAcc@best"] - rr["BalAcc@0.5"]
            out["%s %s MCC improvement" % (d, st)] = rr["MCC@best"] - rr["MCC@0.5"]
        # recalibration recovery
        g = rec[rec.dataset.str.startswith(d)]
        a = g[g.method.str.startswith("A.")].iloc[0]
        e = g[g.method.str.startswith("E.")].iloc[0]
        for _, rr in g.iterrows():
            out["%s %s recovery" % (d, rr.method)] = (a.ECE - rr.ECE) / (a.ECE - e.ECE) * 100
        # censoring
        gc = cens[cens.dataset.str.startswith(d)]
        base = gc[gc.exp.str.startswith("reference")].iloc[0]
        for _, rr in gc.iterrows():
            out["%s %s against the baseline" % (d, rr.exp)] = base.gap - rr.gap
        cut = gc[gc.exp.str.startswith("cut")].gap.min()
        out["%s censoring reduction" % d] = (base.gap - cut) / base.gap * 100
        out["%s weighting largest difference" % d] = abs(
            gc[gc.exp.str.startswith("weight")].gap - base.gap
        ).max()
        # year-sensitivity spreads
        gy = ys[ys.dataset == d]
        b0 = gy[gy.scenario.str.startswith("S0")].iloc[0]
        out["%s year ratio spread" % d] = (gy.ece_ratio - b0.ece_ratio).abs().max()
        out["%s year share spread" % d] = (
            (gy.pct_from_reliability - b0.pct_from_reliability).abs().max()
        )
        out["%s S0 ratio (20-repeat denominator)" % d] = T.ECE / b0.ECE_random_mean
        out["%s grid R1 ratio" % d] = T.ECE / gr[gr.dataset == d].r1_ece_random.iloc[0]
        for b in ("R1", "R2", "R3"):
            out["%s %s ratio (full precision)" % (d, b)] = (
                T.ECE
                / pc[(pc.dataset.str.startswith(d)) & (pc.setting.str.startswith(b))].ECE.iloc[0]
            )
        # seed, binning, grid and tie ranges
        gs = seed[seed.dataset == d]
        for k in ("auroc", "ece"):
            out["%s seed %s mean" % (d, k)] = gs[k].mean()
            out["%s seed %s SD" % (d, k)] = gs[k].std(ddof=1)
        gt = tie[tie.dataset == d]
        for exp in ("E1", "E2"):
            ge = gt[gt.experiment.str.startswith(exp)]
            for k in ("conf90_marginal", "conf80_marginal", "rec_B", "rec_C", "auroc"):
                out["%s %s %s spread" % (d, exp, k)] = ge[k].max() - ge[k].min()
        # ATC L positive rates
        at = aa[(aa.dataset == d) & (aa.approval_year >= 2010)]
        out["%s L positive rate" % d] = at[at.atc1 == "L"].y.mean() * 100
        out["%s non-L positive rate" % d] = at[at.atc1 != "L"].y.mean() * 100
    # Tanimoto
    t = pd.read_csv(os.path.join(RES, "temporal_detail.csv")).nn_tanimoto
    out["Tanimoto median"] = t.median()
    out["Tanimoto mean"] = t.mean()
    out["Tanimoto <0.4 share"] = (t < 0.4).mean() * 100
    # BH extensions
    fam = g1 + g2 + g3 + [era_p, era_p]
    for i, q in enumerate(bh(fam)):
        out["22-test q %d" % i] = q
    r3p = float(mn[(mn.dataset == "DICTrank") & (mn.baseline == "R3")].p_old.iloc[0])
    r3n = float(mn[(mn.dataset == "DICTrank") & (mn.baseline == "R3")].p_new.iloc[0])
    famm = [r3n if abs(x - r3p) < 1e-15 else x for x in fam]
    for i, q in enumerate(bh(famm)):
        out["22-test matched q %d" % i] = q
    for nm, base in (("family 1", g1), ("family 2", g2), ("family 3", g3)):
        for i, q in enumerate(bh(base + [era_p, era_p])):
            out["%s folded-in q %d" % (nm, i)] = q
    out["R3 bound multiple"] = r3p / (1 / 201)
    # the medians and ranges of the grid and robustness runs (a summary statistic is not in the source columns)
    for d in ("DILIrank", "DICTrank"):
        gb = rob[rob.dataset == d]
        for c in ("d_auroc", "ece_ratio", "slope_temporal", "auroc_temporal", "auroc_random"):
            out["%s rob %s median" % (d, c)] = gb[c].median()
            out["%s rob %s min" % (d, c)] = gb[c].min()
            out["%s rob %s max" % (d, c)] = gb[c].max()
        gg = gr[gr.dataset == d]
        for c in (
            "r1_ece_ratio",
            "r2_ece_ratio",
            "r1_share2",
            "r2_share2",
            "conf90_marginal",
            "conf80_marginal",
        ):
            out["%s grid %s median" % (d, c)] = gg[c].median()
            out["%s grid %s min" % (d, c)] = gg[c].min()
            out["%s grid %s max" % (d, c)] = gg[c].max()
        gs2 = seed[seed.dataset == d]
        for c in ("auroc", "ece"):
            out["%s seed %s min" % (d, c)] = gs2[c].min()
            out["%s seed %s max" % (d, c)] = gs2[c].max()
        gb2 = binn[binn.dataset == d]
        for c in ("ece", "reliability", "resolution"):
            out["%s bin %s min" % (d, c)] = gb2[c].min()
            out["%s bin %s max" % (d, c)] = gb2[c].max()
        gt2 = tie[tie.dataset == d]
        for exp in ("E1", "E2"):
            ge = gt2[gt2.experiment.str.startswith(exp)]
            for c in ("conf90_marginal", "conf80_marginal", "rec_B", "rec_C", "auroc"):
                out["%s %s %s min" % (d, exp, c)] = ge[c].min()
                out["%s %s %s max" % (d, exp, c)] = ge[c].max()
        gstr = ster[ster.dataset == d]
        for c in ("share_reliability", "ece_ratio_pm"):
            for i in range(len(gstr)):
                out["%s ster %s %d" % (d, c, i)] = gstr[c].iloc[i]
    # split-assignment seed ranges
    ss = pd.read_csv(os.path.join(RES, "split_seed_sensitivity.csv"))
    for (d, sp), g4 in ss.groupby(["dataset", "split"]):
        for c in ("auroc_oof", "ece_oof"):
            out["%s %s %s min" % (d, sp, c)] = g4[c].min()
            out["%s %s %s max" % (d, sp, c)] = g4[c].max()
    # recalibration recovery ranges
    rs = pd.read_csv(os.path.join(RES, "recalibration_sensitivity.csv"))
    for (d, mt), g5 in rs.groupby(["dataset", "method"]):
        r5 = g5.recovery.dropna()
        if len(r5):
            out["%s %s rec min" % (d, mt)] = r5.min()
            out["%s %s rec max" % (d, mt)] = r5.max()
    for d in ("DILIrank", "DICTrank"):
        both = rs[(rs.dataset == d) & (rs.method.str.startswith(("B.", "C.")))].recovery.dropna()
        out["%s BC union min" % d] = both.min()
        out["%s BC union max" % d] = both.max()
    # ATC class AUROC ranges
    at2 = pd.read_csv(os.path.join(RES, "atc_stratified.csv"))
    for d in ("DILIrank", "DICTrank"):
        g6 = at2[at2.dataset == d].auroc.dropna()
        out["%s ATC AUROC min" % d] = g6.min()
        out["%s ATC AUROC max" % d] = g6.max()
    # the best recalibration ECE (excluding A and E)
    for d in ("DILIrank", "DICTrank"):
        g7 = rec[(rec.dataset.str.startswith(d)) & (~rec.method.str.startswith(("A", "E")))]
        out["%s best recalibration ECE" % d] = g7.ECE.min()
    # §25.1's BSS against C0 and §25 row 4's BSS against C1 - the report recomputes them from Brier
    tb9 = pd.read_csv(os.path.join(RES, "trivial_baseline.csv"))
    for d in ("DILIrank", "DICTrank"):

        def _pick(sp, pref, _d=d):
            return float(
                tb9[
                    (tb9.dataset == _d) & (tb9.split == sp) & (tb9.predictor.str.startswith(pref))
                ].brier.iloc[0]
            )

        c0 = _pick("time split", "C0.")
        g8 = rec[rec.dataset.str.startswith(d)]
        for i in range(len(g8)):
            out["%s recalibration BSS against C0 %d" % (d, i)] = 1.0 - float(g8.Brier.iloc[i]) / c0
        out["%s BSS against C1" % d] = 1.0 - _pick("time split", "M.") / _pick("time split", "C1.")
    # §28.3's mean held-out ECE per knob (the report aggregates it from the grid)
    hp9 = pd.read_csv(os.path.join(RES, "hparam_sensitivity.csv"))
    for d in ("DILIrank", "DICTrank"):
        g9 = hp9[hp9.dataset == d]
        for c in ("max_depth", "n_estimators", "learning_rate", "min_child_weight"):
            for v in sorted(hp9[c].unique()):
                out["%s %s %s mean ECE" % (d, c, v)] = g9[g9[c] == v].temporal_ece.mean()
        out["%s grid ECE min" % d] = g9.temporal_ece.min()
        out["%s grid ECE max" % d] = g9.temporal_ece.max()
        out["%s grid AUROC min" % d] = g9.temporal_auroc.min()
        out["%s grid AUROC max" % d] = g9.temporal_auroc.max()
    # §30's effective-sample loss rate (the report computes it from n_eff)
    cw9 = pd.read_csv(os.path.join(RES, "covariate_shift_weighting.csv"))
    for d in ("DILIrank", "DICTrank"):
        g9 = cw9[(cw9.dataset == d) & (cw9.kind == "outer")]
        w09 = float(g9[g9.arm.str.startswith("W0")].n_eff.iloc[0])
        iw9 = g9[g9.arm.str.startswith("IW")]
        for i in range(len(iw9)):
            out["%s IW %d effective-n loss" % (d, i)] = 100.0 * (1 - float(iw9.n_eff.iloc[i]) / w09)
        out["%s IW largest loss" % d] = 100.0 * (1 - iw9.n_eff.min() / w09)
        out["%s IW ECE min" % d] = iw9.ece.min()
        out["%s IW AUROC max" % d] = iw9.auroc.max()
    # §31.1's grid share outliers and denominator quantiles (the report aggregates them from the grid)
    g39 = pd.read_csv(os.path.join(RES, "grid_r3.csv"))
    out["grid share largest absolute"] = g39.r3_share2.abs().max()
    _den9 = (g39.r3_d_reliability + g39.r3_d_resolution).abs()
    out["grid denominator 10th percentile"] = _den9.quantile(0.1)
    out["grid ratio min"] = g39.r3_ece_ratio.min()
    out["grid ratio max"] = g39.r3_ece_ratio.max()
    out["grid ratio median"] = g39.r3_ece_ratio.median()
    for _k in ("model", "rep"):
        _m9 = g39.groupby(_k).r3_ece_ratio.median()
        out["grid %s median min" % _k] = _m9.min()
        out["grid %s median max" % _k] = _m9.max()
    # §26's interval width ratio (numerator+denominator / numerator only)
    ri9 = pd.read_csv(os.path.join(RES, "ratio_intervals.csv"))
    _w9 = ri9.ci_width_full / ri9.ci_width_numonly
    out["ratio interval width ratio min"] = _w9.min()
    out["ratio interval width ratio max"] = _w9.max()
    # §10.4 - the mean, SD, percentiles and min/max over 50 repeats are all derived values.
    # They are declared so they do not look 'accounted for' by coinciding with some repeat's value.
    tba9 = pd.read_csv(os.path.join(RES, "tiebreak_averaged.csv"))
    for d in ("DILIrank", "DICTrank"):
        g9 = tba9[tba9.dataset == d]
        for c in (
            "ece_A",
            "ece_Ap",
            "ece_B",
            "ece_C",
            "ece_D",
            "ece_E",
            "rec_B",
            "rec_C",
            "rec_D",
            "conf90_marginal",
            "conf80_marginal",
            "auroc_A",
        ):
            out["%s %s mean" % (d, c)] = g9[c].mean()
            out["%s %s standard deviation" % (d, c)] = g9[c].std(ddof=1)
            out["%s %s 2.5th percentile" % (d, c)] = g9[c].quantile(0.025)
            out["%s %s 97.5th percentile" % (d, c)] = g9[c].quantile(0.975)
            out["%s %s min" % (d, c)] = g9[c].min()
            out["%s %s max" % (d, c)] = g9[c].max()
            out["%s %s standard error" % (d, c)] = g9[c].std(ddof=1) / (len(g9) ** 0.5)
    # §11.1 - Mondrian conformal's z and coverage shortfall are derived values.
    mdc9 = pd.read_csv(os.path.join(RES, "mondrian_conformal.csv"))
    for _, r9 in mdc9.iterrows():
        tgt9 = 1.0 - float(r9["alpha"])
        for cls9, ck9, nk9 in (("positive", "cov_pos", "n_pos"), ("negative", "cov_neg", "n_neg")):
            key = "%s %s %s %.2f %s" % (r9["dataset"], r9["arm"], r9["method"], r9["alpha"], cls9)
            n9 = float(r9[nk9])
            if n9 > 0:
                se9 = (tgt9 * (1 - tgt9) / n9) ** 0.5
                out[key + " z"] = (float(r9[ck9]) - tgt9) / se9
            out[key + " shortfall"] = tgt9 - float(r9[ck9])
        out[
            "%s %s %s %.2f set-size difference"
            % (r9["dataset"], r9["arm"], r9["method"], r9["alpha"])
        ] = float(r9["set_size"])
    # §14.3 - the per-stratum ratios and intervals are derived values
    sgc9 = pd.read_csv(os.path.join(RES, "subgroup_calibration.csv"))
    for _, r9 in sgc9.iterrows():
        if bool(r9["underpowered"]):
            continue
        k9 = "%s %s" % (r9["dataset"], r9["stratum"])
        for c9 in (
            "ece_ratio",
            "ratio_lo",
            "ratio_hi",
            "ctrl_ece",
            "ece",
            "auroc",
            "pos_rate",
            "p_phipson_smyth",
        ):
            v9 = r9[c9]
            if v9 == v9:
                out["%s %s" % (k9, c9)] = float(v9)
    # §10.5 and §34 - derived values of the further calibrators and the deployment simulation
    xc9 = pd.read_csv(os.path.join(RES, "extra_calibrators.csv"))
    for _, r9 in xc9.iterrows():
        k9 = "%s %s" % (r9["dataset"], str(r9["calibrator"])[:3])
        for c9 in (
            "ece",
            "ece_lo",
            "ece_hi",
            "recovery",
            "auroc",
            "slope",
            "mean_pred",
            "va_width",
        ):
            v9 = r9[c9]
            if v9 == v9:
                out["%s %s" % (k9, c9)] = float(v9)
    pq9 = pd.read_csv(os.path.join(RES, "prequential_retraining.csv"))
    for (d9, a9), g9 in pq9.groupby(["dataset", "arm"]):
        k9 = "%s %s" % (d9, str(a9).split(".")[0])
        for c9 in ("ece", "auroc", "slope", "mean_pred", "obs_rate"):
            out["%s %s mean" % (k9, c9)] = float(g9[c9].mean())
        if len(g9) > 1:
            out["%s ece standard deviation" % k9] = float(g9.ece.std(ddof=1))
    # the P2 against condition-matched baseline ratio, and the recovery converted to §10's gap
    rec9b = pd.read_csv(os.path.join(RES, "recalibration_results.csv"))
    for d9 in ("DILIrank", "DICTrank"):
        _p2 = float(pq9[(pq9.dataset == d9) & pq9.arm.str.startswith("P2")].ece.iloc[0])
        _p0 = float(pq9[(pq9.dataset == d9) & pq9.arm.str.startswith("P0")].ece.iloc[0])
        for pre in ("C1.", "C2.", "C1r", "C2r"):
            _c = pq9[(pq9.dataset == d9) & pq9.arm.str.startswith(pre)]
            if len(_c):
                out["%s P2/%s ratio" % (d9, pre)] = _p2 / float(_c.ece.mean())
                out["%s %s baseline difference" % (d9, pre)] = _p2 - float(_c.ece.mean())
        _g = rec9b[rec9b.dataset.str.startswith(d9)]
        _den = float(_g[_g.method.str.startswith("A.")].ECE.iloc[0]) - float(
            _g[_g.method.str.startswith("E.")].ECE.iloc[0]
        )
        out["%s P2 gap-converted recovery" % d9] = 100.0 * (_p0 - _p2) / _den
        out["%s P2-P0" % d9] = _p2 - _p0
    pqd9 = pd.read_csv(os.path.join(RES, "prequential_retraining_delta.csv"))
    for _, r9 in pqd9.iterrows():
        k9 = "%s %s" % (r9["dataset"], str(r9["arm"]).split(".")[0])
        for c9 in ("delta", "delta_lo", "delta_hi", "own_ece", "ctrl_ece", "ctrl_sd"):
            v9 = r9[c9]
            if v9 == v9:
                out["%s %s" % (k9, c9)] = float(v9)
    # §29.5 AD arms - U* and MDE80
    utsa9 = pd.read_csv(os.path.join(RES, "useful_threshold_sweep_ad.csv"))
    for _, r9 in utsa9.iterrows():
        k9 = "%s AD %.0f%%" % (r9["dataset"], 100 * float(r9["drop_frac"]))
        for c9 in (
            "ece_ad",
            "ece_random_drop",
            "delta",
            "delta_lo",
            "delta_hi",
            "mde80",
            "u_star",
            "se",
        ):
            v9 = r9[c9]
            if v9 == v9:
                out["%s %s" % (k9, c9)] = float(v9)
    # §34.1 - ECE, staleness and paired ECE change by interval
    rin9 = pd.read_csv(os.path.join(RES, "retrain_interval.csv"))
    for _, r9 in rin9.iterrows():
        k9 = "%s k=%s recal=%s" % (r9["dataset"], r9["interval"], r9["recal"])
        for c9 in ("ece", "auroc", "slope", "mean_pred", "mean_age", "max_age"):
            out["%s %s" % (k9, c9)] = float(r9[c9])
    rind9 = pd.read_csv(os.path.join(RES, "retrain_interval_delta.csv"))
    for _, r9 in rind9.iterrows():
        k9 = "%s k=%s recal=%s" % (r9["dataset"], r9["interval"], r9["recal"])
        for c9 in ("delta", "delta_lo", "delta_hi"):
            out["%s %s" % (k9, c9)] = float(r9[c9])
    for d9 in ("DILIrank", "DICTrank"):
        _f = rind9[(rind9.dataset == d9) & (rind9.interval == 0) & rind9.recal]
        _5 = rind9[(rind9.dataset == d9) & (rind9.interval == 5) & rind9.recal]
        if len(_f) and len(_5):
            out["%s fixed/5-year multiple" % d9] = float(_f.delta.iloc[0]) / float(_5.delta.iloc[0])
    # §15.2 - every q from re-running BH under the two family compositions
    fat9 = pd.read_csv(os.path.join(RES, "fdr_all_tests.csv"))
    for _, r9 in fat9.iterrows():
        k9 = "%s %s %s" % (r9["source"], r9["dataset"], str(r9["test"])[:40])
        for c9 in ("q_F4", "q_F0", "q_existing", "p"):
            v9 = r9[c9]
            if v9 == v9:
                out["%s %s" % (k9, c9)] = float(v9)
    for d in ("DILIrank", "DICTrank"):
        for al in sorted(mdc9.alpha.unique()):
            for me in ("marginal", "Mondrian"):
                q = mdc9[
                    (mdc9.dataset == d) & (mdc9.method == me) & ((mdc9.alpha - al).abs() < 1e-9)
                ]
                a9 = q[q.arm == "A. time split"]
                b9 = q[q.arm == "B. random"]
                c9 = q[q.arm == "C. random + positive rate matched"]
                if len(b9) and len(c9):
                    out["%s %s %.2f B->C change" % (d, me, al)] = abs(
                        float(c9.cov_all.iloc[0]) - float(b9.cov_all.iloc[0])
                    )
                if len(a9):
                    o9 = q[(q.arm == "A. time split") & (q.method == "marginal")]
                    if me == "Mondrian" and len(o9):
                        out["%s %.2f set-size increase" % (d, al)] = float(
                            a9.set_size.iloc[0]
                        ) - float(o9.set_size.iloc[0])

    # the shares derived from §16.4's curation audit (2026-10-21).
    # The audit CSVs hold per-molecule rows only and no shares, so they are recounted here.
    def _tf9(col):
        if pd.api.types.is_bool_dtype(col):
            return col
        return col.astype(str).str.strip().str.lower().isin(("true", "1"))

    ya9 = pd.read_csv(os.path.join(RES, "year_audit.csv"))
    sa9 = pd.read_csv(os.path.join(RES, "smiles_audit.csv"))
    out["year gap>=5 share"] = 100.0 * float((ya9.gap >= 5).sum()) / len(ya9)
    for d9 in ("DILIrank", "DICTrank"):
        g9 = sa9[sa9.dataset == d9]
        if len(g9):
            out["%s salt-in-name share" % d9] = 100.0 * float(_tf9(g9.salt_in_name).mean())
            out["%s skeleton-changed-by-standardisation share" % d9] = (
                100.0 * float((g9.skel_std != g9.skel_raw).sum()) / len(g9)
            )
    return out


dv = derived()
dtok = set()
for v in dv.values():
    try:
        fv = float(v)
    except (TypeError, ValueError):
        continue
    for nd in ND:
        dtok.add("%.*f" % (nd, fv))
        dtok.add("%.*f" % (nd, abs(fv)))  # cases where the text writes the sign separately
        dtok.add("%.*f" % (nd, fv * 100))

# Section and subsection numbers, table separators and reference notation are not numbers, so they are excluded from the check.
scan = re.sub(r"§\d+(?:\.\d+)?", " ", body)  # §7.1 and the like
scan = re.sub(r"^#+ .*$", " ", scan, flags=re.M)  # the section number in a heading
scan = re.sub(r"\bL0\d[A-Z]{0,2}\d*\b", " ", scan)  # ATC codes
scan = re.sub(r"\b(?:NDA|ANDA)\s*\d+\b", " ", scan)  # application numbers
scan = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", scan)  # dates

# Reference constants and defined values of the paper's context. They are definitions rather than values from the data, so they are allowed separately.
CONST = {
    "0.5": "random reference AUROC / default threshold",
    "0.50": "random reference AUROC",
    "1.0": "ideal calibration slope / positive weight reference",
    "0.0": "ideal calibration intercept",
    "0.90": "conformal nominal coverage",
    "0.80": "conformal nominal coverage",
    "0.05": "significance level alpha",
    "0.4": "extrapolation-region threshold (defined in advance)",
    "0.15": "calibration-set fraction grid",
    "0.20": "calibration-set fraction grid",
    "0.25": "calibration-set fraction grid",
    "0.33": "calibration-set fraction grid",
    "0.40": "calibration-set fraction grid",
    "0.1": "conformal alpha",
    "0.2": "conformal alpha",
    "2.0": "ECFP4 radius",
    "0.3": "similarity band boundary",
    "0.6": "similarity band boundary",
    "1.4": "hydroxycarbamide DDD (not used in the text)",
    "0.12": "ATC DDD (not used in the text)",
}
found = {}
for m in re.finditer(r"(?<![\d.\-])(\d+\.\d{2,})", scan):
    found[m.group(1)] = found.get(m.group(1), 0) + 1
unknown = sorted(
    [k for k in found if k not in tok and k not in dtok and k not in CONST], key=lambda x: -found[x]
)
for k in unknown:
    m = re.search(re.escape(k), scan)
    fails.append(
        "unaccounted %s (x%d)  ...%s"
        % (k, found[k], scan[max(0, m.start() - 70) : m.end() + 25].replace("\n", " "))
    )
n_const = sum(1 for k in found if k in CONST)

# ---- 5b. percentages (one decimal) and integers written directly in the document ----------------------
pcts = {}
for m in re.finditer(r"(?<![\d.])(\d+\.\d)%", scan):
    pcts[m.group(1)] = pcts.get(m.group(1), 0) + 1
pct_bad = [k for k in pcts if k not in tok and k not in dtok]
for k in pct_bad:
    m = re.search(re.escape(k) + "%", scan)
    fails.append(
        "unaccounted percentage %s%% (x%d)  ...%s"
        % (k, pcts[k], scan[max(0, m.start() - 70) : m.end() + 20].replace("\n", " "))
    )

# whether the integers and lineage values the generator writes into sentences match the actual data
proc = os.path.join(ROOT, "data", "processed")
lab = io.open(os.path.join(RES, "label_audit_summary.txt"), encoding="utf-8").read()
bcv = io.open(os.path.join(RES, "baseline_cv_summary.txt"), encoding="utf-8").read()
cens_s = io.open(os.path.join(RES, "censoring_summary.txt"), encoding="utf-8").read()
LIN = {
    "DILIrank": dict(
        f="dilirank2_with_year.csv", n=796, tr=640, te=156, pos=48, neg=108, ptr=0.6546875, scaf=542
    ),
    "DICTrank": dict(
        f="dictrank_processed.csv",
        n=919,
        tr=652,
        te=267,
        pos=164,
        neg=103,
        ptr=0.7699386503067485,
        scaf=638,
    ),
}
for d, c in LIN.items():
    df = pd.read_csv(os.path.join(proc, c["f"])).dropna(subset=["approval_year", "smiles", "y"])
    tr = df[df.approval_year < 2010]
    te = df[df.approval_year >= 2010]
    chk(len(df) == c["n"], "%s analysis set measured %d != document %d" % (d, len(df), c["n"]))
    chk(len(tr) == c["tr"], "%s training set measured %d != document %d" % (d, len(tr), c["tr"]))
    chk(len(te) == c["te"], "%s held-out set measured %d != document %d" % (d, len(te), c["te"]))
    chk(
        int(te.y.sum()) == c["pos"],
        "%s held-out positive measured %d != document %d" % (d, int(te.y.sum()), c["pos"]),
    )
    chk(
        int((1 - te.y).sum()) == c["neg"],
        "%s held-out negative measured %d != document %d" % (d, int((1 - te.y).sum()), c["neg"]),
    )
    chk(
        abs(tr.y.mean() - c["ptr"]) < 1e-12,
        "%s training positive rate measured %.10f != document %.10f" % (d, tr.y.mean(), c["ptr"]),
    )
    chk(
        "| %d | %d | %d/%d |" % (c["n"], c["te"], c["pos"], c["neg"]) in s0_doc
        or "%d (%d / %d)" % (c["n"], c["tr"], c["te"]) in s0_doc,
        "%s lineage integers are not in the document's table" % d,
    )
    chk(
        "%d distinct scaffolds" % c["scaf"] in bcv,
        "%s scaffolds %d are not in the source" % (d, c["scaf"]),
    )
    chk(
        "542 for DILIrank" in s0_doc or str(c["scaf"]) in s0_doc,
        "%s scaffold count is not in the document" % d,
    )
# whether the exclusion-path numbers are actually in label_audit_summary.txt
for v in (
    "1336",
    "1318",
    "1292",
    "354",
    "107",
    "982",
    "1185",
    "568",
    "414",
    "868",
    "343",
    "186",
    "266",
):
    chk(v in lab.replace(",", ""), "exclusion-path value %s is not in label_audit_summary.txt" % v)
    chk(v in s0_doc.replace(",", ""), "exclusion-path value %s is not in the document" % v)
# the positive rate by exposure band: the document's table is compared cell by cell against censoring_summary.txt
_blk = cens_s.split("[evidence]")[1:]
for d, b in zip(("DILIrank", "DICTrank"), _blk):
    bands = re.findall(
        r"([\d]+-\s*[\d]+) years \(n=\s*(\d+), approved ([\d\-]+)\): positive\s+([\d.]+)%", b
    )
    chk(len(bands) == 5, "%s exposure bands parsed %d" % (d, len(bands)))
    cells = " | ".join("%s%% (n=%s)" % (x[3], x[1]) for x in bands)
    chk(
        "| %s positive rate | %s |" % (d, cells) in s0_doc,
        "%s exposure band row differs from the source: expected %s" % (d, cells),
    )
    for x in bands:
        chk(x[2] in s0_doc, "%s exposure band year range %s is not in the document" % (d, x[2]))

# ATC coverage
aa2 = pd.read_csv(os.path.join(RES, "atc_audit.csv"))
for d in ("DILIrank", "DICTrank"):
    got = int(aa2[aa2.dataset == d].atc.notna().sum())
    tot = int((aa2.dataset == d).sum())
    chk(
        "%s %d/%d" % (d, got, tot) in s0_doc,
        "%s ATC coverage %d/%d differs from the document" % (d, got, tot),
    )
# the composition of class L
al = pd.read_csv(os.path.join(RES, "atc_review_L.csv"))
comp = {k: int((al.atc.str[:3] == k).sum()) for k in ("L01", "L02", "L03", "L04")}
chk(
    comp == {"L01": 215, "L02": 30, "L03": 2, "L04": 36},
    "class L composition measured %s != document 215/30/2/36" % comp,
)
alt = al[al.approval_year >= 2010]
compt = {k: int((alt.atc.str[:3] == k).sum()) for k in ("L01", "L02", "L04")}
chk(
    compt == {"L01": 94, "L02": 8, "L04": 24},
    "held-out class L composition measured %s != document 94/8/24" % compt,
)

# ---- 5.9 inventory check - has content disappeared quietly ---------------
# The 2026-10-19 incident: a patch fixing limitation 18 took the end of the block as 'w()'
# and deleted items 19 to 24 along with it. The numbering stayed contiguous as 1..18, so
# no verifier of the time caught it. So what is counted is not 'contiguity' but 'has the
# count not fallen'. The baseline is kept in a file and updated only with --save.
_lim_i = s.find("\n## 36. Limitations")
chk(_lim_i > 0, "§35 limitations section not found")
_lim_body = s[_lim_i:] if _lim_i > 0 else ""
_lim_nums = [int(m.group(1)) for m in re.finditer(r"^(\d+)\. \*\*", _lim_body, re.M)]
chk(
    _lim_nums == list(range(1, len(_lim_nums) + 1)),
    "limitation item numbers not contiguous: %s" % _lim_nums,
)
INV = os.path.join(RES, "report_inventory.txt")
_inv_now = {
    "sections": len(secs),
    "subsections": sum(len(v) for v in subs.values()),
    "tables": ntab,
    "limitation items": len(_lim_nums),
}
if "--save" in sys.argv:
    io.open(INV, "w", encoding="utf-8").write(
        "\n".join("%s\t%d" % (k, v) for k, v in sorted(_inv_now.items())) + "\n"
    )
    print("inventory baseline saved: %s" % INV)
elif os.path.exists(INV):
    _inv_old = dict(
        (ln.split("\t")[0], int(ln.split("\t")[1]))
        for ln in io.open(INV, encoding="utf-8").read().split("\n")
        if ln
    )
    for k, v0 in sorted(_inv_old.items()):
        v1 = _inv_now.get(k, -1)
        chk(
            v1 >= v0,
            "the %s count has fallen: %d -> %d (content may have disappeared. "
            "If the change was intended, update the baseline with verify9.py --save)" % (k, v0, v1),
        )
else:
    print("  [note] there is no inventory baseline file - create one with verify9.py --save")

# ---- 5.95 result-file inventory - is anything computed that nobody reads -------
# Why this is needed - 2026-10-21. results holds 99 CSVs and the generator reads
# 78 of them by name. Most of the other 21 are intermediate files such as a whole null
# distribution or a resume cache, but the five curation audits (year, label, structure) and
# the two determinism files had not one number in the document.
#
# This hole is not caught by verify9's other checks. Those checks ask 'is a number in the
# document accounted for', so something that has evidence but never entered the document
# passes quietly. So the opposite direction is looked at here.
#
# Below are 'files the generator has a reason not to read'. When a new result file
# appears, either the generator reads it or it is registered in this list with a reason, and
# if neither, it is caught as a failure.
INTERMEDIATE = {
    # whole null distributions - only the mean, percentiles and p enter the document (via a summary CSV).
    "era_permutation_null_dilirank.csv": "whole 2000-draw null distribution",
    "era_permutation_null_dictrank.csv": "whole 2000-draw null distribution",
    "permutation_null_dilirank.csv": "whole null distribution",
    "permutation_null_dictrank.csv": "whole null distribution",
    # resume caches - for continuing an interrupted permutation run.
    "era_partial_dilirank.csv": "resume cache",
    "era_partial_dictrank.csv": "resume cache",
    "permutation_partial_dilirank.csv": "resume cache",
    "permutation_partial_dictrank.csv": "resume cache",
    "matched_n_era_permutation_quick100.csv": "record of the first 100 comparisons",
    # per-molecule and per-repeat raw data - only the aggregates enter the document.
    "prequential_retraining_pred.csv": "per-molecule prediction raw data",
    "retrain_interval_pred.csv": "per-molecule prediction raw data",
    "prevalence_sweep_reps.csv": "per-repeat raw data",
    # a list for manual review - not numbers.
    "atc_review_L.csv": "list for manual review",
}

# Not yet in the document. Once it is, it is removed from this list.
# 2026-10-21: empty. The five curation audits went into §16.4 and the two determinism files
# into §3.1. This slot being empty is the normal state, and once things start piling up
# here, 'results computed but unused' is appearing again.
PENDING_DOC = {}

_gen = ""
# 2026-11-29: with the figure generator split into src/figs/, the file names no longer
# remain in make_figures.py. Reading that far is what makes the 'nobody reads it' verdict right.
_gens = [
    os.path.join(ROOT, "src", _g) for _g in ("make_report.py", "make_tables.py", "make_figures.py")
]
_gens += sorted(glob.glob(os.path.join(ROOT, "src", "figs", "*.py")))
for _gp in _gens:
    if os.path.exists(_gp):
        _gen += io.open(_gp, encoding="utf-8").read()
_unread, _declared = [], []
for _f in sorted(glob.glob(os.path.join(RES, "*.csv"))):
    _b = os.path.basename(_f)
    if _b in _gen:
        continue
    if _b in INTERMEDIATE or _b in PENDING_DOC:
        _declared.append(_b)
        continue
    _unread.append(_b)
for _b in _unread:
    fails.append(
        "results/%s is not read by the generator - put it in the document or "
        "register it with a reason in verify9.py's INTERMEDIATE" % _b
    )
_gone = [
    k for k in list(INTERMEDIATE) + list(PENDING_DOC) if not os.path.exists(os.path.join(RES, k))
]
_nowread = [k for k in PENDING_DOC if k in _gen]
print(
    "  [inventory] %d result CSVs - read by the generator %d / declared intermediate or raw %d / "
    "awaiting inclusion %d / unexplained %d"
    % (
        len(glob.glob(os.path.join(RES, "*.csv"))),
        len(glob.glob(os.path.join(RES, "*.csv"))) - len(_declared) - len(_unread),
        len([k for k in INTERMEDIATE if k in _declared]),
        len([k for k in PENDING_DOC if k in _declared]),
        len(_unread),
    )
)
for _b in sorted(PENDING_DOC):
    if _b in _declared:
        print("         awaiting inclusion: %-34s %s" % (_b, PENDING_DOC[_b]))
for _b in _nowread:
    print("         [cleanup] %s is now read by the generator - remove it from PENDING_DOC" % _b)
for _b in _gone:
    print(
        "         [cleanup] %s does not exist - remove it from the list or look at the script that makes it"
        % _b
    )

# ---- 5.94 are there fully duplicated rows in a result CSV (2026-10-22) ---------
# Why this is needed - a script with a resume feature appends its results.
# Running the same combination twice piles the rows up twice, and the file looks fine while
# the generator reading it with .iloc[0] does not notice either. In fact
# mondrian_conformal.csv had 24 of its 48 rows duplicated, and fdr_all_tests.py, which reads
# that file, counted 73 tests and ran the BH correction on them
# (the actual distinct tests are 57). A multiple-comparison correction with the wrong count
# changes every q, so it cannot be left alone.
#
# A permutation null distribution is the exception - a finite sample giving the same AUC or ECE
# several times is normal, and removing the duplicates breaks the distribution.
DUP_OK = {
    "era_permutation_null_dilirank.csv": "null distribution - duplicate values are normal",
    "era_permutation_null_dictrank.csv": "null distribution - duplicate values are normal",
    "permutation_null_dilirank.csv": "null distribution - duplicate values are normal",
    "permutation_null_dictrank.csv": "null distribution - duplicate values are normal",
    "era_partial_dilirank.csv": "null-distribution resume cache",
    "era_partial_dictrank.csv": "null-distribution resume cache",
    "permutation_partial_dilirank.csv": "null-distribution resume cache",
    "permutation_partial_dictrank.csv": "null-distribution resume cache",
    "matched_n_era_permutation_quick100.csv": "record of the null distribution's first 100",
}
_dups = []
for _f in sorted(glob.glob(os.path.join(RES, "*.csv"))):
    _b = os.path.basename(_f)
    if _b in DUP_OK:
        continue
    try:
        _d = pd.read_csv(_f)
    except Exception:
        continue
    if len(_d) == 0:
        continue
    _n = int(_d.duplicated(keep="first").sum())
    if _n:
        _dups.append((_b, len(_d), _n))
print("  [duplicates] result CSVs holding fully identical rows: %d files" % len(_dups))
for _b, _tot, _n in _dups:
    fails.append(
        "results/%s has %d fully identical rows (of %d in all) - "
        "a resume cache appended the same combination twice. Re-run that script "
        "with --fresh" % (_b, _n, _tot)
    )

# ---- 5.95b did §33's shift matching succeed (2026-10-22) ----------------
# Why this is needed - §33 is the section that closes limitation 18, and its claim rests
# on the premise that the non-temporal splits' shift AUC was matched to the time split's. The match
# holds under the second fine alpha search, and that call was only run by hand and was not in the
# reproduction path. Running the coarse grid alone fails to match in all six settings (difference
# 0.063-0.081), and the document is still generated and verify9 and verify10 still pass -
# because the document transcribes the failed result as it is. So it is looked at here.
_sm2m9 = pd.read_csv(os.path.join(RES, "shift_matched_v2_matched.csv"))
_mt9 = _sm2m9["matched"].astype(str).str.strip().str.lower().isin(("true", "1"))
_nok9 = int(_mt9.sum())
print(
    "  [§33] shift matching succeeded %d / %d   shift AUC difference %.4f-%.4f"
    % (_nok9, len(_sm2m9), _sm2m9.shift_auc_gap.abs().min(), _sm2m9.shift_auc_gap.abs().max())
)
chk(
    _nok9 == len(_sm2m9),
    "§33 shift matching failed in %d/%d settings (largest shift AUC difference %.4f) - "
    "the second fine search is missing. Run python src/shift_matched_v2.py "
    "--alphas 0.29,0.31,0.33,0.46,0.48,0.5"
    % (len(_sm2m9) - _nok9, len(_sm2m9), _sm2m9.shift_auc_gap.abs().max()),
)

# ---- 5.96 are the results older than the code (watching the resume caches) -------------
# Why this is needed - 2026-10-22. The eight scripts with a resume feature skip the part
# already finished. So after the code is changed, a re-run can **still hold the old
# values.** In fact, after the 10-20 precision fix and two full
# re-runs, four files - horizon_ratio, prequential_retraining,
# shift_matched_v2 and tiebreak_averaged - still held pre-fix values.
# verify9 and verify10 only check that the document agrees with the result files, so generating
# the document from those old files passes both. So the timestamps are looked at.
#
# mtime is reset by a clone or a checkout. A large tolerance (300 seconds was tried)
# misses a real hole - shift_matched_v2's code was only 60 seconds newer than its result
# and what was fixed in those 60 seconds was not in the result. So instead of a tolerance,
# what is checked is whether the repository was freshly fetched. Right after a clone the
# timestamps of src/*.py cluster at almost the same moment, so if that spread is under SPREAD_MIN
# seconds this check is skipped. In a working repository the spread is large, so it is checked strictly with no tolerance.
import ast

STALE_MARGIN = 0
SPREAD_MIN = 120


def _producers(src_dir, res_dir):
    """Result file -> the scripts that write it.

    Looked at with ast. String literals are gathered from the first argument of
    to_csv / write_text / open(...,\"w\"), and where the argument is a name, the
    module-level constant is followed.
    'name.csv' merely appearing in the body does not count as a producer -
    scripts that only read it would get mixed in.
    """
    out = {}
    for f in sorted(glob.glob(os.path.join(src_dir, "*.py"))):
        try:
            tree = ast.parse(io.open(f, encoding="utf-8").read())
        except SyntaxError:
            continue
        const = {}

        def lits(node):
            return {
                n.value
                for n in ast.walk(node)
                if isinstance(n, ast.Constant)
                and isinstance(n.value, str)
                and re.fullmatch(r"[A-Za-z0-9_.\-]+\.(csv|txt|json)", n.value)
            }

        for node in tree.body:  # module-level constants only
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        v = lits(node.value)
                        if v:
                            const[t.id] = v
        names = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            label = (
                fn.attr
                if isinstance(fn, ast.Attribute)
                else fn.id if isinstance(fn, ast.Name) else ""
            )
            if label not in ("to_csv", "write_text", "savefig", "open"):
                continue
            if label == "open":
                mode = ""
                if len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
                    mode = str(node.args[1].value)
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                        mode = str(kw.value.value)
                if "w" not in mode and "a" not in mode:
                    continue
            if not node.args:
                continue
            arg = node.args[0]
            names |= lits(arg)
            for n in ast.walk(arg):
                if isinstance(n, ast.Name) and n.id in const:
                    names |= const[n.id]
        for n in names:
            out.setdefault(n, set()).add(os.path.basename(f))

    # Supplementary: a script that passes its write path as a function argument cannot be followed with ast
    # (such as shift_matched_v2.py's append(df, path)). This project names result
    # files so that they start with the script's name, so that rule fills the gap.
    stems = {os.path.basename(f)[:-3] for f in glob.glob(os.path.join(src_dir, "*.py"))}
    for f in glob.glob(os.path.join(res_dir, "*")):
        n = os.path.basename(f)
        if n in out:
            continue
        base = os.path.splitext(n)[0]
        cands = sorted(
            (st for st in stems if base == st or base.startswith(st + "_")), key=len, reverse=True
        )
        if cands:
            out[n] = {cands[0] + ".py"}
    return out


_GEN9 = {
    "make_report.py",
    "make_tables.py",
    "make_figures.py",
    "verify9.py",
    "verify10.py",
    "verify11.py",
    "verify12.py",
    "verify_state.py",
    "diff_results.py",
    "diff_ladder.py",
    "record_env.py",
}
# the list of files the report, tables and figures read (reusing 5.95's _gen)
need = set(re.findall(r'cv\("([a-z0-9_]+\.csv)"\)', _gen))
need |= set(re.findall(r'txt\("([a-z0-9_]+\.txt)"\)', _gen))
need |= set(re.findall(r'RES / "([a-z0-9_]+\.csv)"', _gen))

_prod9 = _producers(os.path.join(ROOT, "src"), RES)
_smt = [os.path.getmtime(x) for x in glob.glob(os.path.join(ROOT, "src", "*.py"))]
_spread = (max(_smt) - min(_smt)) if _smt else 0.0
_fresh_clone = _spread < SPREAD_MIN
_stale, _noprod = [], []
for _n in sorted(need):
    _fp = os.path.join(RES, _n)
    if not os.path.exists(_fp):
        continue
    _srcs = sorted(x for x in _prod9.get(_n, set()) if x not in _GEN9)
    if not _srcs:
        _noprod.append(_n)
        continue
    for _sc in _srcs:
        _sp = os.path.join(ROOT, "src", _sc)
        if not os.path.exists(_sp):
            continue
        _d = os.path.getmtime(_sp) - os.path.getmtime(_fp)
        if _d > STALE_MARGIN:
            _stale.append((_n, _sc, _d))
if _fresh_clone:
    _stale = []
# Changes to formatting or comments only do not change the results. If the syntax-tree hash
# recorded in state_manifest.json matches the current one, the code is substantively unchanged,
# so it is skipped. On 2026-10-22 the whole tree was reformatted with black and a check looking
# only at timestamps raised more than 40 false alarms.
_MANI = os.path.join(RES, "state_manifest.json")
_astmap = {}
if os.path.exists(_MANI):
    try:
        _astmap = json.load(io.open(_MANI, encoding="utf-8")).get("src_ast", {})
    except Exception:
        _astmap = {}


def _ast_same(scr):
    rec = _astmap.get("src/" + scr)
    if not rec:
        return False
    try:
        t = ast.parse(io.open(os.path.join(ROOT, "src", scr), encoding="utf-8").read())
    except SyntaxError:
        return False
    return hashlib.sha256(ast.dump(t).encode("utf-8")).hexdigest() == rec


_cosmetic = [x for x in _stale if _ast_same(x[1])]
_stale = [x for x in _stale if not _ast_same(x[1])]
if _cosmetic:
    print(
        "         (%d changed only in formatting or comments are skipped - the syntax tree is identical)"
        % len(_cosmetic)
    )
if not _astmap:
    print(
        "         (state_manifest.json holds no syntax-tree record - "
        "run verify_state.py --save once)"
    )
    _stale = []
for _n, _sc, _d in _stale:
    fails.append(
        "results/%s is older than src/%s by %.1f hours - re-run that "
        "script (a resume cache may have skipped it, so use --fresh)" % (_n, _sc, _d / 3600.0)
    )
print(
    "  [timestamps] of the %d files the report reads, %d are older than the code / "
    "%d have an unknown producer%s"
    % (
        len(need),
        len(_stale),
        len(_noprod),
        (
            "   (src timestamp spread %.0f s - treated as a freshly fetched repository and the check skipped)"
            % _spread
            if _fresh_clone
            else ""
        ),
    )
)
for _n in _noprod:
    print("         unknown producer: %s" % _n)

# ---- 6. generator re-run comparison -------------------------------------
h0 = hashlib.sha256(io.open(DOC, "rb").read()).hexdigest()
rc = subprocess.run(
    [sys.executable, os.path.join(ROOT, "src", "make_report.py")], capture_output=True, text=True
)
chk(rc.returncode == 0, "generator re-run failed: %s" % rc.stderr[-300:])
h1 = hashlib.sha256(io.open(DOC, "rb").read()).hexdigest()
chk(
    h0 == h1,
    "the document differs from the generator's output - part of it was edited by hand (and the re-run overwrote it)",
)

print("verify9 - verification of the report")
print(
    "  %d sections / %d subsections / %d tables"
    % (len(secs), sum(len(v) for v in subs.values()), ntab)
)
print("  %d limitation items (no decrease against the baseline)" % len(_lim_nums))
print(
    "  decimals with 2 or more places: %d distinct (%d occurrences in all)"
    % (len(found), sum(found.values()))
)
print("  percentages (one decimal): %d distinct, %d unaccounted" % (len(pcts), len(pct_bad)))
print(
    "  source confirmed directly %d / derived recomputation %d / defined constant %d / unaccounted %d"
    % (
        sum(1 for k in found if k in tok),
        sum(1 for k in found if k not in tok and k in dtok),
        n_const,
        len(unknown),
    )
)
print("  generator re-run hash matches: %s" % ("yes" if h0 == h1 else "no"))
print("%d failures" % len(fails))
for x in fails:
    print("  X", x)
sys.exit(1 if fails else 0)
