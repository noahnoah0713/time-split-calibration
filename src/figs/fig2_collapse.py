"""Fig 2 - discrimination holds, calibration collapses, and what it looks like.

170 mm wide. Row 1 carries the two headline series at the Fig 1 panel width.
Row 2 carries the decomposition and the two reliability diagrams; those are
34 x 34 mm so the diagonal really is 45 degrees and the distance below it can
be read as over-confidence. Everything shared lives in figkit.
"""

import os
import pickle
import sys

import numpy as np
import pandas as pd

import figkit as K
from figkit import DILI, DICT, MK, DARK, MUTE, KEY, LW_HAIR, LW_STD, LW_HEAVY, LEG_MM, ROOT, HERE

W, H = 170.0, 93.50
fig, ax = K.canvas(W, H)


def P(x, y, L):
    return K.P(ax, x, y, L)


def TT(x, y, t):
    return K.TT(ax, x, y, t)


def mini(x, y, w, h):
    return K.mini(ax, x, y, w, h)


REST_C = "#D5D9DE"  # the remainder: the loss of resolution
TITY1, AXY1, AXH1, AXW1 = 87.45, 57.65, 24.0, 60.0
R1 = [(1.0, 6.0, 19.0), (91.0, 96.0, 109.0)]  # letter, title, axis x
TITY2, AXY2, AXH2, AXW2 = 46.60, 9.80, 31.0, 31.0
R2 = [(1.0, 6.0, 19.0), (59.0, 64.0, 77.0), (118.0, 123.0, 136.0)]

pc = pd.read_csv(f"{ROOT}/results/prevalence_control.csv")
bd = pd.read_csv(f"{ROOT}/results/brier_decomposition.csv")
cvf = pd.read_csv(f"{ROOT}/results/baseline_cv_per_fold.csv")
LAB = ["T", "R1", "R2", "R3"]


def legend_y(top, span, h_mm, n=2):
    """n label positions at the shared pitch, in the units of an axis."""
    step = LEG_MM * span / h_mm
    return [top - i * step for i in range(n)]


# ===================================================== a  discrimination holds
lx, tx, axx = R1[0]
P(lx, TITY1, "a")
TT(tx, TITY1, "Discrimination (AUROC)")
a1 = mini(axx, AXY1, AXW1, AXH1)
AOFF = 0.15  # the two datasets are drawn side by side, not on one line
for j, (nm, col) in enumerate((("DILIrank", DILI), ("DICTrank", DICT))):
    sub = pc[pc.dataset == KEY[nm]]
    tv = cvf[(cvf.dataset == nm) & (cvf.split == "temporal")]
    dx = (j - 0.5) * 2 * AOFF
    a1.errorbar(
        [dx],
        sub.AUROC.values[:1],
        yerr=[
            [sub.AUROC.values[0] - tv.auroc_lo.values[0]],
            [tv.auroc_hi.values[0] - sub.AUROC.values[0]],
        ],
        fmt=MK[nm],
        ms=4.0,
        color=col,
        ecolor=col,
        elinewidth=LW_STD,
        capsize=1.8,
        clip_on=False,
    )
    a1.errorbar(
        np.arange(1, 4) + dx,
        sub.AUROC.values[1:],
        yerr=sub.AUROC_sd.values[1:],
        fmt=MK[nm],
        ms=4.0,
        color=col,
        ecolor=col,
        elinewidth=LW_STD,
        capsize=1.8,
        clip_on=False,
    )
a1.set_xticks(range(4))
a1.set_xticklabels(LAB, fontsize=6.5)
a1.set_xlim(-0.4, 3.4)
a1.set_ylim(0.48, 0.80)
a1.set_yticks([0.5, 0.6, 0.7, 0.8])
a1.axhline(0.5, color=MUTE, lw=LW_STD, ls=(0, (3, 2)), zorder=1)
a1.text(3.35, 0.508, "chance", fontsize=6.0, color=MUTE, ha="right", va="bottom")
a1.set_ylabel("AUROC", fontsize=7.0, labelpad=1.5)
ya = legend_y(0.600, 0.32, AXH1)
a1.plot([1.02], [ya[0]], marker=MK["DILIrank"], ms=4.0, color=DILI, clip_on=False)
a1.text(1.14, ya[0], "DILIrank", fontsize=6.8, color=DILI, va="center")
a1.plot([1.02], [ya[1]], marker=MK["DICTrank"], ms=4.0, color=DICT, clip_on=False)
a1.text(1.14, ya[1], "DICTrank", fontsize=6.8, color=DICT, va="center")

# ===================================================== b  calibration does not
# Every model x representation combination, not just the primary one: the
# grid files carry the calibration error of all 16 per dataset at each of
# the four settings, so the panel can show the measurements themselves.
lx, tx, axx = R1[1]
P(lx, TITY1, "b")
TT(tx, TITY1, "Calibration error (ECE)")
b1 = mini(axx, AXY1, AXW1, AXH1)
gc = pd.read_csv(f"{ROOT}/results/grid_calibration.csv")
g3 = pd.read_csv(f"{ROOT}/results/grid_r3.csv")[["dataset", "rep", "model", "r3_ece_random"]]
grid = gc.merge(g3, on=["dataset", "rep", "model"], how="inner")
SETTINGS = [
    ("T", "ece_temporal"),
    ("R1", "r1_ece_random"),
    ("R2", "r2_ece_random"),
    ("R3", "r3_ece_random"),
]
PRIMARY = ("ECFP4+desc", "XGBoost")
GREY_PT = "#8C9196"  # 3.18:1 on white, so the cloud survives printing
rng = np.random.default_rng(0)
OFF, JIT, MEDW = 0.36, 0.055, 0.13
for k, (lab, colname) in enumerate(SETTINGS):
    for j, (nm, col) in enumerate((("DILIrank", DILI), ("DICTrank", DICT))):
        sub = grid[grid.dataset == nm]
        v = sub[colname].values
        cx = k + (j - 0.5) * OFF
        b1.plot(
            cx + rng.uniform(-JIT, JIT, len(v)),
            v,
            MK[nm],
            ms=2.2,
            color=GREY_PT,
            mew=0,
            ls="none",
            zorder=2,
        )
        b1.plot(
            [cx - MEDW, cx + MEDW],
            [np.median(v)] * 2,
            color=col,
            lw=LW_HEAVY,
            solid_capstyle="butt",
            zorder=4,
        )
        pv = sub[(sub.rep == PRIMARY[0]) & (sub.model == PRIMARY[1])][colname]
        b1.plot(
            [cx],
            pv.values[:1],
            MK[nm],
            ms=4.5,
            color=col,
            mec="white",
            mew=0.5,
            ls="none",
            zorder=5,
        )
b1.set_xticks(range(4))
b1.set_xticklabels(LAB, fontsize=6.5)
b1.set_xlim(-0.5, 3.5)
b1.set_ylim(0, 0.70)
b1.set_yticks([0, 0.2, 0.4, 0.6])
b1.set_ylabel("ECE", fontsize=7.0, labelpad=1.5)
# key: both shapes and both colours, so no icon stands for one dataset only
yk = legend_y(0.675, 0.70, AXH1, n=3)
for xx, mk in ((0.52, MK["DILIrank"]), (0.72, MK["DICTrank"])):
    b1.plot([xx], [yk[0]], mk, ms=2.2, color=GREY_PT, mew=0, ls="none")
for xx, mk, cc in ((0.52, MK["DILIrank"], DILI), (0.72, MK["DICTrank"], DICT)):
    b1.plot([xx], [yk[1]], mk, ms=4.5, color=cc, mec="white", mew=0.5, ls="none")
b1.plot(
    [0.52 - MEDW / 2, 0.52 + MEDW / 2], [yk[2]] * 2, color=DARK, lw=LW_HEAVY, solid_capstyle="butt"
)
for i, lb in enumerate(("16 combinations", "primary configuration", "median")):
    b1.text(0.86, yk[i], lb, fontsize=6.0, color=DARK, va="center")

# ===================================================== c  Murphy decomposition
# One encoded quantity, named on the axis, so the panel needs no key: the
# coloured part is the calibration share and the grey remainder is the loss
# of resolution. The Brier score decomposes as reliability - resolution +
# uncertainty, so these two components do not sum to the rise in the score;
# the rise itself is printed above each bar.
lx, tx, axx = R2[0]
P(lx, TITY2, "c")
TT(tx, TITY2, "Brier decomposition (share)")
c1 = mini(axx, AXY2, AXW2, AXH2)
for i, nm in enumerate(["DILIrank", "DICTrank"]):
    r = bd[bd.dataset == nm].iloc[0]
    col = DILI if nm == "DILIrank" else DICT
    rel = r.pct_from_reliability_A
    c1.bar(i, 100.0, 0.52, color=REST_C, zorder=2)
    c1.bar(i, rel, 0.52, color=col, zorder=3)
    c1.text(
        i, rel / 2, f"{rel:.1f}%", fontsize=6.0, color="white", ha="center", va="center", zorder=5
    )
    c1.text(
        i,
        103.0,
        f"Brier\n+{r.brier_temporal - r.brier_random_mean:.3f}",
        fontsize=6.0,
        color=DARK,
        ha="center",
        va="bottom",
        linespacing=1.15,
    )
c1.set_xticks([0, 1])
c1.set_xticklabels(["DILIrank", "DICTrank"], fontsize=6.5)
c1.set_xlim(-0.65, 1.65)
c1.set_ylim(0, 132)
c1.set_yticks([0, 50, 100])
c1.set_ylabel("share from calibration (%)", fontsize=7.0, labelpad=1.5)
c1.spines["left"].set_bounds(0, 100)  # the headroom is for the label, not the scale

# ===================================================== d e  reliability curves
cache = f"{HERE}/probs_cache.pkl"


def cache_key():
    """What the cached predictions actually depend on: the two data files and
    the four functions that turn them into probabilities. Keying on the mtime
    of the whole of make_figures.py fired every time any other figure in it
    was edited, which trains the reader to ignore the warning."""
    import ast as _ast
    import hashlib

    h = hashlib.sha1()
    for d in ("dilirank2_with_year.csv", "dictrank_processed.csv"):
        h.update(open(f"{ROOT}/data/processed/{d}", "rb").read())
    with open(f"{ROOT}/src/make_figures.py", encoding="utf-8") as _f:
        text = _f.read()
    lines = text.split("\n")
    want = ("featurize", "make_model", "load", "get_probs")
    for node in _ast.parse(text).body:
        if isinstance(node, _ast.FunctionDef) and node.name in want:
            h.update("\n".join(lines[node.lineno - 1 : node.end_lineno]).encode())
        if isinstance(node, _ast.Assign) and any(
            getattr(t, "id", "") in ("CUTOFF", "SEED", "N_BITS", "RADIUS") for t in node.targets
        ):
            h.update(lines[node.lineno - 1].encode())
    return h.hexdigest()


pk, key = None, cache_key()
if os.path.exists(cache):
    blob = pickle.load(open(cache, "rb"))
    if isinstance(blob, dict) and blob.get("key") == key:
        pk = blob["data"]
if pk is None:
    sys.path.insert(0, f"{ROOT}/src")
    os.environ.setdefault("FIG_OUT", f"{HERE}/_tmpfig")
    import make_figures as MF

    K.apply_rc()  # make_figures overrides rcParams with its own
    pk = {}
    for nm, path in (
        ("DILIrank", MF.PROC / "dilirank2_with_year.csv"),
        ("DICTrank", MF.PROC / "dictrank_processed.csv"),
    ):
        y_t, p_t, y_r, p_r = MF.get_probs(MF.load(path))
        pk[nm] = dict(y_t=y_t, p_t=p_t, y_r=y_r, p_r=p_r)
    pickle.dump({"key": key, "data": pk}, open(cache, "wb"))


def relc(y, p, nb=10):
    e = np.linspace(0, 1, nb + 1)
    xs, ys, ns = [], [], []
    for i in range(nb):
        m = (p >= e[i]) & (p <= 1 if i == nb - 1 else p < e[i + 1])
        if m.sum() >= 3:
            xs.append(p[m].mean())
            ys.append(y[m].mean())
            ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


for i, (nm, col, letter) in enumerate((("DILIrank", DILI, "d"), ("DICTrank", DICT, "e"))):
    lx, tx, axx = R2[i + 1]
    P(lx, TITY2, letter)
    K.TTD(ax, tx, TITY2, "Reliability", nm, col)
    a = mini(axx, AXY2, AXW2, AXH2)  # 34 x 34 mm, so the diagonal is 45 deg
    d = pk[nm]
    a.plot([0, 1], [0, 1], ls=(0, (1.5, 1.8)), color=MUTE, lw=LW_HAIR, zorder=1)
    xr, yr, nr = relc(d["y_r"], d["p_r"])
    xt, yt, nt = relc(d["y_t"], d["p_t"])
    a.plot(xr, yr, ls=(0, (3.5, 2.5)), color=MUTE, lw=LW_STD, zorder=2)
    a.scatter(
        xr,
        yr,
        s=6 + 26 * nr / nr.max(),
        facecolor="white",
        marker="o",
        edgecolor=MUTE,
        linewidth=LW_STD,
        zorder=3,
    )
    a.plot(xt, yt, ls="-", color=col, lw=LW_STD, zorder=2)
    a.scatter(
        xt,
        yt,
        s=6 + 26 * nt / nt.max(),
        facecolor=col,
        marker=MK[nm],
        edgecolor=col,
        linewidth=LW_STD,
        zorder=3,
    )
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)
    a.set_xticks([0, 0.5, 1.0])
    a.set_yticks([0, 0.5, 1.0])
    a.set_xlabel("mean predicted probability", fontsize=6.4, labelpad=1.5)
    a.set_ylabel("observed positive fraction", fontsize=6.4, labelpad=1.5)
    yd = legend_y(0.955, 1.0, AXH2)
    a.text(0.051, yd[0], "random split", fontsize=6.8, color=MUTE, va="center")
    a.text(0.051, yd[1], "time split", fontsize=6.8, color=col, va="center")

# marker area carries the bin count, and nothing else in the panel says so
ax.text(
    (R2[1][2] + R2[2][2] + AXW2) / 2.0,
    1.6,
    "in (d) and (e) the marker area is the number of compounds in the bin",
    fontsize=6.0,
    color=MUTE,
    va="baseline",
    ha="center",
)

K.save(fig, ax, "Fig2_calibration_collapse", W, H)
