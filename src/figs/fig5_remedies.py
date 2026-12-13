"""Fig 5 - what repairs the calibration and what does not.

Post hoc recalibration recovers part of it and the conformal guarantee breaks
(a, b); refitting every year with recalibration is the one arm that works, and
it decays as the labels mature more slowly (c, d).
170 mm wide. Everything shared lives in figkit.
"""

import numpy as np
import pandas as pd

import figkit as K
from figkit import DILI, DICT, MK, DARK, REF, LW_HAIR, LW_STD, LEG_MM, ROOT

W, H = 170.0, 109.70
fig, ax = K.canvas(W, H)


def P(x, y, L):
    return K.P(ax, x, y, L)


def TT(x, y, t):
    return K.TT(ax, x, y, t)


def mini(x, y, w, h):
    return K.mini(ax, x, y, w, h)


AXH, AXW = 34.0, 53.8
TITY1, AXY1 = 103.65, 63.85
TITY2, AXY2 = 49.60, 9.80
LCOL = (1.0, 6.0, 27.0)
RCOL = (89.0, 94.0, 115.0)
OFF = 0.19
DS = (("DILIrank", DILI), ("DICTrank", DICT))
# The Korean strings are values stored in results/*.csv, so they are
# lookup keys, not display text; the drawn label is the English one.
KEY = {"DILIrank": "DILIrank (hepatotoxicity)", "DICTrank": "DICTrank (cardiotoxicity)"}

rec = pd.read_csv(f"{ROOT}/results/recalibration_results.csv")
cp = pd.read_csv(f"{ROOT}/results/conformal_prediction.csv")
pq = pd.read_csv(f"{ROOT}/results/prequential_retraining.csv")
dl = pd.read_csv(f"{ROOT}/results/prequential_delay_delta.csv")
gc = pd.read_csv(f"{ROOT}/results/grid_calibration.csv")
GREY_PT = "#8C9196"  # 3.18:1 on white, so the cloud survives printing
rng = np.random.default_rng(0)

# The Korean strings are values stored in results/*.csv, so they are
# lookup keys, not display text; the drawn label is the English one.
METH = [
    ("A. none (fit on all training data)", "none"),
    ("A'. none (calibration set held out of the fit)", "none, smaller fit"),
    ("B. Platt (inside the training set)", "Platt"),
    ("C. isotonic (inside the training set)", "isotonic"),
    ("D. prior-shift correction", "prior-shift"),
    ("E. oracle Platt (upper bound)", "oracle Platt"),
]
# The Korean strings are values stored in results/*.csv, so they are
# lookup keys, not display text; the drawn label is the English one.
ARM = [
    ("P0. fixed model", "fixed model"),
    ("P1. refit each year", "refit each year"),
    ("P2. refit and recalibrate", "refit and recalibrate"),
]
STEP = LEG_MM / (AXH / 6.0)


# ================================================= a  the recalibration ladder
lx, tx, axx = LCOL
P(lx, TITY1, "a")
TT(tx, TITY1, "Recalibration ladder")
a1 = mini(axx, AXY1, AXW, AXH)
n = len(METH)
for j, (nm, col) in enumerate(DS):
    d = rec[rec.dataset == KEY[nm]].set_index("method")
    for i, (k, _) in enumerate(METH):
        y = n - 1 - i - (j - 0.5) * OFF * 2
        a1.plot([0, d.loc[k, "ECE"]], [y, y], "-", color=REF, lw=LW_HAIR, zorder=2)
        a1.plot(
            [d.loc[k, "ECE"]],
            [y],
            MK[nm],
            ms=3.6,
            color=col,
            mec="white",
            mew=0.4,
            ls="none",
            zorder=3,
        )
a1.set_yticks(range(n))
a1.set_yticklabels([lab for _, lab in reversed(METH)], fontsize=6.2)
a1.set_ylim(-0.6, n - 0.4)
a1.set_xlim(0, 0.50)
a1.set_xticks([0, 0.2, 0.4])
a1.set_xlabel("ECE on the held-out set", fontsize=6.4, labelpad=1.5)
# the two bottom rows reach only 0.05 and 0.24, so the right-hand strip
# below x = 0.3 is free of stems. The pair is one legend stack at the shared
# pitch, tagged so the row pitch governs its spacing rather than the
# accidental-proximity rule, which is what the gid is for.
a1.text(0.49, 0.50, "DILIrank", fontsize=6.8, color=DILI, ha="right", va="center", gid="leg_a")
a1.text(
    0.49,
    0.50 - STEP,
    "DICTrank",
    fontsize=6.8,
    color=DICT,
    ha="right",
    va="center",
    gid="leg_a",
)

# ============================================= b  where the guarantee breaks
lx, tx, axx = RCOL
P(lx, TITY1, "b")
TT(tx, TITY1, "Conformal coverage")
b1 = mini(axx, AXY1, AXW, AXH)
LEVELS = [(0.1, "90% target"), (0.2, "80% target")]
for i, (al, lab) in enumerate(LEVELS):
    yr = len(LEVELS) - 1 - i
    # the nominal level belongs to its own row only
    b1.plot(
        [1 - al] * 2, [yr - 0.45, yr + 0.45], ls=(0, (2.5, 1.8)), color=REF, lw=LW_HAIR, zorder=1
    )
    for j, (nm, col) in enumerate(DS):
        r = cp[(cp.dataset == nm) & (np.isclose(cp.alpha, al))].iloc[0]
        y = len(LEVELS) - 1 - i - (j - 0.5) * OFF * 2
        b1.plot(
            [r.coverage_negative_temporal, r.marginal_coverage_random],
            [y, y],
            "-",
            color=col,
            lw=LW_STD,
            zorder=2,
        )
        # the same coverage for all 16 model x representation combinations:
        # not one of them reaches the nominal level
        g = gc[gc.dataset == nm][f"conf{int(100 * (1 - al))}_marginal"].values
        b1.plot(
            g + rng.uniform(-0.004, 0.004, len(g)),
            np.full(len(g), y + 0.105),
            "o",
            ms=1.9,
            color=GREY_PT,
            mew=0,
            ls="none",
            zorder=3,
        )
        b1.plot(
            [r.marginal_coverage_random],
            [y],
            MK[nm],
            ms=3.6,
            mfc="white",
            mec=col,
            mew=0.9,
            ls="none",
            zorder=4,
        )
        b1.plot(
            [r.marginal_coverage_temporal],
            [y],
            MK[nm],
            ms=3.6,
            color=col,
            mec="white",
            mew=0.4,
            ls="none",
            zorder=4,
        )
        b1.plot(
            [r.coverage_negative_temporal],
            [y],
            "v",
            ms=3.2,
            color=col,
            mec="white",
            mew=0.4,
            ls="none",
            zorder=4,
        )
b1.set_yticks(range(len(LEVELS)))
b1.set_yticklabels([lab for _, lab in reversed(LEVELS)], fontsize=6.2)
b1.set_ylim(-1.90, len(LEVELS) - 0.15)
b1.set_xlim(0.18, 1.02)
b1.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
b1.set_xlabel("empirical coverage", fontsize=6.4, labelpad=1.5)
BSTEP = LEG_MM / (AXH / 3.75)  # 3.7 mm in this panel's row units
for i, (open_, mk1, mk2, lab) in enumerate(
    (
        (True, MK["DILIrank"], MK["DICTrank"], "random split"),
        (False, MK["DILIrank"], MK["DICTrank"], "time split"),
        (False, "v", "v", "time split, negative class"),
        (None, "o", "o", "time split, 16 combinations"),
    )
):
    yy = -0.42 - i * BSTEP
    if open_ is None:
        b1.plot([0.225, 0.255, 0.285], [yy] * 3, "o", ms=1.9, color=GREY_PT, mew=0, ls="none")
        b1.text(0.325, yy, lab, fontsize=6.0, color=DARK, va="center")
        continue
    for xx, mk, cc in ((0.225, mk1, DILI), (0.285, mk2, DICT)):
        if open_:
            b1.plot([xx], [yy], mk, ms=3.4, mfc="white", mec=cc, mew=0.9, ls="none")
        else:
            b1.plot([xx], [yy], mk, ms=3.4, color=cc, mec="white", mew=0.4, ls="none")
    b1.text(0.325, yy, lab, fontsize=6.0, color=DARK, va="center")

# ====================================== c  retraining in the deployment sim
lx, tx, axx = LCOL
P(lx, TITY2, "c")
TT(tx, TITY2, "Annual retraining")
c1 = mini(axx, AXY2, AXW, AXH)
m = len(ARM)
for j, (nm, col) in enumerate(DS):
    d = pq[(pq.dataset == nm)].set_index("arm")
    for i, (k, _) in enumerate(ARM):
        y = m - 1 - i - (j - 0.5) * OFF * 2
        c1.plot([0, d.loc[k, "ece"]], [y, y], "-", color=REF, lw=LW_HAIR, zorder=2)
        c1.plot(
            [d.loc[k, "ece"]],
            [y],
            MK[nm],
            ms=3.6,
            color=col,
            mec="white",
            mew=0.4,
            ls="none",
            zorder=3,
        )
c1.set_yticks(range(m))
c1.set_yticklabels([lab for _, lab in reversed(ARM)], fontsize=6.2)
c1.set_ylim(-0.6, m - 0.4)
c1.set_xlim(0, 0.50)
c1.set_xticks([0, 0.2, 0.4])
c1.set_xlabel("ECE in the expanding-window simulation", fontsize=6.4, labelpad=1.5)

# ============================================= d  and how label delay erodes it
lx, tx, axx = RCOL
P(lx, TITY2, "d")
TT(tx, TITY2, "Label delay")
d1 = mini(axx, AXY2, AXW, AXH)
d1.axhline(0.0, color=REF, lw=LW_HAIR, ls=(0, (2.5, 1.8)), zorder=1)
sub = dl[dl.vs == "P0. fixed model"]
for j, (nm, col) in enumerate(DS):
    for k, (arm, _) in enumerate(ARM[1:]):
        d = sub[(sub.dataset == nm) & (sub.arm == arm)].sort_values("delay")
        style = "-" if k else (0, (3, 2))
        d1.fill_between(d.delay, d.lo, d.hi, color=col, alpha=0.13, lw=0, zorder=2)
        d1.plot(d.delay, d.dece, ls=style, color=col, lw=LW_STD, zorder=3)
        d1.plot(
            d.delay, d.dece, MK[nm], ms=3.0, color=col, mec="white", mew=0.4, ls="none", zorder=4
        )
d1.set_xlim(-0.35, 5.35)
d1.set_ylim(-0.23, 0.06)
d1.set_xticks([0, 1, 2, 3, 5])
d1.set_yticks([-0.2, -0.1, 0])
d1.set_xlabel("assumed years for a label to mature", fontsize=6.4, labelpad=1.5)
d1.set_ylabel("change in ECE against the fixed model", fontsize=7.0, labelpad=1.5)
d1.plot([0.05, 0.75], [0.038] * 2, "-", color=DARK, lw=LW_STD)
d1.text(0.95, 0.038, "refit and recalibrate", fontsize=6.0, color=DARK, va="center", gid="leg_d")
d1.plot([0.05, 0.75], [0.014] * 2, ls=(0, (3, 2)), color=DARK, lw=LW_STD)
d1.text(0.95, 0.014, "refit only", fontsize=6.0, color=DARK, va="center", gid="leg_d")

K.save(fig, ax, "Fig5_remedies", W, H)
