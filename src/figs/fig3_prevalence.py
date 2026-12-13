"""Fig 3 - the prevalence gap is the mechanism.

Random partitions only, with no temporal ordering: the held-out set is fixed
at the size and positive rate of the time-split held-out set, the training
set is fixed in size, and only the training positive rate is varied.
170 mm wide, two panels. Everything shared lives in figkit.
"""

import pandas as pd

import figkit as K
from figkit import DILI, DICT, MK, DARK, REF, LW_HAIR, LW_STD, LEG_MM, ROOT

W, H = 170.0, 59.65
fig, ax = K.canvas(W, H)


def P(x, y, L):
    return K.P(ax, x, y, L)


def TT(x, y, t):
    return K.TT(ax, x, y, t)


def mini(x, y, w, h):
    return K.mini(ax, x, y, w, h)


TITY, AXY, AXH, AXW = 53.60, 9.80, 38.0, 60.0
COL = [(1.0, 6.0, 19.0), (91.0, 96.0, 109.0)]
XLIM = (-0.47, 0.55)

sw = pd.read_csv(f"{ROOT}/results/prevalence_sweep.csv")
ft = pd.read_csv(f"{ROOT}/results/prevalence_sweep_fit.csv")
DS = (("DILIrank", DILI), ("DICTrank", DICT))


def legend_y(top, span, h_mm, n=2):
    step = LEG_MM * span / h_mm
    return [top - i * step for i in range(n)]


# ============================================ a  calibration error vs the gap
lx, tx, axx = COL[0]
P(lx, TITY, "a")
TT(tx, TITY, "Calibration error (ECE)")
a1 = mini(axx, AXY, AXW, AXH)
a1.axvline(0.0, color=REF, lw=LW_HAIR, ls=(0, (2.5, 1.8)), zorder=1)
for nm, col in DS:
    d = sw[sw.dataset == nm].sort_values("gap")
    a1.plot(d.gap, d.ece, "-", color=col, lw=LW_STD, zorder=2)
    a1.errorbar(
        d.gap,
        d.ece,
        yerr=d.ece_se,
        fmt="none",
        ecolor=col,
        elinewidth=LW_STD,
        capsize=1.2,
        zorder=3,
    )
    a1.plot(d.gap, d.ece, MK[nm], ms=3.4, color=col, mec="white", mew=0.4, ls="none", zorder=4)
    obs = d[d.is_pre2010_rate]
    a1.plot(obs.gap, obs.ece, MK[nm], ms=5.4, mfc="white", mec=col, mew=1.2, ls="none", zorder=5)
a1.set_xlim(*XLIM)
a1.set_ylim(0, 0.60)
a1.set_xticks([-0.4, -0.2, 0, 0.2, 0.4])
a1.set_yticks([0, 0.2, 0.4, 0.6])
a1.set_xlabel("training − held-out prevalence gap", fontsize=6.4, labelpad=1.5)
a1.set_ylabel("ECE", fontsize=7.0, labelpad=1.5)
# the curves are labelled where they run, so the only key left is the one
# the reader cannot infer: what the open marker means
a1.text(0.25, 0.400, "DILIrank", fontsize=6.8, color=DILI, ha="center", va="center")
a1.text(-0.30, 0.500, "DICTrank", fontsize=6.8, color=DICT, ha="center", va="center")
# right of the zero-gap rule: on the left the label ran across that rule
for xx, mk, cc in ((0.055, MK["DILIrank"], DILI), (0.108, MK["DICTrank"], DICT)):
    a1.plot([xx], [0.105], mk, ms=5.4, mfc="white", mec=cc, mew=1.2, ls="none")
a1.text(0.148, 0.105, "the time split", fontsize=6.8, color=DARK, va="center")

# ============================================ b  relative to the zero-gap value
lx, tx, axx = COL[1]
P(lx, TITY, "b")
TT(tx, TITY, "Ratio to the zero-gap value")
b1 = mini(axx, AXY, AXW, AXH)
b1.axvline(0.0, color=REF, lw=LW_HAIR, ls=(0, (2.5, 1.8)), zorder=1)
b1.axhline(1.0, color=REF, lw=LW_HAIR, ls=(0, (2.5, 1.8)), zorder=1)
for nm, col in DS:
    d = sw[sw.dataset == nm].sort_values("gap")
    z = d[d.is_test_rate].iloc[0]
    # AUROC sits under ECE, so the series that carries the claim stays whole
    # where the two cross
    b1.plot(d.gap, d.auroc / z.auroc, ls=(0, (3, 2)), color=col, lw=LW_STD, zorder=2)
    b1.plot(
        d.gap, d.auroc / z.auroc, MK[nm], ms=3.4, mfc="white", mec=col, mew=0.8, ls="none", zorder=3
    )
    b1.plot(d.gap, d.ece / z.ece, "-", color=col, lw=LW_STD, zorder=4)
    b1.plot(
        d.gap, d.ece / z.ece, MK[nm], ms=3.4, color=col, mec="white", mew=0.4, ls="none", zorder=5
    )
b1.set_yscale("log")
b1.set_xlim(*XLIM)
b1.set_ylim(0.93, 3.1)
b1.set_xticks([-0.4, -0.2, 0, 0.2, 0.4])
b1.set_yticks([1, 1.5, 2, 3])
b1.set_yticks([], minor=True)
b1.set_yticklabels(["1×", "1.5×", "2×", "3×"], fontsize=6.2)
b1.set_xlabel("training − held-out prevalence gap", fontsize=6.4, labelpad=1.5)
b1.set_ylabel("ratio to the value at gap 0", fontsize=7.0, labelpad=1.5)
b1.text(0.33, 2.60, "ECE", fontsize=6.8, color=DARK, ha="left", va="center")
b1.text(0.33, 1.25, "AUROC", fontsize=6.8, color=DARK, ha="left", va="center")

K.save(fig, ax, "Fig3_prevalence_gap", W, H)
