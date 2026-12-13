"""Additional file figure - how the matched point was found.

Non-temporal splits are built by ranking compounds on a mixture of an axis
rank and a random rank; alpha tunes how far the split departs from random.
The matched point is the alpha at which the split carries the same era
classification AUC as the time split. 170 mm wide.
"""

import pandas as pd

import figkit as K
from figkit import DILI, DICT, MK, DARK, REF, LW_HAIR, LW_STD, LEG_MM, ROOT

W, H = 170.0, 59.65
fig, ax = K.canvas(W, H)
TITY, AXY, AXH, AXW = 53.60, 9.80, 38.0, 60.0
COL = [(1.0, 6.0, 19.0), (91.0, 96.0, 109.0)]
# The Korean strings are values stored in results/*.csv, so they are
# lookup keys, not display text; the drawn label is the English one.
AXES = [
    ("A1. molecular weight", "molecular weight", "-"),
    ("A2. logP", "logP", (0, (3, 2))),
    ("A3. random direction", "random direction", (0, (1.2, 1.4))),
]

sw = pd.read_csv(f"{ROOT}/results/shift_matched_v2.csv")
mt = pd.read_csv(f"{ROOT}/results/shift_matched_v2_matched.csv")

for (nm, col), (lx, tx, axx), letter in zip((("DILIrank", DILI), ("DICTrank", DICT)), COL, "ab"):
    K.P(ax, lx, TITY, letter)
    K.TTD(ax, tx, TITY, "Split axis", nm, col)
    a = K.mini(ax, axx, AXY, AXW, AXH)
    d = sw[sw.dataset == nm]
    t = float(d.shift_auc_temporal.iloc[0])
    a.axhline(t, color=REF, lw=LW_HAIR, ls=(0, (2.5, 1.8)), zorder=1)
    for key, lab, ls in AXES:
        s = d[d.axis == key].sort_values("alpha_num")
        a.plot(s.alpha_num, s.shift_auc, ls=ls, color=col, lw=LW_STD, zorder=3)
        m = mt[(mt.dataset == nm) & (mt.axis == key)].iloc[0]
        a.plot(
            [m.alpha_star],
            [m.shift_auc_matched],
            MK[nm],
            ms=4.6,
            mfc="white",
            mec=col,
            mew=1.1,
            ls="none",
            zorder=4,
        )
    a.set_xlim(-0.05, 1.05)
    a.set_ylim(0.42, 1.03)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    a.set_yticks([0.5, 0.75, 1.0])
    a.set_xlabel("\u03b1, the weight on the split axis", fontsize=6.4, labelpad=1.5)
    a.set_ylabel("era-classification AUC", fontsize=7.0, labelpad=1.5)
    a.text(1.02, t + 0.035, "time split", fontsize=6.4, color=DARK, ha="right", va="center")
    # the weight the matching lands on is the number this figure exists for
    al = sorted(mt[mt.dataset == nm].alpha_star.round(2).unique())
    txt = "\u03b1 = %.2f" % al[0] if len(al) == 1 else "\u03b1 = %.2f\u2013%.2f" % (al[0], al[-1])
    a.text(al[0] - 0.05, t + 0.06, txt, fontsize=6.4, color=col, ha="right", va="center")
    if letter == "a":
        # under the time-split rule and right of the matched point, the one
        # part of the panel no curve enters: every curve crosses that rule at
        # the matched point and stays above it
        step = LEG_MM * 0.61 / AXH
        for i, (_, lab, ls) in enumerate(AXES):
            yy = 0.640 - i * step
            a.plot([0.40, 0.51], [yy] * 2, ls=ls, color=DARK, lw=LW_STD)
            a.text(0.55, yy, lab, fontsize=6.4, color=DARK, va="center")
        yy = 0.640 - 3 * step
        # both marks, because a uses the circle and b the square
        for xx, mk in ((0.420, MK["DILIrank"]), (0.487, MK["DICTrank"])):
            a.plot([xx], [yy], mk, ms=4.6, mfc="white", mec=DARK, mew=1.1, ls="none")
        a.text(0.55, yy, "matched point", fontsize=6.4, color=DARK, va="center")

K.save(fig, ax, "FigS1_alpha_matching", W, H)
