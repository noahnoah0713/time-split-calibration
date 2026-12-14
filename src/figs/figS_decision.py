"""Additional file figure - net benefit against the threshold probability.

Net benefit is TP/N - (FP/N) x p/(1-p), where p is the threshold probability
at which a decision maker trades a missed positive against a wrongly flagged
negative. 170 mm wide.
"""

import pandas as pd

import figkit as K
from figkit import DILI, DICT, DARK, MUTE, REF, LW_HAIR, LW_STD, LEG_MM, ROOT

W, H = 170.0, 59.65
fig, ax = K.canvas(W, H)
TITY, AXY, AXH, AXW = 53.60, 9.80, 38.0, 60.0
COL = [(1.0, 6.0, 19.0), (91.0, 96.0, 109.0)]
# The Korean strings are values stored in results/*.csv, so they are
# lookup keys, not display text; the drawn label is the English one.
ARMS = [
    ("A. time split without recalibration", "no recalibration", "-"),
    ("B. time split + Platt (training set)", "Platt", (0, (3, 2))),
    ("C. time split + prior-shift correction", "prior-shift", (0, (1.2, 1.4))),
]

REF_DASH = (0, (4.0, 1.4, 1.0, 1.4))  # not the dotted arm pattern

dc = pd.read_csv(f"{ROOT}/results/decision_curve.csv")

for (nm, col), (lx, tx, axx), letter in zip((("DILIrank", DILI), ("DICTrank", DICT)), COL, "ab"):
    K.P(ax, lx, TITY, letter)
    K.TTD(ax, tx, TITY, "Net benefit", nm, col)
    a = K.mini(ax, axx, AXY, AXW, AXH)
    d = dc[dc.dataset == nm]
    base = d[d.arm == ARMS[0][0]].sort_values("p_t")
    a.axhline(0.0, color=REF, lw=LW_HAIR, zorder=1)
    a.plot(base.p_t, base.nb_treat_all, ls=REF_DASH, color=MUTE, lw=LW_STD, zorder=2)
    for key, lab, ls in ARMS:
        s = d[d.arm == key].sort_values("p_t")
        a.plot(s.p_t, s.net_benefit, ls=ls, color=col, lw=LW_STD, zorder=3)
    lo, hi = float(base.p_t.min()), float(base.p_t.max())
    # from zero, so that the first point reads as the start of the data
    a.set_xlim(0.0, hi + 0.03)
    a.set_xticks([0, 0.2, 0.4, 0.6])
    # one scale for both panels: 0.2 of net benefit is the same height in
    # each, so the two can be compared by eye
    # Low enough for the flag-every-compound curve, which reaches -0.731 at the
    # highest threshold; at -0.52 it ran off the bottom of panel a at about 0.54
    # and the arm the text compares against could not be read there.
    ylo, yhi = -0.80, 0.82
    a.set_ylim(ylo, yhi)
    a.set_yticks([-0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8])
    a.set_xlabel("threshold probability", fontsize=6.4, labelpad=1.5)
    a.set_ylabel("net benefit", fontsize=7.0, labelpad=1.5)
    if letter == "a":
        step = LEG_MM * (yhi - ylo) / AXH  # 3.7 mm in this panel's units
        for i, (_, lab, ls) in enumerate(ARMS + [(None, "flag every compound", REF_DASH)]):
            yy = yhi - 0.055 - i * step
            cc = DARK if i < 3 else MUTE
            a.plot([0.03, 0.10], [yy] * 2, ls=ls, color=cc, lw=LW_STD)
            a.text(0.125, yy, lab, fontsize=6.4, color=DARK, va="center")

K.save(fig, ax, "FigS3_decision_curve", W, H)
