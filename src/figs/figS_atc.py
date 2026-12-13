"""Additional file figure - discrimination by first-level ATC class.

Every class is drawn, including the ones the study's own power rule excludes,
so that the one comparison the text makes can be read against the strata it
was chosen from. 170 mm wide.
"""

import numpy as np
import pandas as pd

import figkit as K
from figkit import DILI, DICT, INK, DARK, MUTE, REF, RULE, LW_HAIR, LW_STD, ROOT

W, H = 170.0, 64.0
fig, ax = K.canvas(W, H)
TITY, AXY, AXH, AXW = 57.60, 13.00, 36.0, 56.0
XNAME = 32.0  # the class names, written once
COL = [(1.0, 6.0, 34.0), (100.7, 105.7, 108.7)]
ORDER = ["A", "B", "C", "J", "L", "N", "V"]  # the ATC order itself
# the rule used everywhere else in this work
MIN_N, MIN_MINOR = 40, 10
# L against the other classes, within the exploratory family
LQ = {"DILIrank": (0.021, 0.126), "DICTrank": (0.552, 0.662)}
TINT = {"DILIrank": "#CCE4F2", "DICTrank": "#F7DCCC"}  # as in the curation figure

at = pd.read_csv(f"{ROOT}/results/atc_stratified.csv")
NAME = {r.atc: f"{r.atc} {r['name']}" for _, r in at.iterrows()}

# one row order for both panels, so a class sits at the same height in each
for i, code in enumerate(ORDER):
    y = AXY + AXH * (len(ORDER) - 0.5 - i) / len(ORDER)
    ax.text(
        XNAME,
        y,
        NAME[code],
        fontsize=6.0,
        color=INK if code == "L" else DARK,
        va="center",
        ha="right",
    )

for (nm, col), (lx, tx, axx) in zip((("DILIrank", DILI), ("DICTrank", DICT)), COL):
    K.P(ax, lx, TITY, "a" if nm == "DILIrank" else "b")
    K.TTD(ax, tx, TITY, "ATC classes", nm, col)
    a_ = K.mini(ax, axx, AXY, AXW, AXH)
    d = at[at.dataset == nm].set_index("atc")
    a_.axvline(0.5, color=REF, lw=LW_HAIR, ls=(0, (2.5, 1.8)), zorder=1)
    top = len(ORDER) - 1
    for i, code in enumerate(ORDER):
        y = top - i
        r = d.loc[code]
        pos = int(round(r.n * r.pos_rate))
        ok = (r.n >= MIN_N) and (min(pos, int(r.n) - pos) >= MIN_MINOR)
        if np.isnan(r.auroc):
            a_.text(0.52, y, "no positives", fontsize=5.8, color=MUTE, va="center", ha="left")
        else:
            lo, hi = min(0.5, r.auroc), max(0.5, r.auroc)
            a_.barh(
                y,
                hi - lo,
                0.62,
                left=lo,
                zorder=3,
                color=col if ok else TINT[nm],
                edgecolor="none" if ok else col,
                linewidth=0.0 if ok else LW_STD,
            )
            # the value, so the length does not have to be read off the axis
            a_.text(
                hi + 0.012 if r.auroc >= 0.5 else lo - 0.012,
                y,
                f"{r.auroc:.2f}",
                fontsize=5.5,
                color=DARK,
                va="center",
                ha="left" if r.auroc >= 0.5 else "right",
            )
        a_.text(
            1.02,
            y,
            str(int(r.n)),
            fontsize=6.0,
            color=MUTE,
            va="center",
            ha="left",
            transform=a_.get_yaxis_transform(),
        )
    a_.text(
        1.02,
        top + 0.95,
        "n",
        fontsize=6.0,
        color=DARK,
        va="center",
        ha="left",
        transform=a_.get_yaxis_transform(),
    )
    a_.plot(
        [1.015, 1.075],
        [top + 0.62] * 2,
        color=RULE,
        lw=LW_HAIR,
        transform=a_.get_yaxis_transform(),
        clip_on=False,
        zorder=1,
    )
    a_.set_yticks([])
    a_.set_ylim(-0.7, top + 0.7)
    a_.set_xlim(0.0, 1.0)
    a_.set_xticks([0, 0.5, 1.0])
    a_.set_xticklabels(["0", "0.5", "1.0"], fontsize=6.2)
    a_.set_xticks([0.25, 0.75], minor=True)
    a_.tick_params(axis="x", which="minor", length=1.2, width=LW_HAIR)
    a_.set_xlabel("AUROC on the time-split held-out set", fontsize=6.4, labelpad=1.5)
    a_.spines["left"].set_visible(False)
    p_, q_ = LQ[nm]
    K.TT(
        ax,
        tx,
        TITY - 4.2,
        f"Class L against the rest: p = {p_:.3f}, q = {q_:.3f}",
        fs=6.0,
        color=MUTE,
    )

# the hollow bars carry the caveat, so the key has to be in the graphic
K.rect(ax, 34.0, 3.1, 2.1, 2.1, fc=TINT["DILIrank"], ec=DILI, lw=LW_STD)
K.rect(ax, 36.1, 3.1, 2.1, 2.1, fc=TINT["DICTrank"], ec=DICT, lw=LW_STD)
ax.text(
    39.8,
    3.45,
    "pale: n < 40 or fewer than ten in the smaller class",
    fontsize=6.0,
    color=DARK,
    va="baseline",
    ha="left",
)
# filled in the dataset colour, so the swatch carries both
# each key sits under the panel whose axis it starts with
K.rect(ax, 108.0, 3.1, 2.1, 2.1, fc=DILI, ec="none")
K.rect(ax, 110.1, 3.1, 2.1, 2.1, fc=DICT, ec="none")
ax.text(
    113.8, 3.45, "filled: meets both counts", fontsize=6.0, color=DARK, va="baseline", ha="left"
)

K.save(fig, ax, "FigS4_atc_stratified", W, H)
