"""Fig 6 - the result does not depend on the configuration or on the cut-off.

Every one of the 32 model x representation combinations loses calibration
(a, b), and the same holds at cut-off years of 2005 and 2015 (c, d).
170 mm wide. Everything shared lives in figkit.
"""

import pandas as pd

import figkit as K
from figkit import DILI, DICT, MK, INK, DARK, REF, RULE, LW_HAIR, LEG_MM, ROOT

W, H = 170.0, 109.70
fig, ax = K.canvas(W, H)


def P(x, y, L):
    return K.P(ax, x, y, L)


def TT(x, y, t):
    return K.TT(ax, x, y, t)


def mini(x, y, w, h):
    return K.mini(ax, x, y, w, h)


BAND_C = "#EDEFF2"
AXH, AXW = 34.0, 53.9
TITY1, AXY1 = 103.65, 63.85
TITY2, AXY2 = 49.60, 9.80
LCOL = (1.0, 6.0, 27.0)
RCOL = (89.0, 94.0, 115.0)
DS = (("DILIrank", DILI), ("DICTrank", DICT))
CUTS = [2005, 2010, 2015]
OFF = 0.17

rm = pd.read_csv(f"{ROOT}/results/robustness_models.csv")
rc = pd.read_csv(f"{ROOT}/results/robustness_cutoff.csv")

MODELS = [
    ("XGBoost", "XGBoost"),
    ("LightGBM", "LightGBM"),
    ("RandomForest", "random forest"),
    ("LogisticReg", "logistic regression"),
]
REPS = [
    ("ECFP4+desc", "ECFP4\n+desc"),
    ("ECFP4", "ECFP4"),
    ("MACCS", "MACCS"),
    ("RDKit desc", "RDKit\ndesc"),
]
VMIN, VMAX = 1.0, 5.5  # one scale for both maps, so they compare
HMW = 38.0  # heatmap width; the rest of the column is the bar


def shade(col, t):
    """col mixed into white at t in [0, 1]."""
    r, g, b = int(col[1:3], 16), int(col[3:5], 16), int(col[5:7], 16)
    return tuple(((255 - c) * (1 - t) + c) / 255.0 for c in (r, g, b))


def heatmap(axis, nm, col):
    d = rm[rm.dataset == nm].set_index(["model", "rep"])
    for i, (mk, _) in enumerate(MODELS):
        y = len(MODELS) - 1 - i  # MODELS[0] is the top row
        for j, (rk, _) in enumerate(REPS):
            v = float(d.loc[(mk, rk), "ece_ratio"])
            t = min(max((v - VMIN) / (VMAX - VMIN), 0.0), 1.0)
            axis.add_patch(
                K.Rectangle(
                    (j - 0.5, y - 0.5), 1, 1, fc=shade(col, t), ec="white", lw=LW_HAIR, zorder=2
                )
            )
            axis.text(
                j,
                y,
                f"{v:.2f}",
                fontsize=6.0,
                ha="center",
                va="center",
                zorder=4,
                color="white" if t > 0.55 else INK,
            )
    # the primary configuration is the top-left cell in both maps
    axis.add_patch(
        K.Rectangle((-0.5, len(MODELS) - 1 - 0.5), 1, 1, fc="none", ec=INK, lw=1.2, zorder=5)
    )
    axis.set_xticks(range(len(REPS)))
    axis.set_xticklabels([lab for _, lab in REPS], fontsize=6.0, linespacing=1.15)
    axis.set_yticks(range(len(MODELS)))
    axis.set_yticklabels([lab for _, lab in reversed(MODELS)], fontsize=6.0)
    axis.set_xlim(-0.5, len(REPS) - 0.5)
    axis.set_ylim(-0.5, len(MODELS) - 0.5)
    for sp in axis.spines.values():
        sp.set_visible(False)
    axis.tick_params(length=0, pad=2.0)


# ========================================== a b  every model x representation
def colour_bar(x0, y0, col, h=20.0, w=2.2, n=64):
    """A scale for the shading, drawn on the canvas beside its map."""
    for i in range(n):
        K.rect(
            ax, x0, y0 + h * i / n, w, h / n + 0.03, fc=shade(col, (i + 0.5) / n), ec="none", z=3
        )
    K.rect(ax, x0, y0, w, h, fc="none", ec=RULE, lw=LW_HAIR, z=4)
    for yy, v in ((y0, VMIN), (y0 + h, VMAX)):
        ax.text(
            x0 + w + 1.0,
            yy,
            f"{v:g}\u00d7",
            fontsize=6.0,
            color=DARK,
            ha="left",
            va="center",
            zorder=5,
        )


for (nm, col), (lx, tx, axx), letter in zip(DS, (LCOL, RCOL), "ab"):
    P(lx, TITY1, letter)
    K.TTD(ax, tx, TITY1, "ECE ratio", nm, col)
    h = mini(axx, AXY1, HMW, AXH)
    heatmap(h, nm, col)
    colour_bar(axx + HMW + 2.5, AXY1 + 7.0, col)
    h.set_xlabel("representation", fontsize=6.4, labelpad=2.5)
    h.set_ylabel("learner", fontsize=7.0, labelpad=2.5)
    if letter == "a":
        a1 = h
    else:
        b1 = h

# =============================================== c  the cut-off year, AUROC
lx, tx, axx = LCOL
P(lx, TITY2, "c")
TT(tx, TITY2, "Discrimination loss by cut-off")
c1 = mini(axx, AXY2, AXW, AXH)
for j, (nm, col) in enumerate(DS):
    d = rc[rc.dataset == nm].set_index("cutoff")
    xs = [i + (j - 0.5) * 2 * OFF for i in range(len(CUTS))]
    c1.plot(
        xs,
        [d.loc[c, "d_auroc"] for c in CUTS],
        MK[nm],
        ms=3.6,
        color=col,
        mec="white",
        mew=0.4,
        ls="none",
        zorder=3,
    )
c1.set_xticks(range(len(CUTS)))
c1.set_xticklabels([str(c) for c in CUTS], fontsize=6.5)
c1.set_xlim(-0.5, len(CUTS) - 0.5)
c1.set_ylim(0, 0.13)
c1.set_yticks([0, 0.05, 0.10])
c1.set_xlabel("cut-off year", fontsize=6.4, labelpad=1.5)
c1.set_ylabel("AUROC lost to the time split", fontsize=7.0, labelpad=1.5)
c1.text(-0.44, 0.120, "DILIrank", fontsize=6.8, color=DILI, ha="left", va="center")
c1.text(
    -0.44, 0.120 - LEG_MM * 0.13 / AXH, "DICTrank", fontsize=6.8, color=DICT, ha="left", va="center"
)

# ================================================= d  the cut-off year, ECE
lx, tx, axx = RCOL
P(lx, TITY2, "d")
TT(tx, TITY2, "Calibration loss by cut-off")
d1 = mini(axx, AXY2, AXW, AXH)
d1.axhspan(0.78, 1.0, color=BAND_C, lw=0, zorder=0)
d1.axhline(1.0, color=REF, lw=LW_HAIR, ls=(0, (2.5, 1.8)), zorder=1)
for j, (nm, col) in enumerate(DS):
    d = rc[rc.dataset == nm].set_index("cutoff")
    xs = [i + (j - 0.5) * 2 * OFF for i in range(len(CUTS))]
    d1.plot(
        xs,
        [d.loc[c, "ece_ratio"] for c in CUTS],
        MK[nm],
        ms=3.6,
        color=col,
        mec="white",
        mew=0.4,
        ls="none",
        zorder=3,
    )
d1.set_xticks(range(len(CUTS)))
d1.set_xticklabels([str(c) for c in CUTS], fontsize=6.5)
d1.set_xlim(-0.5, len(CUTS) - 0.5)
d1.set_ylim(0.78, 4.6)
d1.set_yscale("log")
d1.set_yticks([1, 2, 3, 4])
d1.set_yticks([], minor=True)
d1.set_yticklabels(["1×", "2×", "3×", "4×"], fontsize=6.2)
d1.set_xlabel("cut-off year", fontsize=6.4, labelpad=1.5)
d1.set_ylabel("ECE ratio to the matched control", fontsize=7.0, labelpad=1.5)
d1.text(-0.44, 0.883, "no loss", fontsize=6.0, color=DARK, ha="left", va="center")

K.save(fig, ax, "Fig6_robustness", W, H)
