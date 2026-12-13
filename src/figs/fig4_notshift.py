"""Fig 4 - the chemical space moves, but that is not where the loss comes from.

Four steps: the space moves (a), the move is detectable (b), the loss is not
confined to unfamiliar compounds (c), and splits built to carry far more
covariate shift lose less calibration than the time split does (d).
170 mm wide. Everything shared lives in figkit.
"""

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


BAND_C = "#EDEFF2"  # the region that would mean "no loss"
NULL_C = "#D5D9DE"  # the permutation null
AXH, AXW = 34.0, 52.6
TITY1, AXY1 = 103.65, 63.85
TITY2, AXY2 = 49.60, 9.80
LCOL = (1.0, 6.0, 27.0)  # letter, title, axis x
RCOL = (89.0, 94.0, 115.0)
OFF = 0.19
DS = (("DILIrank", DILI), ("DICTrank", DICT))

desc = pd.read_csv(f"{ROOT}/results/shift_quantification_descriptors.csv")
era = pd.read_csv(f"{ROOT}/results/era_permutation.csv")
ad = pd.read_csv(f"{ROOT}/results/applicability_domain.csv")
sm = pd.read_csv(f"{ROOT}/results/shift_matched_split.csv")

DESC_LAB = {
    "MolWt": "molecular weight",
    "MolLogP": "logP",
    "TPSA": "TPSA",
    "NumHDonors": "H-bond donors",
    "NumHAcceptors": "H-bond acceptors",
    "NumRotatableBonds": "rotatable bonds",
}
# The Korean strings are values stored in results/*.csv, so they are
# lookup keys, not display text; the drawn label is the English one.
TERT = {
    "Tanimoto low third": "low third",
    "Tanimoto middle third": "middle third",
    "Tanimoto high third": "high third",
}
# The Korean strings are values stored in results/*.csv, so they are
# lookup keys, not display text; the drawn label is the English one.
SPLIT = {
    "T. time split (reference)": "T",
    "X1. high molecular weight": "X1",
    "X2. high logP": "X2",
    "X3. fingerprint cluster hold-out": "X3",
    "R. random (reference)": "R",
}


def times(axis, ticks):
    axis.set_yscale("log") if False else None
    axis.set_xscale("log")
    axis.set_xticks(ticks)
    axis.set_xticks([], minor=True)
    axis.set_xticklabels([f"{t:g}×" for t in ticks], fontsize=6.2)


# ========================================================= a  the space moves
lx, tx, axx = LCOL
P(lx, TITY1, "a")
TT(tx, TITY1, "Descriptor shift")
a1 = mini(axx, AXY1, AXW, AXH)
order = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors", "NumRotatableBonds"]
a1.axvline(0.0, color=REF, lw=LW_HAIR, ls=(0, (2.5, 1.8)), zorder=1)
for j, (nm, col) in enumerate(DS):
    d = desc[desc.dataset == nm].set_index("descriptor")
    ys = [len(order) - 1 - i - (j - 0.5) * OFF * 2 for i in range(len(order))]
    xs = [100.0 * d.loc[k, "diff"] / d.loc[k, "median_train"] for k in order]
    # three markers land on +50 %, so each one is tied to its row by a rule
    for xx, yy in zip(xs, ys):
        a1.plot([0, xx], [yy, yy], "-", color=REF, lw=LW_HAIR, zorder=2)
    a1.plot(xs, ys, MK[nm], ms=3.6, color=col, mec="white", mew=0.4, ls="none", zorder=3)
a1.set_yticks(range(len(order)))
a1.set_yticklabels([DESC_LAB[k] for k in reversed(order)], fontsize=6.2)
a1.set_ylim(-0.6, len(order) - 0.4)
a1.set_xlim(-4, 64)
a1.set_xticks([0, 20, 40, 60])
a1.set_xlabel("change in the median, training to held-out (%)", fontsize=6.4, labelpad=1.5)
STEP_A = LEG_MM / (AXH / 6.0)  # 3.7 mm in row units
# the stems sit at +-0.19 around each row, so 2.55 is a lane with none
a1.text(62.0, 2.55, "DILIrank", fontsize=6.8, color=DILI, ha="right", va="center")
a1.text(62.0, 2.55 - STEP_A, "DICTrank", fontsize=6.8, color=DICT, ha="right", va="center")

# ====================================================== b  and it is detectable
lx, tx, axx = RCOL
P(lx, TITY1, "b")
TT(tx, TITY1, "Era classification (AUC)")
b1 = mini(axx, AXY1, AXW, AXH)
b1.axvline(0.5, color=REF, lw=LW_HAIR, ls=(0, (2.5, 1.8)), zorder=1)
for j, (nm, col) in enumerate(DS):
    r = era[era.dataset == nm].iloc[0]
    y = 1 - j
    b1.barh(y, r.null_p975 - r.null_p025, 0.55, left=r.null_p025, color=NULL_C, zorder=2)
    b1.plot([r.era_auc], [y], MK[nm], ms=5.0, color=col, mec="white", mew=0.5, ls="none", zorder=4)
b1.set_yticks([1, 0])
b1.set_yticklabels(["DILIrank", "DICTrank"], fontsize=6.2)
b1.set_ylim(-0.75, 1.75)
b1.set_xlim(0.40, 1.0)
b1.set_xticks([0.4, 0.6, 0.8, 1.0])
b1.set_xlabel("era-classification AUC", fontsize=6.4, labelpad=1.5)
# right of the chance rule at 0.5, which used to run through the label
b1.add_patch(K.Rectangle((0.52, 1.52), 0.045, 0.14, fc=NULL_C, ec="none"))
b1.text(0.575, 1.59, "permutation null, 2.5–97.5%", fontsize=6.0, color=DARK, va="center")

# ============================== c  the loss is not where the strangers are
lx, tx, axx = LCOL
P(lx, TITY2, "c")
TT(tx, TITY2, "Similarity to the training set")
c1 = mini(axx, AXY2, AXW, AXH)
c1.axvspan(0.80, 1.0, color=BAND_C, lw=0, zorder=0)
c1.axvline(1.0, color=REF, lw=LW_HAIR, ls=(0, (2.5, 1.8)), zorder=1)
keys = list(TERT)
for j, (nm, col) in enumerate(DS):
    d = ad[ad.dataset == nm].set_index("stratum")
    for i, k in enumerate(keys):
        y = len(keys) - 1 - i - (j - 0.5) * OFF * 2
        r = d.loc[k]
        c1.plot([r.ratio_lo, r.ratio_hi], [y, y], "-", color=col, lw=LW_STD, zorder=3)
        c1.plot(
            [r.ece_ratio], [y], MK[nm], ms=3.6, color=col, mec="white", mew=0.4, ls="none", zorder=4
        )
c1.set_yticks(range(len(keys)))
c1.set_yticklabels([TERT[k] for k in reversed(keys)], fontsize=6.2)
c1.set_ylim(-0.6, len(keys) - 0.4)
c1.set_xlim(0.80, 2.6)
times(c1, [1, 1.5, 2, 2.5])
c1.set_xlabel("ECE ratio to the matched control", fontsize=6.4, labelpad=1.5)
c1.text(0.894, 2.42, "no loss", fontsize=6.0, color=DARK, ha="center", va="center")

# ================= d  more covariate shift, less calibration loss
lx, tx, axx = RCOL
P(lx, TITY2, "d")
TT(tx, TITY2, "Shift against calibration loss")
d1 = mini(axx, AXY2, AXW, AXH)
d1.axhspan(0.85, 1.0, color=BAND_C, lw=0, zorder=0)
d1.axhline(1.0, color=REF, lw=LW_HAIR, ls=(0, (2.5, 1.8)), zorder=1)
for nm, col in DS:
    d = sm[sm.dataset == nm]
    for _, r in d.iterrows():
        tag = SPLIT[r.split]
        big = tag == "T"
        d1.plot(
            [r.shift_auc],
            [r.ece_ratio],
            MK[nm],
            ms=4.2,
            color=col,
            mec="white",
            mew=0.5,
            ls="none",
            zorder=4,
        )
        if tag in ("T", "R"):
            dy = 4.4 if r.ece_ratio >= 1.0 else -7.6
            d1.annotate(
                tag,
                (r.shift_auc, r.ece_ratio),
                textcoords="offset points",
                xytext=(0, dy),
                fontsize=6.4,
                color=col if big else DARK,
                ha="center",
            )
# X1, X2 and X3 all land at a shift AUC of about 0.99. The label sits above
# that column and names every point in it, including the one below 1x.
d1.text(0.992, 1.52, "X1, X2, X3", fontsize=6.4, color=DARK, ha="center", va="center")
# the DICTrank X3 falls away from that column, so it is named on the spot
_x3 = sm[(sm.dataset == "DICTrank") & (sm.split.str.startswith("X3"))].iloc[0]
# it sits at 0.994, so the label drops clear of the 1x rule
d1.annotate(
    "X3",
    (_x3.shift_auc, _x3.ece_ratio),
    textcoords="offset points",
    xytext=(-5.5, -6.0),
    fontsize=6.4,
    color=DICT,
    ha="right",
    va="center",
)
d1.set_yscale("log")
d1.set_xlim(0.40, 1.08)
d1.set_ylim(0.85, 2.2)
d1.set_xticks([0.4, 0.6, 0.8, 1.0])
d1.set_yticks([1, 1.5, 2])
d1.set_yticks([], minor=True)
d1.set_yticklabels(["1×", "1.5×", "2×"], fontsize=6.2)
d1.set_xlabel("era-classification AUC", fontsize=6.4, labelpad=1.5)
d1.set_ylabel("ECE ratio to the matched control", fontsize=7.0, labelpad=1.5)
d1.text(0.72, 0.905, "no loss", fontsize=6.0, color=DARK, ha="center", va="center")

K.save(fig, ax, "Fig4_not_covariate_shift", W, H)
