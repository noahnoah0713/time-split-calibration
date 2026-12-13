"""Additional file figure - calibration loss is not predicted by AUROC loss.

All 32 combinations of four learners and four representations. 85 mm wide,
the journal's single-column width.
"""

import pandas as pd

import figkit as K
from figkit import DILI, DICT, MK, INK, DARK, REF, LW_HAIR, ROOT

W, H = 85.0, 62.0
fig, ax = K.canvas(W, H)
BAND_C = "#EDEFF2"
AXY, AXH, AXW = 11.5, 46.0, 75.8
AXX = 8.0

rm = pd.read_csv(f"{ROOT}/results/robustness_models.csv")
a = K.mini(ax, AXX, AXY, AXW, AXH)
a.axhspan(0.80, 1.0, color=BAND_C, lw=0, zorder=0)
a.axhline(1.0, color=REF, lw=LW_HAIR, ls=(0, (2.5, 1.8)), zorder=1)
a.axvline(0.0, color=REF, lw=LW_HAIR, ls=(0, (2.5, 1.8)), zorder=1)
for nm, col in (("DILIrank", DILI), ("DICTrank", DICT)):
    d = rm[rm.dataset == nm]
    a.plot(
        d.d_auroc, d.ece_ratio, MK[nm], ms=3.2, color=col, mec="white", mew=0.5, ls="none", zorder=3
    )
    p = d[(d.rep == "ECFP4+desc") & (d.model == "XGBoost")]
    a.plot(p.d_auroc, p.ece_ratio, MK[nm], ms=5.4, mfc=col, mec=INK, mew=0.9, ls="none", zorder=4)
a.set_yscale("log")
a.set_xlim(-0.025, 0.185)
a.set_ylim(0.80, 6.6)
a.set_xticks([0, 0.05, 0.10, 0.15])
a.set_yticks([1, 2, 3, 4, 5])
a.set_yticks([], minor=True)
a.set_yticklabels([f"{t:g}×" for t in (1, 2, 3, 4, 5)], fontsize=6.2)
a.set_xlabel("AUROC lost to the time split", fontsize=6.4, labelpad=1.5)
a.set_ylabel("ECE ratio to the matched control", fontsize=7.0, labelpad=1.5)
# shape carries the dataset here, so the key has to show the shape
for yy, nm, cc in ((5.60, "DILIrank", DILI), (4.64, "DICTrank", DICT)):
    a.plot([0.126], [yy], MK[nm], ms=3.2, color=cc, mec="white", mew=0.5, ls="none")
    a.text(0.178, yy, nm, fontsize=6.8, color=cc, ha="right", va="center")
# at the right end: on the left it sat on the zero rule and on the spine
a.text(0.178, 0.894, "no calibration loss", fontsize=6.0, color=DARK, ha="right", va="center")
# the outlined marks carry the claim, so the key has to name them
for xx, mk, cc in ((0.014, MK["DILIrank"], DILI), (0.027, MK["DICTrank"], DICT)):
    a.plot([xx], [1.15], mk, ms=5.4, mfc=cc, mec=INK, mew=0.9, ls="none")
a.text(0.040, 1.15, "XGBoost, ECFP4 + 6 descriptors", fontsize=6.0, color=DARK, va="center")

K.save(fig, ax, "FigS2_loss_scatter", W, H)
