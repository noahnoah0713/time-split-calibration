r"""Extra figures for talks - same house style as src/make_figures.py.

Follows the drawing rules of the paper's figures: points, error bars and
reference lines rather than bars with value labels. Dataset names are written
above the panel in their colour.

Run:     conda run -n pharmml --no-capture-output python src/make_deck_figures.py
Output:  figures/deck/*.png (600 dpi), *.pdf
"""

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "deck"
OUT.mkdir(parents=True, exist_ok=True)
COL = 5.146

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.5,
        "axes.edgecolor": "#000000",
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    }
)
C = {"dili": "#0072B2", "dict": "#D55E00", "ref": "#666666"}


def bare(ax):
    ax.tick_params(axis="y", pad=1.5)
    ax.tick_params(axis="x", pad=2.5)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"  saved figures/deck/{name}.png, .pdf")


def fig_prevalence():
    """The tighter the control, the lower the ECE ratio - but it stays above 1."""
    fig, ax = plt.subplots(figsize=(COL, 2.20))
    x = np.arange(3)
    d = 0.085
    ax.axhline(1, ls=":", lw=0.7, color=C["ref"], zorder=1)
    ax.errorbar(
        x - d,
        [3.35, 1.76, 1.37],
        yerr=[[0.47, 0.25, 0.20], [0.66, 0.34, 0.26]],
        fmt="o",
        ms=3.8,
        lw=0.8,
        capsize=1.8,
        color=C["dili"],
        zorder=3,
    )
    ax.errorbar(
        x + d,
        [2.08, 1.45, 1.21],
        yerr=[[0.33, 0.23, 0.19], [0.51, 0.36, 0.31]],
        fmt="s",
        ms=3.4,
        lw=0.8,
        capsize=1.8,
        color=C["dict"],
        zorder=3,
    )
    h = [
        Line2D([], [], marker="o", ms=3.8, lw=0.8, color=C["dili"]),
        Line2D([], [], marker="s", ms=3.4, lw=0.8, color=C["dict"]),
    ]
    ax.legend(
        h,
        ["DILIrank", "DICTrank"],
        frameon=False,
        loc="upper right",
        handlelength=1.4,
        borderpad=0.1,
        labelspacing=0.3,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        ["R1\nheld-out size", "R2\n+ test positive rate", "R3\n+ train positive rate"]
    )
    ax.set_xlim(-0.45, 2.45)
    ax.set_ylim(0.8, 4.2)
    ax.set_yticks([1, 2, 3, 4])
    ax.set_ylabel("ECE ratio, time split / control")
    ax.text(2.43, 1.09, "ratio 1", fontsize=6, color=C["ref"], ha="right")
    bare(ax)
    save(fig, "deck_prevalence")


def fig_brier():
    """Under the time split the model scores below a constant predictor."""
    fig, ax = plt.subplots(figsize=(COL, 2.05))
    ax.axhline(0, lw=0.6, color="#000000", zorder=2)
    groups = [
        ("DILIrank", C["dili"], "o", -0.2809, 0.0868),
        ("DICTrank", C["dict"], "s", -0.1676, 0.0272),
    ]
    for i, (nm, col, mk, t, r) in enumerate(groups):
        xt, xr = i - 0.12, i + 0.12
        ax.plot([xt], [t], marker=mk, ms=4.2, lw=0, color=col, zorder=4)
        ax.plot([xr], [r], marker=mk, ms=4.2, lw=0, color=col, mfc="white", mew=0.9, zorder=4)
        ax.annotate(
            f"{t:+.4f}",
            (xt, t),
            textcoords="offset points",
            xytext=(0, -9),
            fontsize=6,
            ha="center",
            color=col,
        )
        ax.annotate(
            f"{r:+.4f}",
            (xr, r),
            textcoords="offset points",
            xytext=(0, 5),
            fontsize=6,
            ha="center",
            color=col,
        )
        ax.text(i, 0.145, nm, color=col, fontsize=7, ha="center")
    ax.set_xticks([-0.12, 0.12, 0.88, 1.12])
    ax.set_xticklabels(["time", "random", "time", "random"])
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(-0.34, 0.16)
    ax.set_yticks([-0.3, -0.2, -0.1, 0, 0.1])
    ax.set_ylabel("Brier skill score")
    ax.text(
        1.43,
        -0.012,
        "below the constant predictor",
        fontsize=6,
        color=C["ref"],
        ha="right",
        va="top",
    )
    bare(ax)
    save(fig, "deck_brier_skill")


if __name__ == "__main__":
    import matplotlib.font_manager as fm

    print(
        "Arial",
        (
            "in use"
            if "Arial" in {f.name for f in fm.fontManager.ttflist}
            else "missing - substituted by Liberation Sans"
        ),
    )
    fig_prevalence()
    fig_brier()
    print("done")
