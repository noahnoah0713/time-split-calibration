"""Additional file figure - from the source files to the analysis sets.

Every count is read from results/curation_chain.csv, which src/make_curation_chain.py
collects from the stored stage snapshots and the label audit. Both pipelines are
drawn on one scale, so the two can be compared directly. 170 mm wide.
"""

import textwrap

import pandas as pd

import figkit as K
from figkit import DILI, DICT, INK, DARK, MUTE, REF, RULE, LW_HAIR, ROOT

W, H0 = 170.0, 94.5
TINT = {"DILIrank": "#CCE4F2", "DICTrank": "#F7DCCC"}
LOST = "#DFE2E6"  # what left at that step
X0, WBAR = 46.0, 74.0  # the bar lane, shared by both pipelines
XNAME, XWHY = 44.0, 124.0
PITCH, BARH = 5.6, 3.2
NAME_W, WHY_W = 34, 46  # the widths the two label columns wrap at
LETTER = {"DILIrank": "a", "DICTrank": "b"}
DSETS = ("DILIrank", "DICTrank")

ch = pd.read_csv(f"{ROOT}/results/curation_chain.csv")
SCALE = 1500.0  # one scale for both, ending on a tick


def why_text(r):
    """The reason, with the note three merged stages need."""
    why = str(r.reason)
    # three of DICTrank's stages in one: no snapshot was kept between
    if why.count(",") >= 2:
        why += " (three stages, no intermediate snapshot)"
    return why


def rows(nm):
    return ch[ch.dataset == nm].sort_values("order").reset_index(drop=True)


def wrapped_lines(nm):
    """How many lines each row's tallest label takes."""
    out = []
    for i, r in rows(nm).iterrows():
        n = len(textwrap.wrap(str(r.step), NAME_W))
        if i > 0:
            n = max(n, len(textwrap.wrap(why_text(r), WHY_W)))
        out.append(max(1, n))
    return out


# PITCH was set for one line of type, so a label that wraps is taller than its
# row and reaches into the rows above and below. How much taller is decided by
# the typeface's line metrics, which differ between matplotlib and FreeType
# versions, so the line advance is measured here rather than assumed - the same
# layout then holds on any machine. Only the rows that wrap get the extra room;
# every single-line row keeps the original pitch.
_probe, _pax = K.canvas(W, 20.0)
_probe.canvas.draw()
_rend = _probe.canvas.get_renderer()
_ppm = _probe.dpi / K.MM
_hs = []
for _n in (1, 2):
    _t = _pax.text(1.0, 10.0, "\n".join(["Ag"] * _n), fontsize=6.0, linespacing=1.25)
    _probe.canvas.draw()
    _hs.append(_t.get_window_extent(renderer=_rend).height / _ppm)
    _t.remove()
LINE_MM = _hs[1] - _hs[0]
K.plt.close(_probe)

EXTRA = {nm: [(n - 1) * LINE_MM for n in wrapped_lines(nm)] for nm in DSETS}


def row_ys(nm, top):
    """Row baselines, each gap widened by what the two labels it separates need."""
    e, ys, y = EXTRA[nm], [], top
    for i in range(len(e)):
        if i:
            y -= PITCH + (e[i - 1] + e[i]) / 2.0
        ys.append(y)
    return ys


# the extra room the wrapped rows add, so the two pipelines and the scale below
# them keep the spacing they were laid out with
GROW = {
    nm: (row_ys(nm, 0.0)[0] - row_ys(nm, 0.0)[-1]) - (len(EXTRA[nm]) - 1) * PITCH for nm in DSETS
}
H = H0 + GROW["DILIrank"] + GROW["DICTrank"]
TOP = {
    "DILIrank": 86.5 + GROW["DILIrank"] + GROW["DICTrank"],
    "DICTrank": 37.5 + GROW["DICTrank"],
}
TITLE = {
    "DILIrank": 91.5 + GROW["DILIrank"] + GROW["DICTrank"],
    "DICTrank": 42.5 + GROW["DICTrank"],
}

fig, ax = K.canvas(W, H)
YS = {nm: row_ys(nm, TOP[nm]) for nm in DSETS}


def xpos(n):
    return X0 + WBAR * n / SCALE


for nm, col in (("DILIrank", DILI), ("DICTrank", DICT)):
    d = rows(nm)
    K.P(ax, 1.0, TITLE[nm], LETTER[nm])
    K.TTD(ax, 6.0, TITLE[nm], "Curation", nm, col)
    prev = None
    for i, r in d.iterrows():
        y = YS[nm][i]
        last = i == len(d) - 1
        # what left at this step, drawn where it left from
        if prev is not None and r.removed > 0:
            K.rect(
                ax, xpos(r.n), y - BARH / 2, xpos(prev) - xpos(r.n), BARH, fc=LOST, ec="none", z=2
            )
            # the staircase, drawn: where the previous row ended, this row's
            # loss begins
            ax.plot(
                [xpos(prev)] * 2,
                [y + BARH / 2, y + PITCH - BARH / 2],
                color=RULE,
                lw=LW_HAIR,
                zorder=1,
            )
        K.rect(
            ax,
            X0,
            y - BARH / 2,
            xpos(r.n) - X0,
            BARH,
            fc=col if last else TINT[nm],
            ec="none" if last else col,
            lw=LW_HAIR,
            z=3,
        )
        # the surviving share belongs with the final count, not in the list
        # of what was removed
        keep = (" (%.1f%%)" % (100.0 * r.n / float(d.n.iloc[0]))) if last else ""
        ax.text(
            xpos(r.n) - 1.2,
            y,
            f"{int(r.n):,}{keep}",
            fontsize=6.2,
            color="white" if last else DARK,
            va="center",
            ha="right",
            zorder=4,
        )
        ax.text(
            XNAME,
            y,
            "\n".join(textwrap.wrap(r.step, NAME_W)),
            fontsize=6.0,
            color=INK if last else DARK,
            va="center",
            ha="right",
            linespacing=1.25,
        )
        if prev is not None:
            num = f"−{int(r.removed):,}"
            ax.text(XWHY, y, num, fontsize=6.0, color=INK, va="center", ha="left", gid="why%d" % i)
            ax.text(
                XWHY + 7.0,
                y,
                "\n".join(textwrap.wrap(why_text(r), WHY_W)),
                fontsize=6.0,
                color=MUTE,
                va="center",
                ha="left",
                linespacing=1.25,
                gid="why%d" % i,
            )
        prev = r.n
    # the scale, drawn once per pipeline so neither has to be read across the gap
    yr = YS[nm][-1] - BARH / 2 - 2.4
    ax.plot([X0, xpos(SCALE)], [yr] * 2, color=REF, lw=LW_HAIR, zorder=1)
    for t in (0, 500, 1000, 1500):
        ax.plot([xpos(t)] * 2, [yr, yr - 0.7], color=REF, lw=LW_HAIR, zorder=1)
        ax.text(xpos(t), yr - 3.0, f"{t:,}", fontsize=6.0, color=MUTE, va="baseline", ha="center")
    ax.text(
        xpos(SCALE) + 4.5, yr - 3.0, "compounds", fontsize=6.0, color=MUTE, va="baseline", ha="left"
    )

# the pale block is the only mark whose meaning cannot be read off the row
K.rect(ax, 46.0, 1.2, 4.2, 2.1, fc=LOST, ec="none")
ax.text(51.8, 1.55, "removed at that step", fontsize=6.0, color=DARK, va="baseline", ha="left")

K.save(fig, ax, "FigS5_curation_chain", W, H)
