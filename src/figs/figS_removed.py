"""Additional file figure - the compounds removed because they hold no carbon.

Drawn as vectors rather than rasterised: every one of these structures is
carbon-free, so every atom carries a symbol and a plain bond-and-label
drawing is enough. 170 mm wide.
"""

import re
import textwrap

import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import font_manager as _fm
from matplotlib import patheffects as pe
from rdkit import Chem
from rdkit.Chem import AllChem

import figkit as K
from figkit import DILI, DICT, INK, DARK, RULE, LW_HAIR, LW_STD, ROOT

PREFILTER = {
    "DILIrank": "dilirank2_with_year_prefilter.csv",
    "DICTrank": "dictrank_processed_prefilter.csv",
}
NCOL = 7
CELLW, NAMEH, HEADH = 24.0, 5.2, 6.0
X0 = 2.0
K_MM = 2.6  # mm per RDKit coordinate unit: one scale for every structure
FS = 6.5  # and therefore one symbol size
PADH = 5.0  # room above and below a structure inside its row


def tidy(name):
    """One spelling rule for every name.

    The two source files disagree: one is sentence case with lower-case
    isotope tags (rubidium chloride rb-82), the other title case with
    upper-case ones (SODIUM IODIDE I-131). Table S33 keeps them verbatim.
    """
    t = name.strip().lower()
    t = re.sub(
        r"\b([a-z]{1,2})-(\d+)([a-z]?)\b",
        lambda m: m.group(1).capitalize() + "-" + m.group(2) + m.group(3),
        t,
    )
    return t[:1].upper() + t[1:]


def rows():
    """Three groups: removed from one dataset only, or from both.

    Five compounds are on both lists. Drawing them twice spent five cells on
    repetition and hid the overlap; a group of their own shows it.
    """
    rm = pd.read_csv(f"{ROOT}/results/structure_filter_removed.csv")
    smiles, seen = {}, {}
    for ds, fn in PREFILTER.items():
        pre = pd.read_csv(f"{ROOT}/data/processed/{fn}")
        key = pre.set_index(pre["CompoundName"].astype(str).str.strip().str.lower())
        names = set()
        for name in rm[rm["dataset"] == ds]["compound"]:
            k = str(name).strip().lower()
            assert k in key.index, (ds, name)
            smi = key.loc[k, "smiles"]
            if not isinstance(smi, str):
                smi = list(smi)[0]
            nm = tidy(str(name))
            smiles.setdefault(nm, smi)
            names.add(nm)
        seen[ds] = names
    both = seen["DILIrank"] & seen["DICTrank"]
    out = [
        ("DILIrank only", seen["DILIrank"] - both),
        ("In both datasets", both),
        ("DICTrank only", seen["DICTrank"] - both),
    ]
    n = sum(len(v) for _, v in out)
    assert n == len(seen["DILIrank"] | seen["DICTrank"]), n
    return [(t, [(nm, smiles[nm]) for nm in sorted(v)]) for t, v in out]


def coords(smi):
    m = Chem.MolFromSmiles(smi)
    assert m is not None, smi
    AllChem.Compute2DCoords(m)
    c = m.GetConformer()
    p = np.array([[c.GetAtomPosition(i).x, c.GetAtomPosition(i).y] for i in range(m.GetNumAtoms())])
    return m, (p - p.mean(axis=0)) * K_MM


DATA = rows()


def plan(items):
    """Rows of NCOL, sorted small to large, each row as tall as it needs."""
    order = sorted(items, key=lambda it: Chem.MolFromSmiles(it[1]).GetNumAtoms())
    out = []
    for i in range(0, len(order), NCOL):
        chunk = order[i : i + NCOL]
        tall = 0.0
        for _, smi in chunk:
            _, p = coords(smi)
            tall = max(tall, 0.0 if len(p) < 2 else np.ptp(p[:, 1]))
        out.append((chunk, tall + PADH))
    return out


BAND_NCOL, BAND_CELLW = (4, 18.0), (5, 18.0)  # a and b, side by side
BAND_X = (2.0, 80.0)
DIV_X = 77.0


def tallest(items):
    t = 0.0
    for _, smi in items:
        _, q = coords(smi)
        t = max(t, 0.0 if len(q) < 2 else np.ptp(q[:, 1]))
    return t + PADH


AB = [(t, sorted(v, key=lambda it: Chem.MolFromSmiles(it[1]).GetNumAtoms())) for t, v in DATA[:2]]
C_TITLE, C_ITEMS = DATA[2]
BANDH = max(tallest(v) for _, v in AB)
CPLAN = plan(C_ITEMS)
W = 170.0
H = 4.0 + HEADH + BANDH + NAMEH + 2.0 + HEADH + sum(b + NAMEH + 2.0 for _, b in CPLAN)
fig, ax = K.canvas(W, H)

HALO = [pe.withStroke(linewidth=1.6, foreground="white")]
# the real advance, asked of the renderer: an estimate was 30% short and the
# charge sign then sat on the symbol, its white outline eating the letter
_REND = fig.canvas.get_renderer()
_PPM = K.ppm(fig, H)
_FP = _fm.FontProperties(family=mpl.rcParams["font.sans-serif"])


def adv(t, sz):
    fp = _FP.copy()
    fp.set_size(sz)
    return _REND.get_text_width_height_descent(t, fp, False)[0] / _PPM


def glyphs(at, fs):
    """The run of text for one atom: isotope, symbol, hydrogens, charge.

    Returned as (text, size, dy) parts laid out left to right. Mathtext would
    pull a second font family into the file, so the subscript and superscript
    are placed by hand.
    """
    sym, nh, q, iso = (at.GetSymbol(), at.GetTotalNumHs(), at.GetFormalCharge(), at.GetIsotope())
    run = []
    if iso:
        run.append((str(iso), fs - 1.6, 0.58))
    # an isolated oxygen or sulfur is written with its hydrogens in front,
    # which is how water reads; anywhere else they follow the symbol
    lead = nh and at.GetDegree() == 0 and sym in ("O", "S", "Se", "Te")
    if lead:
        run.append(("H", fs, 0.0))
        if nh > 1:
            run.append((str(nh), fs - 1.6, -0.52))
    run.append((sym, fs, 0.0))
    if nh and not lead:
        run.append(("H", fs, 0.0))
        if nh > 1:
            run.append((str(nh), fs - 1.6, -0.52))
    if q:
        run.append((("" if abs(q) == 1 else str(abs(q))) + ("+" if q > 0 else "−"), fs - 1.6, 0.58))
    return run


def run_width(run):
    return sum(adv(t, sz) for t, sz, _ in run)


def draw_run(cx, cy, run):
    x = cx - run_width(run) / 2.0
    for t, sz, dy in run:
        # the halo is there to keep a bond off the symbol; on a superscript
        # it reaches back into the letter and ate the right arc of an O,
        # which then read as a C
        ax.text(
            x,
            cy + dy,
            t,
            fontsize=sz,
            color=INK,
            va="center",
            ha="left",
            zorder=5,
            gid="mol",
            path_effects=HALO if dy == 0 else None,
        )
        x += adv(t, sz)


def draw_mol(smi, cx, cy):
    """One bond length for every structure in the figure.

    Fitting each molecule to its own cell made a bond in water 1.6 times a
    bond in talc, which is not how structures are drawn.
    """
    m, p = coords(smi)
    p = p + np.array([cx, cy])
    fs = FS
    runs = [glyphs(at, fs) for at in m.GetAtoms()]
    half = [run_width(r) / 2.0 + 0.28 for r in runs]
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        v = p[j] - p[i]
        L = np.hypot(*v) or 1.0
        u = v / L
        a_ = p[i] + u * min(half[i], L * 0.45)
        z_ = p[j] - u * min(half[j], L * 0.45)
        n = np.array([-u[1], u[0]]) * 0.30
        order = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}.get(
            b.GetBondType(), 1
        )
        offs = {1: [0.0], 2: [-0.5, 0.5], 3: [-1.0, 0.0, 1.0]}[order]
        for o in offs:
            ax.plot(
                [a_[0] + n[0] * o, z_[0] + n[0] * o],
                [a_[1] + n[1] * o, z_[1] + n[1] * o],
                color=INK,
                lw=LW_STD,
                solid_capstyle="round",
                zorder=4,
                gid="mol",
            )
    for i in range(len(runs)):
        draw_run(p[i][0], p[i][1], runs[i])


def cell(name, smi, cx, cy, boxh, wrap):
    draw_mol(smi, cx, cy - boxh / 2.0)
    ax.text(
        cx,
        cy - boxh - 1.2,
        "\n".join(textwrap.wrap(name, wrap)),
        fontsize=5.6,
        color=DARK,
        va="top",
        ha="center",
        linespacing=1.2,
    )


y = H - 2.0
# a and b share one band: on their own rows the right half of the figure
# was empty and the figure was a fifth taller for nothing
for (title, items), (ncol, cw), bx, letter, col in zip(
    AB, (BAND_NCOL, BAND_CELLW), BAND_X, "ab", (DILI, INK)
):
    K.P(ax, bx - 1.0, y - 3.2, letter)
    head = [(title.split(" only")[0], col), (" only", INK)] if " only" in title else [(title, INK)]
    K.runline(ax, bx + 4.0, y - 3.2, head + [(" \u2014 %d compounds" % len(items), INK)])
    for i, (name, smi) in enumerate(items):
        cell(name, smi, bx + cw * i + cw / 2.0, y - HEADH, BANDH, 16)
ax.plot([DIV_X] * 2, [y - HEADH - BANDH - NAMEH, y - 1.0], color=RULE, lw=LW_HAIR, zorder=1)
y -= HEADH + BANDH + NAMEH + 2.0

K.P(ax, X0 - 1.0, y - 3.2, "c")
K.runline(
    ax,
    X0 + 4.0,
    y - 3.2,
    [("DICTrank", DICT), (" only", INK), (" \u2014 %d compounds" % len(C_ITEMS), INK)],
)
y -= HEADH
for chunk, boxh in CPLAN:
    for i, (name, smi) in enumerate(chunk):
        cell(name, smi, X0 + CELLW * i + CELLW / 2.0, y, boxh, 22)
    y -= boxh + NAMEH + 2.0

K.save(fig, ax, "FigS6_removed_structures", W, H)
