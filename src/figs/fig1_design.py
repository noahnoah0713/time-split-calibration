"""Fig 1 - study design and the headline result. 170 mm. v6: blue / orange / neutral only."""

import os
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figkit as K
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FONT = "Helvetica Neue"  # change here only; the checker verifies it was really applied
MM = 25.4
W, H = 170.0, 121.55

from matplotlib import font_manager as _fm
from matplotlib.ft2font import FT2Font
import matplotlib.text as _mtext

# macOS keeps Helvetica in a .ttc collection that matplotlib cannot register
# face by face, which is how a run silently falls back to DejaVu Sans and
# still looks finished. Find the real faces, split the collection once into
# _figdraft/fonts/, and register those.
FONT_DIR = os.path.join(HERE, "fonts")
SEARCH = [
    FONT_DIR,  # faces already split out of a collection,
    # so any machine reproduces this layout
    "/System/Library/Fonts",
    "/System/Library/Fonts/Supplemental",
    "/Library/Fonts",
    os.path.expanduser("~/Library/Fonts"),
    "/usr/share/fonts/truetype/msttcorefonts",
]
# exact style names only, best first - a collection also holds Thin, Light,
# Medium, Condensed and the italics, and any of those would pass a loose test
WANT = {"normal": ["regular", "roman", "book"], "bold": ["bold"]}


def _name(tt, pref, fb):
    """Read a name-table entry in English.

    Apple's collections carry the same entry in many languages; picking the
    first record gives whatever locale happens to come first in the file.
    """
    recs = tt["name"].names
    for nid in (pref, fb):
        same = [r for r in recs if r.nameID == nid]
        order = [(3, 0x409), (1, 0), (3, None), (1, None), (None, None)]
        for pid, lid in order:
            for r in same:
                if pid is not None and r.platformID != pid:
                    continue
                if lid is not None and r.langID != lid:
                    continue
                try:
                    v = str(r.toUnicode()).strip()
                except Exception:
                    continue
                if v and v.isascii():
                    return v
    return ""


def _faces(path):
    """(index, family, style) for every face in a .ttf/.otf/.ttc.

    matplotlib's FT2Font cannot open one face of a collection, so the name
    table is read with fontTools instead.
    """
    from fontTools.ttLib import TTFont as _TT, TTCollection as _TC

    out = []
    if path.lower().endswith(".ttc"):
        coll = _TC(path, lazy=True)
        fonts = coll.fonts
    else:
        fonts = [_TT(path, lazy=True)]
    for i, tt in enumerate(fonts):
        try:
            out.append((i, _name(tt, 16, 1), _name(tt, 17, 2)))
        except Exception:
            pass
    return out


def prepare_font():
    """Make real FONT regular+bold available to matplotlib, or stop the run."""
    import importlib.util

    if importlib.util.find_spec("fontTools.ttLib") is None:
        print("[font] FAIL - fontTools is needed to read macOS font collections.")
        print("[font] run:  conda run -n pharmml pip install fonttools")
        raise SystemExit(1)
    os.makedirs(FONT_DIR, exist_ok=True)
    found, cands = {}, []
    stem = FONT.replace(" ", "").lower()
    for d in SEARCH:
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith((".ttf", ".otf", ".ttc")):
                continue
            if stem not in fn.lower().replace(" ", "").replace("_", ""):
                continue
            full = os.path.join(d, fn)
            cands.append(full)
            for idx, fam, sty in _faces(full):
                if fam != FONT:
                    continue
                st = sty.strip().lower()
                for w, order in WANT.items():
                    if st not in order:
                        continue
                    rank = order.index(st)
                    if w not in found or rank < found[w][3]:
                        found[w] = (full, idx, sty, rank)
    missing = [w for w in WANT if w not in found]
    if missing:
        print(f"[font] FAIL - real {FONT} {', '.join(missing)} not found. Nothing was written.")
        print("[font] candidate files and the faces inside them:")
        if not cands:
            print("         (no candidate file found)")
        for c in cands:
            print(f"         {c}")
            try:
                faces = _faces(c)
            except Exception as exc:
                print(f"            unreadable: {exc}")
                continue
            for idx, fam, sty in faces:
                print(f"            [{idx}] {fam!r} / {sty!r}")
        raise SystemExit(1)
    from fontTools.ttLib import TTFont as _TTF

    mine = {}
    for w, (full, idx, sty, _r) in sorted(found.items()):
        src = full
        if full.lower().endswith(".ttc"):
            dst = os.path.join(FONT_DIR, f"{FONT.replace(' ', '')}-{w}.ttf")
            if not os.path.exists(dst):
                t = _TTF(full, fontNumber=idx)
                t.save(dst)
                t.close()
            src = dst
        _fm.fontManager.addfont(src)
        mine[os.path.realpath(src)] = w
        f = FT2Font(src)
        print(f"[font] OK  {w:6s} <- {f.family_name} / {f.style_name}  ({os.path.basename(src)})")

    # Drop every other file registered under this family - above all the
    # collection itself, which matplotlib reads as its first face (Regular)
    # whatever weight is asked for - and stamp the two faces we extracted.
    kept = []
    for e in _fm.fontManager.ttflist:
        w = mine.get(os.path.realpath(e.fname))
        if w is not None:
            import dataclasses as _dc

            try:  # FontEntry is a frozen dataclass
                e = _dc.replace(
                    e, weight=700 if w == "bold" else 400, style="normal", stretch="normal"
                )
            except Exception:
                pass
            kept.append(e)
        elif e.name != FONT:
            kept.append(e)
    _fm.fontManager.ttflist = kept
    for obj in (
        getattr(_fm.fontManager, "_findfont_cached", None),
        getattr(_fm, "_get_font", None),
        getattr(_fm, "findfont", None),
    ):
        if obj is not None and hasattr(obj, "cache_clear"):
            obj.cache_clear()


def require_font():
    """Abort before writing anything if FONT is not what will actually be drawn."""
    bad = []
    for weight in ("normal", "bold"):
        pth = _fm.findfont(_fm.FontProperties(family=[FONT], weight=weight))
        f = FT2Font(pth)
        fam, sty = f.family_name, f.style_name
        want_bold = weight == "bold"
        okw = fam == FONT and (("bold" in sty.lower()) == want_bold)
        print(
            f"[font] {'OK ' if okw else 'BAD'} {weight:6s} -> {fam} / {sty}  ({os.path.basename(pth)})"
        )
        if not okw:
            bad.append(weight)
    if bad:
        print(f"[font] FAIL - resolved font is not real {FONT}. Nothing was written.")
        raise SystemExit(1)
    print(f"[font] OK  real {FONT} in use, no fallback possible")


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [FONT],
        "font.size": 7.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
        "figure.dpi": 150,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

prepare_font()
require_font()


def audit_fonts(fig, pdf_path):
    """Every drawn character must exist in the real Arial. No silent fallback."""
    paths, ok = {}, True
    for weight in ("normal", "bold"):
        fp = _fm.FontProperties(family=mpl.rcParams["font.sans-serif"], weight=weight)
        paths[weight] = _fm.findfont(fp)
    for weight, pth in paths.items():
        nm = FT2Font(pth).family_name
        mark = "OK " if nm == FONT else "BAD"
        print(f"[font] {mark} {weight:6s} resolves to {nm}  ({os.path.basename(pth)})")
        if nm != FONT:
            ok = False

    BOLD = {"bold", "heavy", "black", "semibold", 600, 700, 800, 900}
    used = {"normal": set(), "bold": set()}
    for t in fig.findobj(_mtext.Text):
        txt = t.get_text()
        if not txt:
            continue
        key = "bold" if t.get_fontweight() in BOLD else "normal"
        used[key].update(txt)
    missing = []
    for key, chars in used.items():
        face = FT2Font(paths[key])
        for ch in sorted(chars):
            if ch in "\n\r\t":
                continue
            if face.get_char_index(ord(ch)) == 0:
                missing.append((key, ch, "U+%04X" % ord(ch)))
    total = sum(len(c) for c in used.values())
    nonascii = sorted({c for cs in used.values() for c in cs if ord(c) > 127})
    math = sorted({t.get_text() for t in fig.findobj(_mtext.Text) if t.get_text().count("$") >= 2})
    if math:
        ok = False
        print(
            "[font] BAD mathtext pulls in matplotlib's own font, which is "
            "not the submission typeface:"
        )
        for m_ in math[:6]:
            print(f"         {m_!r}")
    print(
        "[font] non-ASCII characters actually drawn: "
        + (", ".join("U+%04X %s" % (ord(c), c) for c in nonascii) if nonascii else "none")
    )
    if missing:
        ok = False
        print(f"[font] BAD {len(missing)} glyph(s) not in the font:")
        for key, ch, cp in missing:
            print(f"         {key:6s} {cp}  {ch!r}")
    else:
        print(f"[font] OK  all {total} distinct characters exist in the resolved fonts")

    import re as _re

    data = open(pdf_path, "rb").read()
    fonts = sorted(
        {b.decode().split("+")[-1] for b in _re.findall(rb"/BaseFont\s*/([A-Za-z0-9+\-]+)", data)}
    )
    stem = FONT.split()[0]
    bad = [f for f in fonts if not f.startswith(stem)]
    n_emb = len(_re.findall(rb"/FontFile2", data))
    print(f"[font] {'OK ' if n_emb else 'BAD'} {n_emb} font program(s) embedded in the PDF")
    ok &= n_emb > 0
    print(f"[font] {'BAD' if bad else 'OK '} fonts embedded in the PDF: {fonts}")
    if bad:
        ok = False
    m = _re.findall(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", data)[0]
    w, h = [float(v) / 72 * 25.4 for v in m[2:4]]
    size_ok = abs(w - W) < 0.5 and abs(h - H) < 0.5
    print(
        f"[font] {'OK ' if size_ok else 'BAD'} page is {w:.1f} x {h:.1f} mm "
        f"(declared {W:.1f} x {H:.1f})"
    )
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    # inset axes hang off their parent, not off the figure
    all_ax, stack = [], [ax] + list(fig.get_axes())
    while stack:
        a_ = stack.pop()
        if any(a_ is s for s in all_ax):
            continue
        all_ax.append(a_)
        stack += list(getattr(a_, "child_axes", []))
    AXL, TKL = set(), set()
    for a_ in all_ax:
        if not getattr(a_, "axison", True):
            continue  # asking a hidden axis for its tick labels
            # makes matplotlib build them
        AXL.add(id(a_.xaxis.label))
        AXL.add(id(a_.yaxis.label))
        for _t in list(a_.get_xticklabels()) + list(a_.get_yticklabels()):
            TKL.add(id(_t))
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    items = []
    for t in fig.findobj(_mtext.Text):
        if not t.get_text().strip() or not t.get_visible():
            continue
        try:
            bb = t.get_window_extent(renderer=rend)
        except Exception:
            continue
        if bb.width > 0 and bb.height > 0:
            gid = t.get_gid()
            if gid is None and id(t) in AXL:
                gid = "axlabel"
            elif gid is None and id(t) in TKL:
                gid = "ticklabel"
            items.append((t.get_text().replace("\n", " ")[:28], bb, gid))
    clash = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a_, b_ = items[i][1], items[j][1]
            ox = min(a_.x1, b_.x1) - max(a_.x0, b_.x0)
            oy = min(a_.y1, b_.y1) - max(a_.y0, b_.y0)
            if ox > 1.5 and oy > 1.5:
                clash.append((items[i][0], items[j][0], ox, oy))
    fw, fh = fig.get_size_inches() * fig.dpi
    out = [
        (nm, bb)
        for nm, bb, _g in items
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fw + 1 or bb.y1 > fh + 1
    ]
    print(f"[lay ] {'BAD' if out else 'OK '} {len(out)} label(s) outside the canvas")
    for nm, bb in out[:8]:
        print(f"         {nm!r}  x {bb.x0:.0f}..{bb.x1:.0f}  y {bb.y0:.0f}..{bb.y1:.0f}")
    ok &= not out
    print(
        f"[lay ] {'BAD' if clash else 'OK '} {len(clash)} overlapping text pair(s) "
        f"among {len(items)} labels"
    )
    for t1, t2, ox, oy in clash[:12]:
        print(f"         {t1!r} x {t2!r}   ({ox:.0f} x {oy:.0f} px)")
    ok &= not clash
    ppm = fh / H
    near = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            g1, g2 = items[i][2], items[j][2]
            if g1 is not None and g1 == g2:  # lines of one stack
                continue
            if {g1, g2} == {"axlabel", "ticklabel"}:
                continue  # labelpad, not an accident
            a_, b_ = items[i][1], items[j][1]
            ox = min(a_.x1, b_.x1) - max(a_.x0, b_.x0)
            oy = min(a_.y1, b_.y1) - max(a_.y0, b_.y0)
            if ox > 1.5 and oy <= 1.5:
                near.append((-oy / ppm, items[i][0], items[j][0], "vertical"))
            elif oy > 1.5 and ox <= 1.5:
                near.append((-ox / ppm, items[i][0], items[j][0], "horizontal"))
    near.sort()
    tight = [n for n in near if n[0] < 0.80]
    worst = [n for n in tight if n[0] < 0.50]
    print(
        f"[lay ] {'BAD' if worst else 'OK '} {len(tight)} text pair(s) "
        f"closer than 0.80 mm, {len(worst)} closer than 0.50 mm"
    )
    for g, t1, t2, how in tight[:12]:
        print(f"         {g:5.2f} mm {how:10s} {t1!r} / {t2!r}")
    ok &= not worst

    # text vs. rules and arrows - the gap check above only sees text, which is
    # how an arrow was left running straight through a label
    # every axes, not just the canvas: a data curve inside an inset can run
    # straight through a label and nothing else would notice
    segs = []
    for a_ in all_ax:
        for pch in getattr(a_, "patches", []):
            ab = getattr(pch, "_posA_posB", None)
            if ab:
                segs.append((pch, "arrow", ab[0][0], ab[0][1], ab[1][0], ab[1][1]))
        for ln in getattr(a_, "lines", []):
            if ln.get_linestyle() in ("none", "None", " ", ""):
                continue
            xd, yd = list(ln.get_xdata()), list(ln.get_ydata())
            for k in range(len(xd) - 1):
                segs.append((ln, "line", xd[k], yd[k], xd[k + 1], yd[k + 1]))
    hits = set()
    for art, kind, sx0, sy0, sx1, sy1 in segs:
        # the artist's own transform, not transData: axhline and axvline are
        # blended, and a clipped segment that leaves the axes draws nothing
        tr = art.get_transform()
        if art.get_clip_on():
            cb = art.axes.patch.get_window_extent() if art.axes else None
        else:
            cb = None
        for u in np.linspace(0.0, 1.0, 40):
            try:
                px, py = tr.transform((sx0 + (sx1 - sx0) * u, sy0 + (sy1 - sy0) * u))
            except Exception:
                break
            if cb is not None and not (cb.x0 <= px <= cb.x1 and cb.y0 <= py <= cb.y1):
                continue
            for nm, bb, _g in items:
                if bb.x0 <= px <= bb.x1 and bb.y0 <= py <= bb.y1:
                    hits.add((kind, nm))
                    break
    print(
        f"[lay ] {'BAD' if hits else 'OK '} {len(hits)} label(s) crossed by " f"a rule or an arrow"
    )
    for kind, nm in sorted(hits)[:10]:
        print(f"         {kind} through {nm!r}")
    ok &= not hits
    lws = {}
    for a_ in all_ax:
        for ln in a_.lines:
            # a width that draws nothing is not a width in use: marker-only
            # lines, and single points, have no segment to draw
            if ln.get_linestyle() in ("none", "None", " ", ""):
                continue
            if len(ln.get_xdata()) < 2:
                continue
            v = round(float(ln.get_linewidth()), 2)
            lws[v] = lws.get(v, 0) + 1
        for pc in list(a_.patches) + list(a_.collections):
            try:
                ec = pc.get_edgecolor()
                while hasattr(ec, "__len__") and len(ec) and hasattr(ec[0], "__len__"):
                    ec = ec[0]
                if hasattr(ec, "__len__") and len(ec) == 4 and float(ec[3]) == 0.0:
                    continue  # ec="none": the width draws nothing
                v = pc.get_linewidth()
                v = float(v[0]) if hasattr(v, "__len__") else float(v)
            except Exception:
                continue
            if v > 0:
                lws[round(v, 2)] = lws.get(round(v, 2), 0) + 1
        for sp in a_.spines.values():
            if not sp.get_visible() or not getattr(a_, "axison", True):
                continue
            v = round(float(sp.get_linewidth()), 2)
            lws[v] = lws.get(v, 0) + 1
    thin = [v for v in lws if v < 0.25]
    print(
        f"[lw  ] {'BAD' if thin else 'OK '} line weights in use (pt): "
        + ", ".join(f"{v}x{lws[v]}" for v in sorted(lws))
    )
    ok &= not thin
    print(
        "[font] ==> "
        + ("PASS - submission ready" if ok and size_ok else "FAIL - do not submit this file")
    )
    return ok and size_ok


DILI, DICT = "#0072B2", "#D55E00"
MK = {"DILIrank": "o", "DICTrank": "s"}
HDR_BG, HDR_TX = "#E3E8EE", "#1E293B"
BAND, HI = "#F6F8FA", "#EBF0F5"
INK, DARK, MUTE, RULE, MARK = "#1A1A1A", "#4A4A4A", "#595959", "#C7CCD1", "#444444"

fig = plt.figure(figsize=(W / MM, H / MM))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


COL_L0, COL_L1 = 6.0, 82.0  # left column
COL_R0, COL_R1 = 88.0, 164.0  # right column
AXPAD, AXWID = 13.0, 52.0  # axis left pad / axis width (11 mm right)


def rect(x, y, w, h, fc="white", ec="none", lw=0.5, z=3):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z))


def arr(x0, y0, x1, y1, c=INK, lw=0.8, ms=1.0):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>,head_length=2.85,head_width=1.425",
            mutation_scale=ms,
            lw=lw,
            color=c,
            zorder=6,
            shrinkA=0,
            shrinkB=0,
        )
    )


def P(x, y, L):
    ax.text(x, y, L, fontsize=8.0, weight="bold", va="baseline", ha="left")


def TT(x, y, t, fs=7.0):
    ax.text(x, y, t, fontsize=fs, color=INK, va="baseline", ha="left")


def mini(x, y, w, h):
    a = ax.inset_axes([x, y, w, h], transform=ax.transData)
    a.tick_params(labelsize=6.2, pad=1.5)
    return a


# ================================================================= a pipeline
P(1.0, 115.5, "a")
AY, AH, HH = 87.0, 27.0, 6.0
COLS = [
    ("Compounds", 6.0, 24.8),
    ("Representation", 34.9, 36.1),
    ("Learner", 76.1, 26.8),
    ("Split by approval year", 107.1, 31.0),
    ("Held-out set", 142.2, 26.8),
]
rect(6.0, 87.0, 163.0, 21.0, BAND, z=1)
for t, cx, cw in COLS:
    rect(cx, AY + AH - HH, cw, HH, HDR_BG, z=3)
    ax.text(
        cx + cw / 2,
        AY + AH - HH / 2,
        t,
        fontsize=6.8,
        color=HDR_TX,
        ha="center",
        va="center",
        zorder=5,
    )

BH = 9.0
STACKS = []
ROWS = [
    ("DILIrank", DILI, 796, 640, 156, 0.655, 0.308),
    ("DICTrank", DICT, 919, 652, 267, 0.770, 0.614),
]
YC, MIDY = [102.5, 92.5], 97.5
for i, (nm, col, ntot, ntr, nte, ptr, pte) in enumerate(ROWS):
    yc = YC[i]
    rect(7.0, yc - BH / 2, 22.7, BH, col, z=4)
    STACKS.append(
        (
            [
                ax.text(
                    18.4,
                    yc,
                    nm,
                    fontsize=7.0,
                    color="white",
                    ha="center",
                    va="center",
                    zorder=5,
                    gid=f"ds{i}",
                ),
                ax.text(
                    18.4,
                    yc,
                    f"{ntot} drugs",
                    fontsize=6.1,
                    color="white",
                    ha="center",
                    va="center",
                    zorder=5,
                    gid=f"ds{i}",
                ),
            ],
            yc,
            BH,
        )
    )
    arr(30.4, yc, 34.3, MIDY + (2.8 if i == 0 else -2.8))
    arr(103.4, MIDY + (2.8 if i == 0 else -2.8), 106.7, yc)
    x0, x1 = 108.7, 135.0
    xc = x0 + (x1 - x0) * 0.78
    ax.plot([x0, x1], [yc + 1.2] * 2, color=MUTE, lw=0.8, zorder=4)
    ax.plot([xc, xc], [yc + 0.0, yc + 2.4], color=INK, lw=1.2, zorder=5)
    ax.text(xc, yc + 2.7, "2010", fontsize=6.0, color=INK, ha="center", va="bottom", zorder=5)
    ax.text(
        (x0 + xc) / 2,
        yc + 2.7,
        f"train {ntr}",
        fontsize=6.1,
        color=col,
        ha="center",
        va="bottom",
        zorder=5,
    )
    # centred on the whole timeline, not on the left half: the incoming
    # arrow lands at x = 103.6 and the label has to stay clear of it
    ax.text(
        (x0 + x1) / 2,
        yc - 0.8,
        f"year < 2010 · {ptr * 100:.1f}% positive",
        fontsize=6.0,
        color=DARK,
        ha="center",
        va="top",
        zorder=5,
    )
    arr(136.0, yc, 140.6, yc)
    rect(142.8, yc - BH / 2, 25.8, BH, "white", col, 0.8, 4)
    # the border already carries the dataset colour, so the numbers are set
    # in near-black: #D55E00 on white is 3.87:1, under the 4.5:1 floor
    STACKS.append(
        (
            [
                ax.text(
                    155.7,
                    yc,
                    f"{nte} drugs",
                    fontsize=6.8,
                    color=INK,
                    ha="center",
                    va="center",
                    zorder=5,
                    gid=f"ho{i}",
                ),
                ax.text(
                    155.7,
                    yc,
                    "year ≥ 2010",
                    fontsize=6.0,
                    color=DARK,
                    ha="center",
                    va="center",
                    zorder=5,
                    gid=f"ho{i}",
                ),
                ax.text(
                    155.7,
                    yc,
                    f"{pte * 100:.1f}% positive",
                    fontsize=6.1,
                    color=INK,
                    ha="center",
                    va="center",
                    zorder=5,
                    gid=f"ho{i}",
                ),
            ],
            yc,
            BH,
        )
    )

for cx, cw, items in (
    (35.4, 35.1, ["ECFP4 + 6 descriptors", "ECFP4 only", "MACCS keys", "RDKit descriptors only"]),
    (76.7, 24.8, ["XGBoost", "Random forest", "Logistic regression", "LightGBM"]),
):
    for j, r in enumerate(items):
        yy = MIDY + 4.0 - j * 2.7
        rect(cx, yy - 1.2, cw, 2.4, "white", RULE, 0.5, 4)
        ax.text(
            cx + 2.2, yy, r, fontsize=5.8, color=INK, va="center", zorder=5, gid=f"cell{cx:.0f}"
        )
        if j == 0:
            ax.text(
                cx + cw - 2.2,
                yy,
                "(primary)",
                fontsize=5.5,
                color=MUTE,
                ha="right",
                va="center",
                zorder=5,
                # same table row as the cell text beside it, so the row pitch
                # governs its spacing exactly as it does the other rows
                gid=f"cell{cx:.0f}",
            )
arr(71.5, MIDY, 75.5, MIDY)

fig.canvas.draw()
_r0 = fig.canvas.get_renderer()
_ppm0 = fig.get_size_inches()[1] * fig.dpi / H
for _objs, _yc, _bh in STACKS:
    _hs = [o.get_window_extent(renderer=_r0).height / _ppm0 for o in _objs]
    _pad = 0.45
    _gap = (_bh - 2 * _pad - sum(_hs)) / (len(_hs) - 1)
    _y = _yc + _bh / 2 - _pad
    for _o, _h in zip(_objs, _hs):
        _o.set_y(_y - _h / 2)
        _y -= _h + _gap

# ================================================================= b years
P(1.0, 79.64, "b")
TT(COL_L0, 79.64, "Approval years")
yr = {
    "DILIrank": pd.read_csv(f"{ROOT}/data/processed/dilirank2_with_year.csv")[
        "approval_year"
    ].dropna(),
    "DICTrank": pd.read_csv(f"{ROOT}/data/processed/dictrank_processed.csv")[
        "approval_year"
    ].dropna(),
}
b1 = mini(COL_L0 + AXPAD, 50.84, AXWID, 23.0)
bins = np.arange(1935, 2031, 5)
b1.hist(yr["DILIrank"], bins=bins, color=DILI, alpha=0.13, lw=0)
b1.hist(yr["DILIrank"], bins=bins, histtype="step", lw=1.2, color=DILI, label="DILIrank")
b1.hist(yr["DICTrank"], bins=bins, histtype="step", lw=1.2, color=DICT, label="DICTrank")
b1.axvline(2010, color=INK, lw=0.8, ls=(0, (2.5, 1.8)))
b1.set_xlim(1932, 2032)
b1.set_xticks([1940, 1960, 1980, 2000, 2020])
b1.set_ylim(0, 150)
b1.text(2013, 143, "2010", fontsize=6.2, color=INK, va="top")
b1.set_xlabel("approval year", fontsize=6.4, labelpad=1.5)
b1.set_ylabel("drugs", fontsize=6.4, labelpad=1.5)
b1.text(1935.33, 145.0, "DILIrank", fontsize=6.8, color=DILI, va="top")
b1.text(1935.33, 120.9, "DICTrank", fontsize=6.8, color=DICT, va="top")

# ================================================================= c table
P(70.0, 79.64, "c")
TT(75.0, 79.64, "Time split (T) and its random-split controls (R1–R3)")
TX, TW, RH, TOP = 75.0, 94.0, 5.7, 67.30
CX_TAG, CX_KIND, CX_N, CX_P = 3.0, 11.6, 23.2, 39.1
CX_M = [54.9, 70.8, 86.6]
HDRS = []
for t, dx in (
    ("design", CX_KIND),
    ("held-out\nsize", CX_N),
    ("held-out\npositive rate (%)", CX_P),
    ("same size\nas T", CX_M[0]),
    ("same held-out\nrate as T", CX_M[1]),
    ("same training\nrate as T", CX_M[2]),
):
    HDRS.append(
        ax.text(
            TX + dx,
            TOP + 4.2,
            t,
            fontsize=6.0,
            color=MUTE,
            ha="center",
            va="center",
            linespacing=1.4,
            zorder=5,
        )
    )

# The c title -> table header gap is the only inner gap set by drawn text, so
# it moves with the typeface. Measure it and pin the header top to the same
# height as the panel b axes, which is where the b title -> content gap is set.
for _ls in (1.4, 1.3, 1.2, 1.1, 1.0, 0.92):
    for h in HDRS:
        h.set_linespacing(_ls)
    fig.canvas.draw()
    _rend = fig.canvas.get_renderer()
    _ppm = fig.get_size_inches()[1] * fig.dpi / H
    _box = [h.get_window_extent(renderer=_rend) for h in HDRS]
    _dy = max(b.y1 for b in _box) / _ppm - b1.get_position().y1 * H
    _clear = min(b.y0 for b in _box) / _ppm - _dy - TOP
    if _clear >= 0.60:
        break
for h in HDRS:
    h.set_y(h.get_position()[1] - _dy)
print(
    f"[lay ] {'OK ' if _clear > 0.3 else 'BAD'} c header moved {-_dy:+.2f} mm, "
    f"{_clear:.2f} mm clear of the rule"
)
# key, on the title line: the circles have to be readable without the caption
for _cx, _fc, _ec, _lw, _tx, _lb in (
    (139.4, MARK, "none", 0.0, 141.2, "matched"),
    (152.1, "white", RULE, 0.8, 153.9, "unmatched"),
):
    ax.add_patch(Circle((_cx, 80.45), 1.05, fc=_fc, ec=_ec, lw=_lw, zorder=5))
    ax.text(_tx, 79.64, _lb, fontsize=6.0, color=DARK, va="baseline", ha="left")

ROWS2 = [
    ("T", "time split", "156 / 267", "30.8 / 61.4", None, None, None),
    ("R1", "random", "156 / 267", "59.1 / 72.7", 1, 0, 0),
    ("R2", "random", "92 / 189", "30.8 / 61.4", 1, 1, 0),
    ("R3", "random", "92 / 189", "30.8 / 61.4", 1, 1, 1),
]
for r, (tag, kind, nn, pp, m1, m2, m3) in enumerate(ROWS2):
    y = TOP - (r + 1) * RH
    if r == 0:
        rect(TX, y, TW, RH, HI, z=2)
    ax.text(
        TX + CX_TAG, y + RH / 2, tag, fontsize=7.0, color=INK, ha="center", va="center", zorder=5
    )
    ax.text(
        TX + CX_KIND, y + RH / 2, kind, fontsize=6.1, color=MUTE, ha="center", va="center", zorder=5
    )
    ax.text(TX + CX_N, y + RH / 2, nn, fontsize=6.3, color=INK, ha="center", va="center", zorder=5)
    ax.text(TX + CX_P, y + RH / 2, pp, fontsize=6.3, color=INK, ha="center", va="center", zorder=5)
    for k, m in enumerate([m1, m2, m3]):
        cxx = TX + CX_M[k]
        if m is None:
            ax.text(
                cxx,
                y + RH / 2,
                "reference",
                fontsize=6.0,
                color="#475569",
                ha="center",
                va="center",
                zorder=5,
            )
        elif m:
            ax.add_patch(Circle((cxx, y + RH / 2), 1.05, fc=MARK, ec="none", zorder=5))
        else:
            ax.add_patch(Circle((cxx, y + RH / 2), 1.05, fc="white", ec=RULE, lw=0.8, zorder=5))
ax.plot([TX, TX + TW], [TOP] * 2, color=INK, lw=0.8, zorder=6)
ax.plot([TX, TX + TW], [TOP - RH] * 2, color=RULE, lw=0.5, zorder=6)
ax.plot([TX, TX + TW], [TOP - 4 * RH] * 2, color=INK, lw=0.8, zorder=6)

# ================================================================= d e result
cv = pd.read_csv(f"{ROOT}/results/baseline_cv_per_fold.csv")
pc = pd.read_csv(f"{ROOT}/results/prevalence_control.csv")
# The Korean strings are values stored in results/*.csv, so they are
# lookup keys, not display text; the drawn label is the English one.
KEY = {"DILIrank": "DILIrank (hepatotoxicity)", "DICTrank": "DICTrank (cardiotoxicity)"}
DES = [
    ("random_cv", "Stratified CV"),  # the caption and Table 1 both call it stratified
    ("scaffold_cv", "Scaffold CV"),
    ("temporal", "Time split (T)"),
]
for metric, lab, letter, x0, ax0, ym in (
    ("AUROC", "Discrimination (AUROC)", "d", COL_L0, COL_L0 + AXPAD, (0.48, 0.80)),
    ("ECE", "Calibration error (ECE)", "e", 88.0, 101.0, (0.0, 0.60)),
):
    P(x0 - 5.0, 37.14, letter)
    TT(x0, 37.14, lab)
    a = mini(ax0, 7.34, AXWID, 24.0)
    if metric == "AUROC":
        a.axhline(0.5, color=MUTE, lw=0.8, ls=(0, (3, 2)), zorder=1)
        a.text(2.45, 0.508, "chance", fontsize=6.0, color=MUTE, ha="right", va="bottom")
    for j, (nm, col) in enumerate((("DILIrank", DILI), ("DICTrank", DICT))):
        mu, err = [], [[], []]
        for d, _ in DES:
            v = cv[(cv.dataset == nm) & (cv.split == d)]
            m = v[metric].mean()
            mu.append(m)
            if d == "temporal":
                if metric == "AUROC":
                    lo, hi = v.auroc_lo.values[0], v.auroc_hi.values[0]
                else:
                    t = pc[(pc.dataset == KEY[nm]) & (pc.setting.str.startswith("T."))]
                    lo, hi = t.ECE_lo.values[0], t.ECE_hi.values[0]
                err[0].append(m - lo)
                err[1].append(hi - m)
            else:
                sd = v[metric].std(ddof=1)
                err[0].append(sd)
                err[1].append(sd)
        off = (j - 0.5) * 0.40
        if metric == "ECE":
            a.bar(
                np.arange(3) + off,
                mu,
                0.38,
                color=col,
                edgecolor="white",
                lw=0.5,
                label=nm,
                zorder=3,
            )
            a.errorbar(
                np.arange(3) + off,
                mu,
                yerr=err,
                fmt="none",
                ecolor=INK,
                elinewidth=0.8,
                capsize=1.8,
                zorder=4,
            )
        else:
            a.errorbar(
                np.arange(3) + off,
                mu,
                yerr=err,
                fmt=MK[nm],
                ms=4.0,
                color=col,
                ecolor=col,
                elinewidth=0.8,
                capsize=1.8,
                label=nm,
                zorder=3,
                clip_on=False,
            )
        for k in range(3):
            a.text(
                k + off,
                mu[k] + err[1][k] + (ym[1] - ym[0]) * 0.045,
                f"{mu[k]:.3f}",
                fontsize=6.0,
                color=INK,
                ha="center",
                va="bottom",
            )
    a.set_xticks(range(3))
    a.set_xticklabels([l for _, l in DES], fontsize=6.5)
    a.set_xlim(-0.5, 2.5)
    a.set_ylim(*ym)
    a.set_ylabel(metric, fontsize=7.0, labelpad=1.5)
    if metric == "AUROC":
        a.plot([-0.42], [0.630], marker=MK["DILIrank"], ms=4.0, color=DILI, clip_on=False)
        a.text(-0.32, 0.630, "DILIrank", fontsize=6.8, color=DILI, va="center", ha="left")
        a.plot([-0.42], [0.580], marker=MK["DICTrank"], ms=4.0, color=DICT, clip_on=False)
        a.text(-0.32, 0.580, "DICTrank", fontsize=6.8, color=DICT, va="center", ha="left")
    else:
        a.text(-0.40, 0.446, "DILIrank", fontsize=6.8, color=DILI, va="center", ha="left")
        a.text(-0.40, 0.354, "DICTrank", fontsize=6.8, color=DICT, va="center", ha="left")


# the shared writer: it crops the canvas to the drawing and runs the same
# checks every other figure gets
K.save(fig, ax, "Fig1_study_design", W, H)
