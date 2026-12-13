"""Shared machinery for the submission figures.

Fonts, palette, line weights, layout helpers and the checks that have to pass
before a figure file is written. Importing this module registers the real
typeface and aborts the run if it is not available, so no figure can be
written in a substitute font.
"""

import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as _fm
from matplotlib.ft2font import FT2Font
import matplotlib.text as _mtext
from matplotlib.patches import Rectangle, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FONT = "Helvetica Neue"  # change here only; the checker verifies it was applied
MM = 25.4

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


# --------------------------------------------------------------- appearance
RC = {
    "font.family": "sans-serif",
    "font.sans-serif": [FONT],
    "font.size": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
    "figure.dpi": 150,
    # bbox="tight" crops the canvas to the drawing, so the width drifts off 170 mm.
    # Without pinning it here, whatever another module set leaks in.
    "savefig.bbox": None,
    "savefig.pad_inches": 0.0,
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


def apply_rc():
    """Re-apply the house settings. Importing another module that sets its
    own rcParams silently undoes them, and the figure is then drawn in the
    wrong font."""
    mpl.rcParams.update(RC)


apply_rc()
prepare_font()
require_font()

DILI, DICT = "#0072B2", "#D55E00"
MK = {"DILIrank": "o", "DICTrank": "s"}
HDR_BG, HDR_TX = "#E3E8EE", "#1E293B"
BAND, HI = "#F6F8FA", "#EBF0F5"
INK, DARK, MUTE, RULE, MARK = "#1A1A1A", "#4A4A4A", "#595959", "#C7CCD1", "#444444"
REF = "#B4B9BF"  # reference rules: present, but behind the data
KEY = {"DILIrank": "DILIrank (hepatotoxicity)", "DICTrank": "DICTrank (cardiotoxicity)"}

LW_HAIR, LW_STD, LW_HEAVY = 0.5, 0.8, 1.2  # the only three line weights
LEG_MM = 3.7  # legend line pitch, centre to centre


def canvas(W, H):
    fig = plt.figure(figsize=(W / MM, H / MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    return fig, ax


def P(ax, x, y, L):
    """Panel letter. The only bold text in a figure."""
    return ax.text(x, y, L, fontsize=8.0, weight="bold", va="baseline", ha="left")


def TT(ax, x, y, t, fs=7.0, color=INK):
    return ax.text(x, y, t, fontsize=fs, color=color, va="baseline", ha="left")


def TTD(ax, x, y, head, ds, col, fs=7.0):
    """Title where only the dataset name carries colour.

    The set had three rules at once: all-black titles in the main figures,
    fully coloured ones in two supplementary figures. One rule now.
    """
    gid = "title%d" % len(ax.texts)
    t = ax.text(x, y, head + " \u2014 ", fontsize=fs, color=INK, va="baseline", ha="left", gid=gid)
    ax.figure.canvas.draw()
    r = ax.figure.canvas.get_renderer()
    w = t.get_window_extent(renderer=r).width
    x2 = ax.transData.inverted().transform(ax.transData.transform((x, y)) + (w, 0))[0]
    return ax.text(x2, y, ds, fontsize=fs, color=col, va="baseline", ha="left", gid=gid)


def runline(ax, x, y, parts, fs=7.0):
    """One line of text in several colours, laid out by measured width."""
    gid = "run%d" % len(ax.texts)
    ax.figure.canvas.draw()
    r = ax.figure.canvas.get_renderer()
    for txt, col in parts:
        t = ax.text(x, y, txt, fontsize=fs, color=col, va="baseline", ha="left", gid=gid)
        w = t.get_window_extent(renderer=r).width
        x = ax.transData.inverted().transform(ax.transData.transform((x, y)) + (w, 0))[0]
    return x


def mini(ax, x, y, w, h):
    a = ax.inset_axes([x, y, w, h], transform=ax.transData)
    a.tick_params(labelsize=6.2, pad=1.5)
    return a


def rect(ax, x, y, w, h, fc="white", ec="none", lw=LW_HAIR, z=3):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z))


def arr(ax, x0, y0, x1, y1, c=INK, lw=LW_STD, ms=5.5):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=ms,
            lw=lw,
            color=c,
            zorder=6,
            shrinkA=0,
            shrinkB=0,
        )
    )


def ppm(fig, H):
    """Pixels per millimetre on a canvas whose data height is H mm."""
    return fig.get_size_inches()[1] * fig.dpi / H


def distribute(fig, H, stacks, pad=0.45):
    """Space stacked lines evenly inside their box, by measured height.

    stacks: [([Text, ...], centre_y_mm, box_height_mm), ...]
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    k = ppm(fig, H)
    for objs, yc, bh in stacks:
        hs = [o.get_window_extent(renderer=r).height / k for o in objs]
        gap = (bh - 2 * pad - sum(hs)) / max(len(hs) - 1, 1)
        y = yc + bh / 2 - pad
        for o, h in zip(objs, hs):
            o.set_y(y - h / 2)
            y -= h + gap


def legend_rows(n, y_top, mm_per_unit):
    """Baseline positions for n legend labels at the shared pitch."""
    step = LEG_MM / mm_per_unit
    return [y_top - i * step for i in range(n)]


# the submission figures go to figures/, beside the ones the rest of the
# pipeline writes; FIG_OUT redirects them for a preview run
OUT = os.environ.get("FIG_OUT") or os.path.join(ROOT, "figures")


PAD_MM = 1.0  # the white edge the drawing is allowed to keep


def crop(fig, ax, W, H):
    """Trim the canvas down to the drawing, leaving PAD_MM on every side.

    The width is laid out by hand and already fills the column; the height
    was whatever the layout constants happened to add up to, which left
    4.5 mm of white above the panel letter. Returns the new height.
    """
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    ink = np.any(buf < 250, axis=2)
    rows, cols = np.any(ink, axis=1), np.any(ink, axis=0)
    if not rows.any():
        return H
    nrow, ncol = buf.shape[0], buf.shape[1]
    mmy, mmx = H / nrow, W / ncol
    top_px = int(np.argmax(rows))
    bot_px = int(np.argmax(rows[::-1]))
    left_px = int(np.argmax(cols))
    # The topmost thing in every figure is the panel letter, and a lowercase
    # letter with no ascender inks nothing in the upper part of its text box.
    # Trimming to the ink alone therefore leaves that box above the page edge,
    # which the audit counts as a label outside the canvas - and by how much is
    # decided by the typeface's metrics, so it shows up on one machine and not
    # another. The top edge is measured from the text boxes as well, which can
    # only keep more white there, never trim more. The other three edges stay
    # on the ink: a descender hanging below the last line of type is normal and
    # padding it out would add millimetres of white to every figure.
    rend = fig.canvas.get_renderer()
    for t in fig.findobj(_mtext.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        try:
            bb = t.get_window_extent(renderer=rend)
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        if bb.x1 < 0 or bb.y1 < 0 or bb.x0 > ncol or bb.y0 > nrow:
            continue  # parked off the canvas, not part of the drawing
        top_px = min(top_px, max(0, int(np.floor(nrow - bb.y1))))
    top, bot = top_px * mmy, bot_px * mmy
    H2 = H - top - bot + 2 * PAD_MM
    y0 = bot - PAD_MM
    fig.set_size_inches(W / MM, H2 / MM)
    ax.set_ylim(y0, y0 + H2)
    # the width is fixed by the journal, so the drawing is pinned to the same
    # left margin in every figure: centring the slack made the left edge land
    # somewhere different in each one, and they stack on the page
    left = left_px * mmx
    ax.set_xlim(left - PAD_MM, left - PAD_MM + W)
    fig.canvas.draw()
    # the checkers convert pixels to mm, and after the crop the declared
    # height is no longer the height on the page
    fig._fk_H = H2
    fig._fk_y0 = y0  # the data y the cropped canvas now starts at
    return H2


def save(fig, ax, name, W, H):
    """Write the vector file and a 600 dpi raster, then audit the vector."""
    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    H = crop(fig, ax, W, H)
    p = os.path.join(OUT, name)
    fig.savefig(p + ".png", dpi=600)
    fig.savefig(p + ".pdf")
    print("saved %s" % name)
    return audit(fig, ax, p + ".pdf", W, H)


def audit(fig, ax, pdf_path, W, H):
    """Everything that must be true before a file is written."""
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
        # tick labels that belong to no axes: asking an axis for its labels
        # once creates them, and they are never drawn. Every text this set
        # draws goes through an axes, so anything orphaned is a phantom.
        pa = getattr(t, "axes", None)
        if pa is None or not pa.get_visible():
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
    # a structure drawing packs symbols as tightly as the bonds allow, so the
    # spacing rules written for axis labels cannot apply to it. Those artists
    # are tagged "mol" and sit out the overlap, proximity and crossing checks;
    # they are still checked for the canvas edge, the fonts and the weights.
    chk = [it for it in items if (it[2] or "") != "mol"]
    clash = []
    for i in range(len(chk)):
        for j in range(i + 1, len(chk)):
            a_, b_ = chk[i][1], chk[j][1]
            ox = min(a_.x1, b_.x1) - max(a_.x0, b_.x0)
            oy = min(a_.y1, b_.y1) - max(a_.y0, b_.y0)
            if ox > 1.5 and oy > 1.5:
                clash.append((chk[i][0], chk[j][0], ox, oy))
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
        f"among {len(chk)} labels"
    )
    for t1, t2, ox, oy in clash[:12]:
        print(f"         {t1!r} x {t2!r}   ({ox:.0f} x {oy:.0f} px)")
    ok &= not clash
    ppm = fh / H
    near = []
    for i in range(len(chk)):
        for j in range(i + 1, len(chk)):
            g1, g2 = chk[i][2], chk[j][2]
            if g1 is not None and g1 == g2:  # lines of one stack
                continue
            if {g1, g2} == {"axlabel", "ticklabel"}:
                continue  # labelpad, not an accident
            a_, b_ = chk[i][1], chk[j][1]
            ox = min(a_.x1, b_.x1) - max(a_.x0, b_.x0)
            oy = min(a_.y1, b_.y1) - max(a_.y0, b_.y0)
            if ox > 1.5 and oy <= 1.5:
                near.append((-oy / ppm, chk[i][0], chk[j][0], "vertical"))
            elif oy > 1.5 and ox <= 1.5:
                near.append((-ox / ppm, chk[i][0], chk[j][0], "horizontal"))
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
            if (ln.get_gid() or "") == "mol":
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
            for nm, bb, _g in chk:
                if bb.x0 <= px <= bb.x1 and bb.y0 <= py <= bb.y1:
                    hits.add((kind, nm))
                    break
    print(
        f"[lay ] {'BAD' if hits else 'OK '} {len(hits)} label(s) crossed by " f"a rule or an arrow"
    )
    for kind, nm in sorted(hits)[:10]:
        print(f"         {kind} through {nm!r}")
    ok &= not hits
    # the declared size has to be the size the drawing uses. Nothing checked
    # this, and every two-panel figure sat in 153 mm of a 170 mm canvas with
    # 16 mm of white at the right and 1 mm at the left (2026-11-29).
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    ink = np.any(buf < 250, axis=2)
    rows, cols = np.any(ink, axis=1), np.any(ink, axis=0)
    if rows.any() and cols.any():
        r0, r1 = np.argmax(rows), len(rows) - 1 - np.argmax(rows[::-1])
        c0, c1 = np.argmax(cols), len(cols) - 1 - np.argmax(cols[::-1])
        mmx, mmy = W / buf.shape[1], H / buf.shape[0]
        mar = {
            "top": r0 * mmy,
            "bottom": (len(rows) - 1 - r1) * mmy,
            "left": c0 * mmx,
            "right": (len(cols) - 1 - c1) * mmx,
        }
        waste = (mar["left"] + mar["right"]) / W
        bad_m = [k for k, v in mar.items() if v > 6.0]
        if waste > 0.06:
            bad_m.append("width %.0f%% unused" % (100 * waste))
        print(
            f"[size] {'BAD' if bad_m else 'OK '} margins mm "
            + " ".join("%s %.1f" % (k, mar[k]) for k in ("top", "bottom", "left", "right"))
            + (("  <- " + ", ".join(bad_m)) if bad_m else "")
        )
        ok &= not bad_m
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
