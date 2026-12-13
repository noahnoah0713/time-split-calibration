"""Fig 6 audit - spacing, and every cell against the pair it sits on."""

import io
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
fail = []

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, HERE)
src = io.open(f"{HERE}/fig6_robustness.py", encoding="utf-8").read()
ns = {"__name__": "__fig__", "__file__": f"{HERE}/fig6_robustness.py"}
cwd = os.getcwd()
os.chdir(HERE)
exec(compile(src, "fig6_robustness.py", "exec"), ns)
os.chdir(cwd)
fig = ns["fig"]
H = getattr(fig, "_fk_H", ns["H"])  # after the canvas crop
import matplotlib.text as mtext

fig.canvas.draw()
rend = fig.canvas.get_renderer()
ppm = fig.get_size_inches()[1] * fig.dpi / H

B = {}
for t in fig.findobj(mtext.Text):
    k = t.get_text().strip()
    if k and t.get_visible():
        bx = t.get_window_extent(renderer=rend)
        B.setdefault(k, (bx.y0 / ppm, bx.y1 / ppm))

# the title is drawn in two pieces; the black head sets the baseline
ROW1 = ["ECE ratio —", "DILIrank"]
ROW2 = ["Discrimination loss by cut-off", "Calibration loss by cut-off"]
print("=== title baselines ===")
for nm in ROW1 + ROW2:
    print(f"  bottom {B[nm][0]:7.2f}  top {B[nm][1]:7.2f}   {nm}")
for grp in (ROW1, ROW2):
    d = max(B[n][0] for n in grp) - min(B[n][0] for n in grp)
    print(f"  same-row bottom gap {d:.3f} mm  " + ("OK" if d < 0.05 else "BAD"))
    if d >= 0.05:
        fail.append(f"title height mismatch {d:.2f} mm")

print()
print("=== vertical gaps (measured) ===")
inner = [(f"{k} title -> axes", B[nm][0] - (ns["AXY1"] + ns["AXH"])) for k, nm in zip("ab", ROW1)]
inner += [(f"{k} title -> axes", B[nm][0] - (ns["AXY2"] + ns["AXH"])) for k, nm in zip("cd", ROW2)]
for nm, g in inner:
    print(f"  {nm:18s} {g:6.2f} mm")
spread = max(g for _, g in inner) - min(g for _, g in inner)
print(f"  title-to-content gap spread {spread:.2f} mm  " + ("OK" if spread < 0.15 else "BAD"))
if spread >= 0.15:
    fail.append(f"title-to-content gap off by {spread:.2f} mm off")
print(f"  top margin {H - B['a'][1]:.2f} mm   bottom margin {min(v[0] for v in B.values()):.2f} mm")

print()
print("=== heatmap: each cell's number against its combination ===")
rm = pd.read_csv(f"{ROOT}/results/robustness_models.csv")
rc = pd.read_csv(f"{ROOT}/results/robustness_cutoff.csv")
MODELS, REPS = ns["MODELS"], ns["REPS"]
ok = bad = 0
for axn, nm in (("a1", "DILIrank"), ("b1", "DICTrank")):
    A = ns[axn]
    d = rm[rm.dataset == nm].set_index(["model", "rep"])
    seen = 0
    for t in A.texts:
        try:
            v = float(t.get_text())
        except ValueError:
            continue
        x, y = t.get_position()
        mk = MODELS[len(MODELS) - 1 - int(round(y))][0]
        rk = REPS[int(round(x))][0]
        want = float(d.loc[(mk, rk), "ece_ratio"])
        hit = abs(v - want) < 5e-3
        seen += 1
        ok, bad = ok + hit, bad + (not hit)
        if not hit:
            print(f"  BAD {nm} {mk} x {rk}: figure {v:.2f} / source {want:.2f}")
    print(f"  {nm}: cells {seen} checked")
    if seen != 16:
        print(f"  BAD {nm} cells, expected 16, got {seen}")
        bad += 1
    tl = [t.get_text() for t in A.get_yticklabels()]
    for k, (_, lab) in enumerate(reversed(MODELS)):
        hit = tl[k] == lab
        ok, bad = ok + hit, bad + (not hit)
        if not hit:
            print(f"  BAD {nm} row label {k}: {tl[k]!r} != {lab!r}")
    xl = [t.get_text() for t in A.get_xticklabels()]
    for k, (_, lab) in enumerate(REPS):
        hit = xl[k] == lab
        ok, bad = ok + hit, bad + (not hit)
        if not hit:
            print(f"  BAD {nm} column label {k}: {xl[k]!r} != {lab!r}")

print()
print("=== cutoff-year panel coordinates ===")
for axn, colname in (("c1", "d_auroc"), ("d1", "ece_ratio")):
    pts = []
    for ln in ns[axn].lines:
        pts += [float(v) for v in ln.get_ydata()]
    for nm in ("DILIrank", "DICTrank"):
        dd = rc[rc.dataset == nm].set_index("cutoff")
        for c in ns["CUTS"]:
            want = float(dd.loc[c, colname])
            hit = any(abs(v - want) < 1e-9 for v in pts)
            ok, bad = ok + hit, bad + (not hit)
            print(f"  {'OK ' if hit else 'BAD'} {axn[0]} {nm} {c} {colname} " f"{want:.4f}")
print(f"  {ok} OK / {bad} BAD")
if bad:
    fail.append(f"coordinate/label {bad} mismatches")

print()
print("=== every term drawn appears in the manuscript ===")
MAN = f"{ROOT}/manuscript"
tex = " ".join(
    io.open(os.path.join(MAN, f), encoding="utf-8", errors="ignore").read()
    for f in sorted(os.listdir(MAN))
    if f.endswith(".tex")
).lower()
words = set()
for k in B:
    for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", k):
        words.add(w)
missing = sorted(w for w in words if w.lower() not in tex)
print(f"  terms drawn {len(words)}, missing from the manuscript: {len(missing)}")
for w in missing:
    print(f"    {w}")
if missing:
    fail.append(f"terms not in the manuscript {len(missing)}")

print()
print("=" * 60)
print("verdict: " + ("PASS" if not fail else f"FAIL {len(fail)}"))
for f_ in fail:
    print("   - " + f_)
