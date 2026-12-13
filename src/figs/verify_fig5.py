"""Fig 5 audit - measured spacing, every drawn coordinate against its source."""

import io
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
fail = []

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, HERE)
src = io.open(f"{HERE}/fig5_remedies.py", encoding="utf-8").read()
ns = {"__name__": "__fig__", "__file__": f"{HERE}/fig5_remedies.py"}
cwd = os.getcwd()
os.chdir(HERE)
exec(compile(src, "fig5_remedies.py", "exec"), ns)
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

ROW1 = ["Recalibration ladder", "Conformal coverage"]
ROW2 = ["Annual retraining", "Label delay"]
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
print("=== text outside the canvas ===")
fw, fh = fig.get_size_inches() * fig.dpi
out = []
for t in fig.findobj(mtext.Text):
    if not t.get_text().strip() or not t.get_visible():
        continue
    bb = t.get_window_extent(renderer=rend)
    if bb.width <= 0:
        continue
    if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fw + 1 or bb.y1 > fh + 1:
        out.append(t.get_text().replace("\n", " ")[:32])
print(f"  {'BAD' if out else 'OK '} {len(out)}")
for o in out[:8]:
    print(f"    {o!r}")
if out:
    fail.append(f"texts outside the canvas {len(out)}")

print()
print("=== drawn coordinates vs source ===")
rec = pd.read_csv(f"{ROOT}/results/recalibration_results.csv")
cp = pd.read_csv(f"{ROOT}/results/conformal_prediction.csv")
pq = pd.read_csv(f"{ROOT}/results/prequential_retraining.csv")
dl = pd.read_csv(f"{ROOT}/results/prequential_delay_delta.csv")
ok = bad = 0


def xs_of(axname):
    out = []
    for ln in ns[axname].lines:
        out += [float(v) for v in ln.get_xdata()]
    return out


def xy_of(axname):
    out = []
    for ln in ns[axname].lines:
        out += [(float(x), float(y)) for x, y in zip(ln.get_xdata(), ln.get_ydata())]
    return out


def chk(name, hit, want):
    global ok, bad
    print(f"  {'OK ' if hit else 'BAD'} {name:44s} {want}")
    ok, bad = ok + hit, bad + (not hit)


xa = xs_of("a1")
for nm in ("DILIrank", "DICTrank"):
    d = rec[rec.dataset == ns["KEY"][nm]].set_index("method")
    for k, lab in ns["METH"]:
        want = float(d.loc[k, "ECE"])
        chk(f"a {nm} {lab}", any(abs(v - want) < 1e-9 for v in xa), f"{want:.4f}")

xb = xs_of("b1")
for nm in ("DILIrank", "DICTrank"):
    for al in (0.1, 0.2):
        r = cp[(cp.dataset == nm) & (np.isclose(cp.alpha, al))].iloc[0]
        for lab, want in (
            ("random", r.marginal_coverage_random),
            ("temporal", r.marginal_coverage_temporal),
            ("temporal negatives", r.coverage_negative_temporal),
        ):
            chk(
                f"b {nm} {int(100 * (1 - al))}% {lab}",
                any(abs(v - want) < 1e-9 for v in xb),
                f"{want:.4f}",
            )

xc = xs_of("c1")
for nm in ("DILIrank", "DICTrank"):
    d = pq[pq.dataset == nm].set_index("arm")
    for k, lab in ns["ARM"]:
        want = float(d.loc[k, "ece"])
        chk(f"c {nm} {lab}", any(abs(v - want) < 1e-9 for v in xc), f"{want:.4f}")

xyd = xy_of("d1")
sub = dl[dl.vs == "P0. fixed model"]
for _, r in sub.iterrows():
    hit = any(abs(x - r.delay) < 1e-9 and abs(y - r.dece) < 1e-9 for x, y in xyd)
    chk(f"d {r.dataset} delay {int(r.delay)} {r.arm.split('.')[0]}", hit, f"{r.dece:+.4f}")

print(f"  {ok} OK / {bad} BAD")
if bad:
    fail.append(f"coordinate {bad} mismatches")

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
