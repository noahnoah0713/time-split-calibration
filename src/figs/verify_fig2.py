"""Fig 2 audit - measured spacing, every drawn number against its source."""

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
src = io.open(f"{HERE}/fig2_collapse.py", encoding="utf-8").read()
ns = {"__name__": "__fig__", "__file__": f"{HERE}/fig2_collapse.py"}
cwd = os.getcwd()
os.chdir(HERE)
exec(compile(src, "fig2_collapse.py", "exec"), ns)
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

print("=== title baselines ===")
row1 = ["Discrimination (AUROC)", "Calibration error (ECE)"]
# the title is drawn in two pieces so that only the dataset name carries
# colour; the black head is what sets the baseline
row2 = ["Brier decomposition (share)", "Reliability —", "DILIrank"]
for nm in row1 + row2:
    print(f"  bottom {B[nm][0]:7.2f}  top {B[nm][1]:7.2f}   {nm}")
for grp in (row1, row2):
    d = max(B[n][0] for n in grp) - min(B[n][0] for n in grp)
    print(f"  same-row bottom gap {d:.3f} mm  " + ("OK" if d < 0.05 else "BAD"))
    if d >= 0.05:
        fail.append(f"title height mismatch {d:.2f} mm")

print()
print("=== vertical gaps (measured) ===")
inner = [(f"{k} title -> axes", B[nm][0] - (ns["AXY1"] + ns["AXH1"])) for k, nm in zip("ab", row1)]
inner += [
    (f"{k} title -> axes", B[nm][0] - (ns["AXY2"] + ns["AXH2"])) for k, nm in zip("cde", row2)
]
for nm, g in inner:
    print(f"  {nm:18s} {g:6.2f} mm")
spread = max(g for _, g in inner) - min(g for _, g in inner)
print(f"  title-to-content gap spread {spread:.2f} mm  " + ("OK" if spread < 0.15 else "BAD"))
if spread >= 0.15:
    fail.append(f"title-to-content gap off by {spread:.2f} mm off")
print(
    f"  top margin {H - B['a'][1]:.2f} mm   "
    f"bottom margin {min(v[0] for v in B.values()):.2f} mm"
)

print()
print("=== drawn coordinates vs source ===")
import numpy as np

bd = pd.read_csv(f"{ROOT}/results/brier_decomposition.csv")
pc = pd.read_csv(f"{ROOT}/results/prevalence_control.csv")
gc = pd.read_csv(f"{ROOT}/results/grid_calibration.csv")
g3 = pd.read_csv(f"{ROOT}/results/grid_r3.csv")[["dataset", "rep", "model", "r3_ece_random"]]
grid = gc.merge(g3, on=["dataset", "rep", "model"], how="inner")
KEY = ns["KEY"]
ok = bad = 0


def chk(name, got, want, tol=1e-6):
    global ok, bad
    good = got is not None and abs(got - want) < tol
    print(
        f"  {'OK ' if good else 'BAD'} {name:44s} source {want:9.4f} / figure "
        + (f"{got:9.4f}" if got is not None else "   none")
    )
    ok, bad = ok + good, bad + (not good)


def ydata(axname, pick):
    """y values of the artists on one inset axes, flattened."""
    out = []
    for ln in ns[axname].lines:
        out.append((list(ln.get_xdata()), list(ln.get_ydata())))
    return pick(out)


# --- a: the eight AUROC points
a_pts = {}
for ln in ns["a1"].lines:
    for x, y in zip(ln.get_xdata(), ln.get_ydata()):
        if -0.3 < x < 3.3 and 0.4 < y < 0.9:
            a_pts.setdefault(round(float(x)), []).append(float(y))
for nm in ("DILIrank", "DICTrank"):
    sub = pc[pc.dataset == KEY[nm]].reset_index(drop=True)
    for k, lab in enumerate(("T", "R1", "R2", "R3")):
        want = float(sub.AUROC[k])
        got = next((v for v in a_pts.get(k, []) if abs(v - want) < 1e-6), None)
        chk(f"a {nm} {lab} AUROC", got, want)
        if k:
            sd = float(sub.AUROC_sd[k])
            seen = [abs(v - want) for v in a_pts.get(k, [])]
            got = next((d for d in seen if abs(d - sd) < 1e-6), None)
            chk(f"a {nm} {lab} AUROC s.d.", got, sd)

# --- b: 128 points, the four medians and the primary marker per setting
SET = [
    ("T", "ece_temporal"),
    ("R1", "r1_ece_random"),
    ("R2", "r2_ece_random"),
    ("R3", "r3_ece_random"),
]
drawn = []
for ln in ns["b1"].lines:
    drawn += [float(v) for v in ln.get_ydata()]
for nm in ("DILIrank", "DICTrank"):
    sub = grid[grid.dataset == nm]
    for lab, colname in SET:
        v = sub[colname].values
        med = float(np.median(v))
        got = next((d for d in drawn if abs(d - med) < 1e-9), None)
        chk(f"b {nm} {lab} median", got, med, 1e-9)
        prim = float(sub[(sub.rep == "ECFP4+desc") & (sub.model == "XGBoost")][colname].values[0])
        got = next((d for d in drawn if abs(d - prim) < 1e-9), None)
        chk(f"b {nm} {lab} primary setting", got, prim, 1e-9)
n_cloud = sum(1 for ln in ns["b1"].lines if len(ln.get_ydata()) == 16)
print(
    f"  {'OK ' if n_cloud == 8 else 'BAD'} b clouds {n_cloud}/8  (4 settings x 2 datasets, 16 points each)"
)
if n_cloud != 8:
    bad += 1

# --- c: the shares and the printed Brier rise
for nm in ("DILIrank", "DICTrank"):
    r = bd[bd.dataset == nm].iloc[0]
    rel = float(r.pct_from_reliability_A)
    # the remainder is not drawn any more; the axis names the one quantity
    for want in (f"{rel:.1f}%", f"Brier\n+{r.brier_temporal - r.brier_random_mean:.3f}"):
        good = want in B
        print(f"  {'OK ' if good else 'BAD'} c {nm} {want!r}")
        ok, bad = ok + good, bad + (not good)

print(f"  {ok} OK / {bad} BAD")
if bad:
    fail.append(f"coordinate/number {bad} mismatches")

print()
print("=== cache freshness ===")
import pickle

cache = f"{HERE}/probs_cache.pkl"
if os.path.exists(cache):
    blob = pickle.load(open(cache, "rb"))
    fresh = isinstance(blob, dict) and blob.get("key") == ns["cache_key"]()
    print(
        f"  {'OK ' if fresh else 'BAD'} probs_cache.pkl "
        + (
            "matches the data and the builder"
            if fresh
            else "data or builder changed - delete it and re-run"
        )
    )
    if not fresh:
        fail.append("probs_cache.pkl is out of date - delete it and re-run")
else:
    print("  OK  no cache, built in this run")

print()
print("=== every term drawn appears in the manuscript ===")
MAN = f"{ROOT}/manuscript"
tex = " ".join(
    io.open(os.path.join(MAN, f), encoding="utf-8", errors="ignore").read()
    for f in sorted(os.listdir(MAN))
    if f.endswith(".tex")
)
words = set()
for k in B:
    for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", k):
        words.add(w)
low = tex.lower()
missing = sorted(w for w in words if w.lower() not in low)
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
