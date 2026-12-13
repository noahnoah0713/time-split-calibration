"""Fig 3 audit - measured spacing, every drawn coordinate against its source."""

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
src = io.open(f"{HERE}/fig3_prevalence.py", encoding="utf-8").read()
ns = {"__name__": "__fig__", "__file__": f"{HERE}/fig3_prevalence.py"}
cwd = os.getcwd()
os.chdir(HERE)
exec(compile(src, "fig3_prevalence.py", "exec"), ns)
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
rows = ["Calibration error (ECE)", "Ratio to the zero-gap value"]
for nm in rows:
    print(f"  bottom {B[nm][0]:7.2f}  top {B[nm][1]:7.2f}   {nm}")
d = max(B[n][0] for n in rows) - min(B[n][0] for n in rows)
print(f"  same-row bottom gap {d:.3f} mm  " + ("OK" if d < 0.05 else "BAD"))
if d >= 0.05:
    fail.append(f"title height mismatch {d:.2f} mm")

print()
print("=== vertical gaps (measured) ===")
top = ns["AXY"] + ns["AXH"]
inner = [(f"{k} title -> axes", B[nm][0] - top) for k, nm in zip("ab", rows)]
for nm, g in inner:
    print(f"  {nm:18s} {g:6.2f} mm")
spread = max(g for _, g in inner) - min(g for _, g in inner)
print(f"  title-to-content gap spread {spread:.2f} mm  " + ("OK" if spread < 0.15 else "BAD"))
if spread >= 0.15:
    fail.append(f"title-to-content gap off by {spread:.2f} mm off")
print(f"  top margin {H - B['a'][1]:.2f} mm   bottom margin {min(v[0] for v in B.values()):.2f} mm")

print()
print("=== drawn coordinates vs source ===")
sw = pd.read_csv(f"{ROOT}/results/prevalence_sweep.csv")
ft = pd.read_csv(f"{ROOT}/results/prevalence_sweep_fit.csv")
ok = bad = 0


def pts(axname):
    out = []
    for ln in ns[axname].lines:
        out += list(zip(ln.get_xdata(), ln.get_ydata()))
    return [(float(x), float(y)) for x, y in out]


pa, pb = pts("a1"), pts("b1")
for nm, _ in ns["DS"]:
    d_ = sw[sw.dataset == nm].sort_values("gap")
    z = d_[d_.is_test_rate].iloc[0]
    for _, r in d_.iterrows():
        for lab, series, want in (
            ("a ECE", pa, r.ece),
            ("b ECE ratio", pb, r.ece / z.ece),
            ("b AUROC ratio", pb, r.auroc / z.auroc),
        ):
            hit = any(abs(x - r.gap) < 1e-9 and abs(y - want) < 1e-9 for x, y in series)
            ok, bad = ok + hit, bad + (not hit)
            if not hit:
                print(f"  BAD {lab:12s} {nm} gap {r.gap:+.3f} expected {want:.4f}")
    # cross-file checks. prevalence_sweep_fit.csv computes gap_obs from the
    # nominal rates and interpolates the ECE onto the grid, while the sweep
    # file carries the rates the sub-sampling actually realised. The two are
    # independent estimates of the same quantity, so the bar is the precision
    # the paper reports: three decimals, i.e. anything under 5e-4 rounds alike.
    XTOL = 5e-4
    obs = d_[d_.is_pre2010_rate]
    if len(obs) != 1:
        print(f"  BAD {nm} time-split gap markers: {len(obs)}")
        bad += 1
    else:
        g = float(ft[ft.dataset == nm].gap_obs.iloc[0])
        dg = abs(float(obs.gap.iloc[0]) - g)
        same = dg < XTOL
        print(
            f"  {'OK ' if same else 'BAD'} {nm} time-split gap  fit {g:+.6f} "
            f"/ sweep {float(obs.gap.iloc[0]):+.6f}  diff {dg:.2e}"
        )
        ok, bad = ok + same, bad + (not same)
    e0 = float(ft[ft.dataset == nm].ece_at_gap0.iloc[0])
    de = abs(float(z.ece) - e0)
    same = de < XTOL
    print(
        f"  {'OK ' if same else 'BAD'} {nm} ECE at gap 0  fit {e0:.6f} "
        f"/ sweep {float(z.ece):.6f}  diff {de:.2e}"
    )
    ok, bad = ok + same, bad + (not same)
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
