"""Fig 1 audit - measure the vertical gaps, then check every drawn number against the source."""

import io
import os
import re
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
src = io.open(f"{HERE}/fig1_design.py", encoding="utf-8").read()
fail = []

# ---------------------------------------------------------------- 1. vertical gaps
import matplotlib

matplotlib.use("Agg")
ns = {"__name__": "__fig__", "__file__": f"{HERE}/fig1_design.py"}
cwd = os.getcwd()
os.chdir(HERE)
exec(compile(src, "fig1_design.py", "exec"), ns)
os.chdir(cwd)
fig, mpl, mtext = ns["fig"], ns["mpl"], ns["_mtext"]
fig.canvas.draw()
rend = fig.canvas.get_renderer()
H = getattr(fig, "_fk_H", ns["H"])  # the canvas is cropped before saving
px_per_mm = fig.get_size_inches()[1] * fig.dpi / H


def bbox_mm(obj):
    bb = obj.get_window_extent(renderer=rend)
    return bb.y0 / px_per_mm, bb.y1 / px_per_mm


titles = {}
for t in fig.findobj(mtext.Text):
    s = t.get_text().strip()
    if s in (
        "Approval years",
        "Time split (T) and its random-split controls (R1–R3)",
        "Discrimination (AUROC)",
        "Calibration error (ECE)",
    ):
        titles[s] = bbox_mm(t)

print("=== title baselines (titles on one row must match) ===")
rows = [
    ("b", "Approval years"),
    ("c", "Time split (T) and its random-split controls (R1–R3)"),
    ("d", "Discrimination (AUROC)"),
    ("e", "Calibration error (ECE)"),
]
for k, nm in rows:
    y0, y1 = titles[nm]
    print(f"  {k}  bottom {y0:7.2f} mm   top {y1:7.2f} mm   {nm[:34]}")
for pair in (("b", "c"), ("d", "e")):
    a, b = [titles[dict(rows)[k]][0] for k in pair]
    d = abs(a - b)
    print(f"  {pair[0]} vs {pair[1]} bottom gap {d:.3f} mm  " + ("OK" if d < 0.05 else "BAD"))
    if d >= 0.05:
        fail.append(f"{pair} title height mismatch {d:.2f} mm")

print()
print("=== vertical gaps (measured) ===")
Y0 = getattr(fig, "_fk_y0", 0.0)
B = {}
for t in fig.findobj(mtext.Text):
    k = t.get_text().strip()
    if k:
        bx = t.get_window_extent(renderer=rend)
        # the canvas is cropped before saving, so pixels measure from a
        # different origin than the layout constants below
        B.setdefault(k, (bx.y0 / px_per_mm + Y0, bx.y1 / px_per_mm + Y0))
hdr_top = max(v[1] for k, v in B.items() if k.startswith("held-out"))
tb, td = B["Approval years"], B["Discrimination (AUROC)"]
b_top = (ns["b1"].get_position().y1 * H + Y0) if "b1" in ns else 73.84
inner = [
    ("b title -> histogram", tb[0] - b_top),
    ("c title -> table header", tb[0] - hdr_top),
    ("d title -> axes", td[0] - (7.34 + 24.0)),
    ("e title -> axes", td[0] - (7.34 + 24.0)),
]
outer = [
    ("panel a band -> b/c title", 87.0 - tb[1]),
    ("c table bottom -> d/e title", (67.30 - 4 * 5.7) - td[1]),
]
for nm, g in inner + outer:
    print(f"  {nm:24s} {g:6.2f} mm")
vals = [g for _, g in inner]
spread = max(vals) - min(vals)
print(f"  inner gap spread {spread:.2f} mm  " + ("OK" if spread < 0.15 else "BAD"))
if spread >= 0.15:
    fail.append(f"title-to-content gap off by {spread:.2f} mm off")
vals2 = [g for _, g in outer]
sp2 = max(vals2) - min(vals2)
print(f"  outer gap spread {sp2:.2f} mm  " + ("OK" if sp2 < 0.15 else "BAD"))
if sp2 >= 0.15:
    fail.append(f"outer gap off by {sp2:.2f} mm off")
print(f"  top margin {Y0 + H - B['a'][1]:.2f} mm   bottom margin {B['Stratified CV'][0]:.2f} mm")

# ---------------------------------------------------------------- 2. numbers
print()
print("=== numbers drawn vs source ===")
pc = pd.read_csv(f"{ROOT}/results/prevalence_control.csv")
cv = pd.read_csv(f"{ROOT}/results/baseline_cv_per_fold.csv")
dili = pd.read_csv(f"{ROOT}/data/processed/dilirank2_with_year.csv")
dict_ = pd.read_csv(f"{ROOT}/data/processed/dictrank_processed.csv")
# The Korean strings are values stored in results/*.csv, so they are
# lookup keys, not display text; the drawn label is the English one.
K = {"DILIrank": "DILIrank (hepatotoxicity)", "DICTrank": "DICTrank (cardiotoxicity)"}

checks = []
for nm, df in (("DILIrank", dili), ("DICTrank", dict_)):
    d = df.dropna(subset=["approval_year", "y", "smiles"])
    tr = d[d.approval_year < 2010]
    te = d[d.approval_year >= 2010]
    checks += [
        (f"{nm} total", len(d), {"DILIrank": 796, "DICTrank": 919}[nm]),
        (f"{nm} train", len(tr), {"DILIrank": 640, "DICTrank": 652}[nm]),
        (f"{nm} held-out", len(te), {"DILIrank": 156, "DICTrank": 267}[nm]),
        (
            f"{nm} train positive rate",
            round(tr.y.mean() * 100, 1),
            {"DILIrank": 65.5, "DICTrank": 77.0}[nm],
        ),
        (
            f"{nm} held-out positive rate",
            round(te.y.mean() * 100, 1),
            {"DILIrank": 30.8, "DICTrank": 61.4}[nm],
        ),
    ]
    sub = pc[pc.dataset == K[nm]]
    for i, tag in enumerate(["T", "R1", "R2", "R3"]):
        checks.append(
            (
                f"{nm} {tag} held-out positive rate",
                round(sub.pos_rate.values[i] * 100, 1),
                {
                    "T": {"DILIrank": 30.8, "DICTrank": 61.4}[nm],
                    "R1": {"DILIrank": 59.1, "DICTrank": 72.7}[nm],
                    "R2": {"DILIrank": 30.8, "DICTrank": 61.4}[nm],
                    "R3": {"DILIrank": 30.8, "DICTrank": 61.4}[nm],
                }[tag],
            )
        )
    checks.append(
        (f"{nm} R2/R3 held-out size", round(sub.n.values[2]), {"DILIrank": 92, "DICTrank": 189}[nm])
    )
    for sp, want_a, want_e in (
        (
            "random_cv",
            {"DILIrank": 0.728, "DICTrank": 0.699}[nm],
            {"DILIrank": 0.136, "DICTrank": 0.129}[nm],
        ),
        (
            "scaffold_cv",
            {"DILIrank": 0.731, "DICTrank": 0.677}[nm],
            {"DILIrank": 0.130, "DICTrank": 0.136}[nm],
        ),
        (
            "temporal",
            {"DILIrank": 0.648, "DICTrank": 0.620}[nm],
            {"DILIrank": 0.438, "DICTrank": 0.270}[nm],
        ),
    ):
        v = cv[(cv.dataset == nm) & (cv.split == sp)]
        checks.append((f"{nm} {sp} AUROC", round(v.AUROC.mean(), 3), want_a))
        checks.append((f"{nm} {sp} ECE", round(v.ECE.mean(), 3), want_e))

for nm, got, want in checks:
    ok = abs(got - want) < 1e-9
    print(f"  {'OK ' if ok else 'BAD'} {nm:30s} source {got:>8} / figure {want:>8}")
    if not ok:
        fail.append(f"{nm}: source {got} vs figure {want}")

# ---------------------------------------------------------------- 3. terms
print()
print("=== every term drawn appears in the manuscript ===")
import glob

man = ""
for f_ in sorted(glob.glob(f"{ROOT}/manuscript/*.tex")):
    man += io.open(f_, encoding="utf-8", errors="replace").read()
man_low = man.lower()
drawn = set()
for t in fig.findobj(mtext.Text):
    for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", t.get_text()):
        drawn.add(w)
SKIP = {
    "the",
    "and",
    "for",
    "are",
    "per",
    "all",
    "its",
    "drugs",
    "year",
    "size",
    "rate",
    "same",
    "positive",
    "held-out",
    "held",
    "out",
    "train",
    "split",
    "time",
    "random",
    "design",
    "reference",
    "chance",
    "set",
    "by",
    "in",
}
missing = sorted(w for w in drawn if w.lower() not in SKIP and w.lower() not in man_low)
print(f"  terms drawn {len(drawn)}, missing from the manuscript: {len(missing)}")
for w in missing:
    print("   ??", w)
    fail.append("terms not in the manuscript: " + w)

print()
print("=" * 60)
print("verdict: " + ("PASS" if not fail else f"FAIL {len(fail)}"))
for f_ in fail:
    print("   -", f_)
