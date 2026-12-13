r"""
Build the figures for submission.

Layout
  - Submission figures are drawn at 170 mm, the J Cheminform full-page
    width. src/verify14.py re-measures every placed figure in the compiled
    document and checks the scale is 1.000.
  - The graphical abstract below is the exception: it is drawn to the
    journal's own 920 x 300 px specification, not to a text width.
  - Type is Helvetica Neue throughout; src/figs/figkit.py pins the sizes
    and refuses to fall back to another face.
  - Every figure is written twice: PDF (vector, for submission) and PNG
    (600 dpi, for checking).
  - House rules: no grid lines, spines on the left and bottom only, ticks
    outside, no hatching (it blocks up in print and is noisy on screen).

What the colours mean - this never changes between figures
----------------------------------------------------------
  blue   = DILIrank
  orange = DICTrank
  grey   = random-split control, reference lines, chance level

  Colour is always the dataset. The kind of split is carried by position,
  panel and marker shape instead. Only where one dataset's splits are
  contrasted inside a single panel is the random arm drawn in grey, which
  collides with neither dataset colour. The earlier scheme let the same
  two colours mean 'time split / random split' in some figures and
  'DILIrank / DICTrank' in others, which misleads a reader who learned
  the first one.

Figures
  Fig 1   study design and the headline result
  Fig 2   calibration collapse
  Fig 3   prevalence gap
  Fig 4   the shift is not covariate shift
  Fig 5   remedies
  Fig 6   robustness
  Fig S1  alpha matching             (Additional file 1)
  Fig S2  loss against similarity    (Additional file 1)
  Fig S3  decision curve             (Additional file 1)
  Fig S4  ATC-stratified performance (Additional file 1)
  Fig S5  curation chain             (Additional file 1)
  Fig S6  removed structures         (Additional file 1)

  One generator per figure lives in src/figs/. Each checks its own fonts,
  canvas width, line weights and label collisions, and prints PASS or
  FAIL on its last line; this module runs them in order and stops on a
  FAIL. Figure numbers follow first citation in the text, as the journal
  requires.

Usage
    python src/make_figures.py submission   # the twelve figures
    python src/make_figures.py supp         # the graphical abstract
    python src/make_figures.py              # both

Output
    figures/*.pdf, figures/*.png            (FIG_OUT overrides the folder)
"""

import os
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
# Output folder; figures/ by default, overridden by FIG_OUT.
# Why - a trial run on a machine without the right fonts draws with a
# substitute face and overwrites the submission files. That happened once
# (2026-10-22, recovered with git show). Previews set FIG_OUT.
FIG = Path(os.environ.get("FIG_OUT", ROOT / "figures"))
FIG.mkdir(parents=True, exist_ok=True)

SEED, CUTOFF = 42, 2010
N_BINS = 10

# ------------------------------------------------------------ style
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
        "pdf.fonttype": 42,  # embed the fonts, still editable
        "ps.fonttype": 42,
    }
)

# Colour-blind safe palette (Wong B. Points of view: Color blindness.
# Nat Methods 2011;8:441). The pair used for the two datasets was checked:
# dE 21.9 under red-green deficiency, 31.2 under normal vision, and at
# least 3:1 against the background.
C = {
    "dili": "#0072B2",  # DILIrank, blue
    "dict": "#D55E00",  # DICTrank, orange
    "ref": "#666666",  # random-split control, reference lines, chance level
    "gray": "#666666",
    "accent": "#E69F00",
    "green": "#009E73",
    "purple": "#CC79A7",
}
# Dataset name -> colour and marker. Never picked by hand per figure.
DS_COLOR = {"DILIrank": C["dili"], "DICTrank": C["dict"]}
DS_MARKER = {"DILIrank": "o", "DICTrank": "s"}


def ds_color(name):
    """Match even when something trails the name, as in 'DILIrank 2.0'."""
    for k, v in DS_COLOR.items():
        if str(name).startswith(k):
            return v
    return C["gray"]


def bare(ax):
    """House axes: no grid, spines left and bottom only, ticks outside."""
    ax.tick_params(axis="y", pad=1.5)
    ax.tick_params(axis="x", pad=2.5)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"  saved {FIG.name}/{name}.pdf, .png")


def panel_label(ax, txt, x=-0.16, y=1.08):
    """Panel letters are lower-case bold 8 pt. At the earlier 12 pt they
    dwarfed the 7 pt axis type and were read before the drawing."""
    ax.text(x, y, txt, transform=ax.transAxes, fontsize=8, fontweight="bold", va="top", ha="left")


# ------------------------------------------------------------ shared
def featurize(smiles):
    fps, desc = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        fps.append(np.array(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048), dtype=np.float32))
        desc.append(
            [
                Descriptors.MolWt(m),
                Descriptors.MolLogP(m),
                Descriptors.TPSA(m),
                Descriptors.NumHDonors(m),
                Descriptors.NumHAcceptors(m),
                Descriptors.NumRotatableBonds(m),
            ]
        )
    return np.hstack([np.array(fps), np.array(desc)])


def make_model():
    return XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
    )


def load(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["approval_year", "y", "smiles"]).copy()
    df["approval_year"] = df["approval_year"].astype(int)
    df["y"] = df["y"].astype(int)
    return df.reset_index(drop=True)


def get_probs(df):
    """Predicted probabilities for the time split and for a random split."""
    X = featurize(df["smiles"].tolist())
    y = df["y"].values
    tr = df["approval_year"].values < CUTOFF
    te = ~tr

    m = make_model().fit(X[tr], y[tr])
    p_t = m.predict_proba(X[te])[:, 1]

    # Random: one draw of the same size, for the figure
    r = np.random.default_rng(SEED)
    idx = r.permutation(len(y))
    ti, ri = idx[: te.sum()], idx[te.sum() :]
    mm = make_model().fit(X[ri], y[ri])
    p_r = mm.predict_proba(X[ti])[:, 1]

    return y[te], p_t, y[ti], p_r


def _rect(ax, x0, y0, w, h, ec, fc="none", lw=0.6, ls="-"):
    ax.add_patch(
        plt.Rectangle(
            (x0, y0),
            w,
            h,
            transform=ax.transAxes,
            fill=fc != "none",
            fc=fc,
            ec=ec,
            lw=lw,
            ls=ls,
            zorder=1,
        )
    )


def _blank(figsize):
    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def _split_facts():
    """Time-split train/held-out sizes and positive rates, read from the
    result files only. The split name below is the Korean value stored in
    trivial_baseline.csv, so it is a lookup key, not display text."""
    tb = pd.read_csv(RES / "trivial_baseline.csv")
    tb = tb[
        # The Korean string is the split name stored in the CSV, so it
        # is a lookup key, not display text.
        tb["split"].astype(str).str.contains("time")
        & tb["predictor"].astype(str).str.startswith("M.")
    ]
    out = {}
    for ds in ("DILIrank", "DICTrank"):
        r = tb[tb["dataset"].astype(str).str.startswith(ds)]
        assert len(r) == 1, (ds, len(r))
        r = r.iloc[0]
        out[ds] = dict(
            ntr=int(r["n_train"]),
            nte=int(r["n_test"]),
            ptr=float(r["pi_train"]),
            pte=float(r["pi_test"]),
        )
    assert out["DILIrank"]["ntr"] + out["DILIrank"]["nte"] == 796
    assert out["DICTrank"]["ntr"] + out["DICTrank"]["nte"] == 919
    return out


# ======================================================= graphical abstract
# Journal specification (checked 2026-10-25): 920 x 300 px, at most
# 150 KB, jpeg/png/svg, white background, colour encouraged.
#
# Two things to watch.
#  1) 920 x 300 px is a very small canvas. Type set at 7-9 pt rasterises
#     to about 10 px and blocks up, which is what happened on 2026-10-26.
#     So the type is larger here and the wording shorter.
#  2) The specification also takes svg, so a vector copy goes out too,
#     with the text converted to paths (svg.fonttype="path") so it looks
#     the same without the font installed. The svg is what is submitted;
#     the png is the preview and the fallback.
GA_W, GA_H, GA_DPI = 920, 300, 100
GA_HIRES = 4  # scale of the reading copy


def _ga_panel_rule(ax, x):
    ax.plot([x, x], [0.06, 0.88], transform=ax.transAxes, color="#D0D0D0", lw=1.0)


def _ga_draw(ax, f, d_auroc, ratio, d_ece):
    """The graphical abstract. Type is sized to read at 920 px wide."""
    for x in (0.345, 0.665):
        _ga_panel_rule(ax, x)

    def head(x, txt):
        ax.text(
            x,
            0.915,
            txt,
            transform=ax.transAxes,
            fontsize=13.0,
            va="center",
            fontweight="bold",
        )

    def note(x, y, txt, fs=8.5):
        ax.text(x, y, txt, transform=ax.transAxes, fontsize=fs, va="center", color=C["gray"])

    # ---- 1 design
    head(0.022, "Split at approval year 2010")
    note(0.022, 0.775, "two FDA reference lists, one model, one feature set")
    for k, ds in enumerate(("DILIrank", "DICTrank")):
        y = 0.50 - k * 0.235
        col = DS_COLOR[ds]
        d = f[ds]
        ax.text(
            0.022,
            y,
            ds,
            transform=ax.transAxes,
            fontsize=11.0,
            color=col,
            va="center",
            fontweight="bold",
        )
        _rect(ax, 0.150, y - 0.075, 0.125, 0.15, ec=col, fc=col + "22", lw=1.1)
        _rect(ax, 0.280, y - 0.075, 0.052, 0.15, ec=col, fc=col + "88", lw=1.1)
        ax.text(
            0.2125,
            y,
            "%d" % d["ntr"],
            transform=ax.transAxes,
            fontsize=11.5,
            ha="center",
            va="center",
        )
        ax.text(
            0.306,
            y,
            "%d" % d["nte"],
            transform=ax.transAxes,
            fontsize=11.5,
            ha="center",
            va="center",
        )
    note(0.2125, 0.115, "trained on", 8.0)
    note(0.306, 0.115, "held out", 8.0)

    # ---- 2 result; the bar length is the ratio
    head(0.368, "Calibration collapses")
    note(0.368, 0.775, "calibration error against a matched random split")
    unit = 0.042
    for k, ds in enumerate(("DILIrank", "DICTrank")):
        col = DS_COLOR[ds]
        y = 0.50 - k * 0.235
        ax.text(
            0.368,
            y,
            ds,
            transform=ax.transAxes,
            fontsize=11.0,
            color=col,
            va="center",
            fontweight="bold",
        )
        _rect(ax, 0.455, y + 0.012, unit, 0.062, ec=C["gray"], fc="#DCDCDC", lw=0.9)
        _rect(ax, 0.455, y - 0.082, unit * ratio[ds], 0.062, ec=col, fc=col + "AA", lw=0.9)
        ax.text(
            0.455 + unit * ratio[ds] + 0.010,
            y - 0.051,
            "×%.2f" % ratio[ds],
            transform=ax.transAxes,
            fontsize=13.0,
            va="center",
            fontweight="bold",
            color=col,
        )
    note(
        0.368,
        0.115,
        "AUROC falls only %.3f and %.3f" % (d_auroc["DILIrank"], d_auroc["DICTrank"]),
    )

    # ---- 3 remedy
    head(0.688, "One remedy survives")
    note(0.688, 0.775, "refit as approvals accumulate, recalibrating each time")
    for k, ds in enumerate(("DILIrank", "DICTrank")):
        col = DS_COLOR[ds]
        y = 0.50 - k * 0.235
        ax.text(
            0.688,
            y,
            ds,
            transform=ax.transAxes,
            fontsize=11.0,
            color=col,
            va="center",
            fontweight="bold",
        )
        ax.text(
            0.818,
            y,
            "ECE −%.3f" % abs(d_ece[ds]),
            transform=ax.transAxes,
            fontsize=13.0,
            va="center",
            fontweight="bold",
            color=col,
        )
    note(0.688, 0.115, "an upper bound: labels assumed final at approval")


def fig_graphical_abstract():
    f = _split_facts()
    perm = pd.read_csv(RES / "permutation_test.csv").set_index("dataset")
    pc = pd.read_csv(RES / "prevalence_control.csv")
    pre = pd.read_csv(RES / "prequential_retraining_delta.csv")
    d_auroc, ratio, d_ece = {}, {}, {}
    for ds in ("DILIrank", "DICTrank"):
        d_auroc[ds] = float(perm.loc[ds, "delta_auroc"])
        r = pc[
            pc["dataset"].astype(str).str.startswith(ds)
            & pc["setting"].astype(str).str.startswith("R1")
        ]
        assert len(r) == 1, ds
        ratio[ds] = float(r.iloc[0]["ece_ratio"])
        q = pre[
            pre["dataset"].astype(str).str.startswith(ds)
            & pre["arm"].astype(str).str.startswith("P2")
        ]
        assert len(q) == 1, ds
        d_ece[ds] = float(q.iloc[0]["delta"])

    # Three copies are written.
    #   graphical_abstract.svg        submission vector, text as paths
    #   graphical_abstract.png        submission raster, exactly 920x300 px
    #   graphical_abstract_hires.png  reading copy, 4x = 3680x1200 px
    # Why the reading copy exists - 920 x 300 px is the journal's size,
    # not a screen size. Placed 130 mm wide in a report or a README it is
    # only 180 dpi and the type blocks up (checked 2026-10-26). The same
    # drawing is re-rendered at a higher dpi for the places people read.
    made = []
    for name, dpi in (
        ("graphical_abstract.svg", GA_DPI),
        ("graphical_abstract.png", GA_DPI),
        ("graphical_abstract_hires.png", GA_DPI * GA_HIRES),
    ):
        with mpl.rc_context({"svg.fonttype": "path"}):
            # Floating-point truncation once produced 918 px. The
            # submission png is pasted onto white below to land exactly.
            fig, ax = _blank((GA_W / GA_DPI + 1e-6, GA_H / GA_DPI + 1e-6))
            fig.set_dpi(GA_DPI)
            fig.patch.set_facecolor("white")
            _ga_draw(ax, f, d_auroc, ratio, d_ece)
            out = FIG / name
            fig.savefig(out, dpi=dpi, bbox_inches=None, pad_inches=0, facecolor="white")
            plt.close(fig)
        made.append(out)

    png = FIG / "graphical_abstract.png"
    from PIL import Image

    im = Image.open(png).convert("RGB")
    if im.size != (GA_W, GA_H):
        canvas = Image.new("RGB", (GA_W, GA_H), "white")
        canvas.paste(im.crop((0, 0, min(im.width, GA_W), min(im.height, GA_H))), (0, 0))
        canvas.save(png, optimize=True)
        print("  size corrected: %dx%d -> %dx%d px" % (im.width, im.height, GA_W, GA_H))

    with open(png, "rb") as fh:
        hd = fh.read(33)
    w = int.from_bytes(hd[16:20], "big")
    h = int.from_bytes(hd[20:24], "big")
    assert (w, h) == (GA_W, GA_H), (w, h)
    for out in made:
        kb = os.path.getsize(out) / 1024.0
        # The 150 KB limit applies only to the two submitted copies.
        if "hires" not in out.name:
            assert kb <= 150, (out.name, kb)
        print("  saved %s/%s  %.0f KB" % (FIG.name, out.name, kb))
    print("     (submit the svg; use _hires.png in reports and the README)")


# ========================================================= submission figures
# One generator per figure in src/figs/. Each checks its own fonts, canvas
# width, line weights and label collisions and prints PASS or FAIL on its
# last line. They are run in order here and a FAIL stops the run.
STEMS = [
    "fig1_design",
    "fig2_collapse",
    "fig3_prevalence",
    "fig4_notshift",
    "fig5_remedies",
    "fig6_robustness",
    "figS_alpha",
    "figS_scatter",
    "figS_decision",
    "figS_atc",
    "figS_curation",
    "figS_removed",
]


def submission_figures():
    import subprocess
    import sys

    d = Path(__file__).resolve().parent / "figs"
    env = dict(os.environ)
    env["FIG_OUT"] = str(FIG)
    for stem in STEMS:
        r = subprocess.run(
            [sys.executable, str(d / (stem + ".py"))], capture_output=True, text=True, env=env
        )
        tail = r.stdout.strip().split("\n")[-1] if r.stdout.strip() else ""
        print("  %-16s %s" % (stem, tail))
        assert r.returncode == 0 and "PASS" in tail, "%s did not pass:\n%s\n%s" % (
            stem,
            r.stdout,
            r.stderr,
        )


def main():
    """With no argument everything is rebuilt. The submission figures read
    the result files only, so they can be run on their own:
        python3 src/make_figures.py submission"""
    import sys

    only = set(sys.argv[1:])
    print("building figures ...")
    if not only or "submission" in only:
        submission_figures()
    if not only or "supp" in only:
        fig_graphical_abstract()
    print("\ndone - see %s" % FIG)
    print("PDF is the vector copy for submission, PNG is 600 dpi for checking")


if __name__ == "__main__":
    main()
