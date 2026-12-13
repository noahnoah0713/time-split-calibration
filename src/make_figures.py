r"""
Build the figures for submission.

Layout
  - Submission figures are drawn at 170 mm, the J Cheminform full-page
    width. src/verify14.py re-measures every placed figure in the compiled
    document and checks the scale is 1.000.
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
    python src/make_figures.py              # the twelve figures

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
    print("\ndone - see %s" % FIG)
    print("PDF is the vector copy for submission, PNG is 600 dpi for checking")


if __name__ == "__main__":
    main()
