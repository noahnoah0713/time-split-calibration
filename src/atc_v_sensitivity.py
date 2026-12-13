"""
Sensitivity analysis: removing diagnostic, contrast and radiopharmaceutical
agents (ATC V).

Why a sensitivity analysis rather than the main analysis
--------------------------------------------------------
The toxicity of the ATC V classes (contrast agents, radiodiagnostics,
antidotes) comes from a metal, a radionuclide or osmolality rather than from
an organic skeleton. The premise that an ECFP4 fingerprint predicts hepato-
or cardiotoxicity does not hold for them, so removing them from the outset
would have been a perfectly defensible exclusion criterion.

The problem is that the issue was noticed after the results were seen.
Changing the dataset definition of the main analysis now would look like
choosing the sample after looking at the numbers. So the main analysis is
left alone and this reports only whether the conclusion survives without
these classes, the same treatment as the year sensitivity
(year_sensitivity.py).

Using it in the text
--------------------
  - The reported figures are for the whole set, ATC V included.
  - This table belongs in the robustness subsection of Results or in the
    supplement, with Limitations stating that diagnostic and contrast agents
    are present.

Usage
-----
    python src/atc_v_sensitivity.py

Depends on
----------
    results/atc_audit.csv   (written by src/check_atc.py)
    src/brier_decomposition.py

Output
------
    results/atc_v_sensitivity.csv
    results/atc_v_sensitivity_summary.txt
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
from sklearn.metrics import brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from brier_decomposition import (  # noqa: E402
    CUTOFF,
    N_REPEATS,
    SEED,
    bin_table,
    murphy_decomposition,
    shares,
)
from year_sensitivity import ece, load, random_baseline, temporal_fit  # noqa: E402

PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

DATASETS = [
    ("DILIrank", PROC / "dilirank2_with_year.csv"),
    ("DICTrank", PROC / "dictrank_processed.csv"),
]

log_lines = []


def log(m=""):
    print(m, flush=True)
    log_lines.append(str(m))


def evaluate(df, base):
    y_t, p_t, n_tr, n_te = temporal_fit(df)
    d = murphy_decomposition(bin_table(y_t, p_t))
    pct_rel, pct_res, _, _ = shares(base[0], base[1], d["reliability"], d["resolution"])
    e = ece(y_t, p_t)
    return {
        "n": len(df),
        "n_train": n_tr,
        "n_test": n_te,
        "pos_rate_test": float(y_t.mean()),
        "AUROC": float(roc_auc_score(y_t, p_t)),
        "Brier": float(brier_score_loss(y_t, p_t)),
        "ECE": float(e),
        "ECE_random_mean": base[2],
        "ece_ratio": float(e / base[2]) if base[2] else np.nan,
        "reliability": d["reliability"],
        "resolution": d["resolution"],
        "pct_from_reliability": pct_rel,
        "pct_from_resolution": pct_res,
    }


def main():
    apath = RES / "atc_audit.csv"
    if not apath.exists():
        raise SystemExit(f"[stop] {apath} does not exist. " f"Run python src/check_atc.py first.")
    audit = pd.read_csv(apath)

    log("=" * 74)
    log("Sensitivity to removing ATC V (diagnostic, contrast, radiopharmaceutical)")
    log("=" * 74)
    log(f"cut-off {CUTOFF} | random baseline averaged over {N_REPEATS} | seed {SEED}")
    log()

    rows = []
    for name, path in DATASETS:
        if not path.exists():
            log(f"[skipped] {name}: {path} missing")
            continue

        df0 = load(path)
        v = set(audit[(audit.dataset == name) & (audit.atc1 == "V")]["compound"].astype(str))
        m = df0["CompoundName"].astype(str).isin(v)
        df1 = df0[~m].reset_index(drop=True)

        log("-" * 74)
        log(f"{name}  n={len(df0)}  ->  {len(df1)} without V  " f"({int(m.sum())} removed)")
        log("-" * 74)
        if m.any():
            ex = df0[m]
            held = int((ex["approval_year"] >= CUTOFF).sum())
            log(f"  removed: {len(ex)-held} from train, {held} from held-out")
            log("  " + ", ".join(ex["CompoundName"].astype(str).head(25)))
        log()

        n0 = int((df0["approval_year"].values >= CUTOFF).sum())
        log(f"  computing the random baseline (whole set, {N_REPEATS}) ...")
        b0 = random_baseline(df0, n0)
        n1 = int((df1["approval_year"].values >= CUTOFF).sum())
        log(f"  computing the random baseline (V removed, {N_REPEATS}) ...")
        b1 = random_baseline(df1, n1)

        for label, d, b in [("all (main analysis)", df0, b0), ("ATC V removed", df1, b1)]:
            r = evaluate(d, b)
            r.update(dataset=name, scenario=label)
            rows.append(r)
            log(
                f"\n  {label:14s} n={r['n']:4d} held-out {r['n_test']:3d} "
                f"positive {r['pos_rate_test']:.1%}"
            )
            log(
                f"  {'':14s} AUROC {r['AUROC']:.4f} | ECE {r['ECE']:.4f} "
                f"(random {r['ECE_random_mean']:.4f}, ratio {r['ece_ratio']:.2f})"
            )
            log(
                f"  {'':14s} calibration share {r['pct_from_reliability']:.1f}% "
                f"(discrimination {r['pct_from_resolution']:.1f}%)"
            )
        log()

    if not rows:
        raise SystemExit("[stop] no scenario was evaluated.")

    out = pd.DataFrame(rows)[
        [
            "dataset",
            "scenario",
            "n",
            "n_train",
            "n_test",
            "pos_rate_test",
            "AUROC",
            "Brier",
            "ECE",
            "ECE_random_mean",
            "ece_ratio",
            "reliability",
            "resolution",
            "pct_from_reliability",
            "pct_from_resolution",
        ]
    ]
    out.to_csv(RES / "atc_v_sensitivity.csv", index=False)

    log("=" * 74)
    log("verdict")
    log("=" * 74)
    ok = True
    for name in out.dataset.unique():
        g = out[out.dataset == name].set_index("scenario")
        b, s = g.loc["all (main analysis)"], g.loc["ATC V removed"]
        log(f"\n  {name}")
        log(
            f"    ECE ratio          {b['ece_ratio']:.2f} -> {s['ece_ratio']:.2f} "
            f"({s['ece_ratio']-b['ece_ratio']:+.2f})"
        )
        log(
            f"    calibration share  {b['pct_from_reliability']:.1f}% -> "
            f"{s['pct_from_reliability']:.1f}% "
            f"({s['pct_from_reliability']-b['pct_from_reliability']:+.1f}pp)"
        )
        log(f"    AUROC         {b['AUROC']:.4f} -> {s['AUROC']:.4f}")
        if not (s["ece_ratio"] > 1 and s["pct_from_reliability"] > 50):
            ok = False
    log()
    if ok:
        log(
            "  => removing the diagnostic and contrast agents keeps both (ECE ratio > 1, calibration share > 50%)."
        )
        log("     The calibration collapse is not an artefact of these classes.")
    else:
        log("  => the conclusion does not hold in every dataset. Say so in the text.")
    log()
    log("Note: the reported figures are the 'all' rows. This table is the robustness evidence.")

    (RES / "atc_v_sensitivity_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nsaved: {RES/'atc_v_sensitivity.csv'}")
    log(f"      {RES/'atc_v_sensitivity_summary.txt'}")


if __name__ == "__main__":
    main()
