"""
[supplementary 1] Murphy decomposition of the Brier score against the
prevalence-matched control (R3).

The problem:
  The "calibration share" of brier_decomposition.py is computed over the R1
  (plain random) control as
      share = d_reliability / (d_reliability + d_resolution)
  which leaves the uncertainty term out of the denominator. But
  uncertainty = obar(1-obar) is fixed by the held-out positive rate alone, and
  R1's positive rate differs greatly from the time split's. So uncertainty
  takes a share of the loss in Brier that is not small (about 35% for
  DICTrank).

The fix:
  The R3 control matches the positive rate on both sides, so its held-out rate
  equals the time split's and d_uncertainty = 0. Decomposing over R3 makes the
  two-way and three-way shares agree, and the argument over the denominator
  disappears.

This script decomposes over all three controls, R1, R2 and R3, and prints
  (A) two-way    rel/(rel+res)     <- the share as reported so far
  (B) three-way  rel/dBrier        <- uncertainty included
side by side.

Usage:
    python src/brier_decomposition_r3.py [--reps N]

Output:
    results/brier_decomposition_r3.csv
    results/brier_decomposition_r3_summary.txt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _shared as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
RES.mkdir(exist_ok=True)
N_REP_DEFAULT = 200  # as in prevalence_control.py
log = S.Log()

CONFIGS = [
    ("R1. random (standard)", False, False),
    ("R2. random + held-out rate matched", True, False),
    ("R3. random + train and held-out rates matched", True, True),
]


def run(name, path, n_rep):
    df = S.load(path)
    X = S.featurize(df["smiles"].tolist())
    y = df["y"].values
    tr, te = S.temporal_masks(df)
    n_test = int(te.sum())
    rate_t, rate_tr = float(y[te].mean()), float(y[tr].mean())

    log("=" * 74)
    log(f"{name}   train {tr.sum()} / held-out {n_test}")
    log(f"  time-split positive rate {rate_t:.4f}  training positive rate {rate_tr:.4f}")
    log("=" * 74)

    # ---------------------------------------------------- time split
    m = S.make_model().fit(X[tr], y[tr])
    p_t = m.predict_proba(X[te])[:, 1]
    yte = y[te]
    dt = S.decompose(yte, p_t)
    auc_t, ece_t = roc_auc_score(yte, p_t), S.ece(yte, p_t)
    log(f"\n[T] time split  AUROC {auc_t:.4f}  ECE {ece_t:.4f}")
    log(
        f"    reliability {dt['reliability']:.4f}  "
        f"resolution {dt['resolution']:.4f}  "
        f"uncertainty {dt['uncertainty']:.4f}  "
        f"Brier (approx) {dt['brier_approx']:.4f}"
    )

    rows = []
    for tag, match_test, match_train in CONFIGS:
        acc = {
            k: [] for k in ("reliability", "resolution", "uncertainty", "brier_approx", "obar", "N")
        }
        aucs, eces = [], []
        used = 0
        for i in range(n_rep):
            r = np.random.default_rng(S.SEED + i)
            idx = r.permutation(len(y))
            ti, ri = idx[:n_test], idx[n_test:]
            if match_test:
                ti = S.subsample_to_rate(y, ti, rate_t, r)
            if match_train:
                ri = S.subsample_to_rate(y, ri, rate_tr, r)
            if len(np.unique(y[ti])) < 2 or len(np.unique(y[ri])) < 2:
                continue
            mm = S.make_model().fit(X[ri], y[ri])
            pp = mm.predict_proba(X[ti])[:, 1]
            d = S.decompose(y[ti], pp)
            for k in acc:
                acc[k].append(d[k])
            aucs.append(roc_auc_score(y[ti], pp))
            eces.append(S.ece(y[ti], pp))
            used += 1

        mean = {k: float(np.mean(v)) for k, v in acc.items()}
        d_rel = dt["reliability"] - mean["reliability"]
        d_res = (
            mean["resolution"] - dt["resolution"]
        )  # loss of discrimination (positive means worse)
        d_unc = dt["uncertainty"] - mean["uncertainty"]
        d_bs = dt["brier_approx"] - mean["brier_approx"]

        share2 = 100 * d_rel / (d_rel + d_res) if (d_rel + d_res) else np.nan
        share3_rel = 100 * d_rel / d_bs if d_bs else np.nan
        share3_res = 100 * d_res / d_bs if d_bs else np.nan
        share3_unc = 100 * d_unc / d_bs if d_bs else np.nan

        log(
            f"\n[{tag}]  {used}/{n_rep} valid, mean held-out n={mean['N']:.0f}, "
            f"positive rate {mean['obar']:.4f}"
        )
        log(
            f"    random mean:  rel {mean['reliability']:.4f}  "
            f"res {mean['resolution']:.4f}  unc {mean['uncertainty']:.4f}  "
            f"Brier {mean['brier_approx']:.4f}"
        )
        log("    difference (time split - random):")
        log(f"      Δreliability  {d_rel:+.4f}")
        log(f"      dresolution   {d_res:+.4f}   (loss taken as positive)")
        log(f"      duncertainty  {d_unc:+.4f}   <-- has to be 0 under R3")
        log(f"      ΔBrier        {d_bs:+.4f}")
        log(
            f"    (A) two-way    calibration {share2:5.1f}%  discrimination {100-share2:5.1f}%"
            "      <- the share as reported so far"
        )
        log(
            f"    (B) three-way  calibration {share3_rel:5.1f}%  "
            f"discrimination {share3_res:5.1f}%  uncertainty {share3_unc:5.1f}%"
        )
        if abs(d_unc) < 5e-4:
            log(
                "    => duncertainty is about 0, so (A) and (B) agree. "
                "The choice of denominator does not change the conclusion."
            )
        else:
            log(
                f"    => duncertainty is not 0, so (A) is a share computed within only "
                f"{100-abs(share3_unc):.0f}% of dBrier."
            )

        rows.append(
            dict(
                dataset=name,
                baseline=tag,
                n_rep_valid=used,
                n_test_temporal=n_test,
                n_test_random=mean["N"],
                obar_temporal=dt["obar"],
                obar_random=mean["obar"],
                rel_temporal=dt["reliability"],
                res_temporal=dt["resolution"],
                unc_temporal=dt["uncertainty"],
                brier_temporal=dt["brier_approx"],
                rel_random=mean["reliability"],
                res_random=mean["resolution"],
                unc_random=mean["uncertainty"],
                brier_random=mean["brier_approx"],
                d_reliability=d_rel,
                d_resolution=d_res,
                d_uncertainty=d_unc,
                d_brier=d_bs,
                share2_reliability=share2,
                share3_reliability=share3_rel,
                share3_resolution=share3_res,
                share3_uncertainty=share3_unc,
                auroc_temporal=auc_t,
                ece_temporal=ece_t,
                auroc_random=float(np.mean(aucs)),
                ece_random=float(np.mean(eces)),
            )
        )
    log("")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=N_REP_DEFAULT)
    a = ap.parse_args()

    log("Murphy decomposition of the Brier score - by control (R1 / R2 / R3)")
    log(f"{a.reps} repeats, seed {S.SEED}, cut-off {S.CUTOFF}, {S.N_BINS} bins\n")

    out = []
    for nm, fn in S.DATASETS:
        p = PROC / fn
        if p.exists():
            out.append(run(nm, p, a.reps))
    if not out:
        log("no data")
        return
    df = pd.concat(out, ignore_index=True)
    df.to_csv(RES / "brier_decomposition_r3.csv", index=False)

    log("=" * 74)
    log("summary - what the choice of control does to the calibration share")
    log("=" * 74)
    log(
        f"{'dataset':10s} {'control':30s} {'dunc':>8s} "
        f"{'(A) two-way':>9s} {'(B) three-way':>9s}"
    )
    log("-" * 74)
    for _, r in df.iterrows():
        log(
            f"{r.dataset:10s} {r.baseline:30s} {r.d_uncertainty:+8.4f} "
            f"{r.share2_reliability:8.1f}% {r.share3_reliability:8.1f}%"
        )
    log("")
    log("Where the R3 row has dunc about 0 and (A) about (B), the share to report is the R3 value.")
    log(
        "That (A) and (B) differ so much under R1 is itself the argument for choosing the control carefully."
    )

    log.save(RES / "brier_decomposition_r3_summary.txt")
    print(f"\nsaved: {RES/'brier_decomposition_r3.csv'}")
    print(f"      {RES/'brier_decomposition_r3_summary.txt'}")


if __name__ == "__main__":
    main()
