#!/bin/bash
# =====================================================================
# Full re-run - rebuilds every number in the paper from data/processed.
#
#   bash rerun_all.sh
#
# Note - this script **overwrites** the files in results/. To keep the values that went
#   into the paper, make a copy first:  cp -r results results_paper
#   A full run takes several hours because of the permutation and control repeats (mostly 200-2,000).
#   To see part of it quickly, run the script in question on its own, and pass --reps directly to the
#   scripts that take a repeat-count option (for example: python src/prevalence_control.py --reps 10).
#
# What the reproduction needs
#   - data/processed/*.csv  (included in the repository. The raw data in data/raw is not needed)
#   - the packages in requirements.txt
#   To process the raw data yourself, see 'Starting from the raw data' in the README.
#     Five scripts read data/raw - map_approval_year.py,
#     dictrank_pipeline.py, ev_years.py, check_years.py, check_labels.py.
#     map_approval_year.py and dictrank_pipeline.py are not called by this script
#     (they are the raw-data preprocessing stage). ev_years.py / check_years.py /
#     check_labels.py skip automatically when data/raw is absent - run_raw.
#     So results/year_evidence.csv and year_corrections.csv cannot be rebuilt without raw
#     and the copies included in the repository are used as they are (the evidence table of §16.1).
#
# 2026-10-19 full revision: the previous version ran only 26 scripts, so half of the paper's
#   results were not generated. Every script that builds a result the report or tables read is
#   now included, and a missing-file check runs automatically at the end.
# =====================================================================
set -u
# Piping through tee makes the pipeline's exit code tee's. Without pipefail,
# run()'s failure detection below and the final missing-file check **never work.**
set -o pipefail
cd "$(dirname "$0")"
LOG="results/rerun_all_log.txt"
mkdir -p results
start=$(date +%s)
# (The --quick flag in the previous version was never actually passed to any run, so it
#  behaved exactly like a full run. It was a false promise and was removed.)
if [ "${1:-}" != "" ]; then
  echo "this script takes no arguments: ${1}"
  echo "To reduce the repeat count, pass --reps directly to the individual script."
  exit 2
fi
: > "$LOG"

run () {
  local script="$1"; shift
  if [ ! -f "src/$script" ]; then
    echo "!!! src/$script missing - skipped" | tee -a "$LOG"; return 0
  fi
  echo "" | tee -a "$LOG"
  echo "=====================================================" | tee -a "$LOG"
  echo ">>> $script $*   started $(date '+%H:%M:%S')" | tee -a "$LOG"
  echo "=====================================================" | tee -a "$LOG"
  local t0=$(date +%s)
  if python "src/$script" "$@" 2>&1 | tee -a "$LOG"; then
    echo "<<< $script done ($(( $(date +%s) - t0 ))s)" | tee -a "$LOG"
  else
    echo "!!! $script failed - stopping" | tee -a "$LOG"; exit 1
  fi
}

# Raw-data comparison audits that only run with data/raw present. The repository has no raw,
# so when it is absent this is a skip rather than a failure. (The previous version stopped here with exit 1.)
run_raw () {
  if [ ! -d "data/raw" ]; then
    echo "" | tee -a "$LOG"
    echo ">>> $1 skipped - no data/raw (the raw-data comparison audits are an optional stage)" | tee -a "$LOG"
    return 0
  fi
  run "$@"
}

# ---------------------------------------------------------- 0 preprocessing filters
run apply_structure_filter.py
run apply_label_conflict_filter.py

# ---------------------------------------------------------- 1 main analysis
run temporal_split.py
run calibration.py
run baseline_cv.py
run brier_decomposition.py
run brier_decomposition_cutoff.py
run brier_decomposition_r3.py
run prevalence_control.py
run recalibration.py
run recalibration_sensitivity.py
run extra_calibrators.py     # four further calibrators (beta, Venn-ABERS, temperature, composite)
run prior_estimation.py
run conformal_prediction.py
run mondrian_conformal.py    # label-conditional conformal (limitation 5)
run prequential_retraining.py  # the deployment simulation that retrains every year
run retrain_interval.py      # retraining-interval dose-response (1, 2, 3, 5 years, fixed)
run prequential_delay.py     # label-delay sensitivity (limitation 25, 2026-10-22)
run censoring.py

# ---------------------------------------------------------- 2 robustness
run robustness.py
run grid_calibration.py
run seed_sensitivity.py
run split_seed_sensitivity.py
run ece_binning_sensitivity.py
run tiebreak_sensitivity.py
run stereo_sensitivity.py
run year_sensitivity.py
run calibration_confounders.py

# ---------------------------------------------------------- 3 distribution shift
run shift_quantification.py
# 2026-10-21: with no argument it falls back to 50 repeats. The paper's numbers came from a
#   200-repeat control, and the 10-20 full re-run overwrote them at 50, raising
#   the p bound from 0.0050 to 0.0196. It is stated explicitly.
run shift_matched_split.py --reps 200
run era_permutation.py
run matched_n_control.py
run reverse_split.py
run overlap_count.py
run disjoint_subset.py

# ---------------------------------------------------------- 4 mechanism and remedies (new)
run concept_shift.py
run prevalence_sweep.py
run recency_weighting.py
run applicability_domain.py
run trivial_baseline.py
run decision_curve.py
run class_weighting.py
run label_threshold.py
run ratio_intervals.py
run calibration_metrics.py   # binning-independent metrics (ICI, Spiegelhalter, bias-removed)
run hparam_sensitivity.py    # 54 hyperparameter combinations
run remedy_power.py          # the smallest detectable improvement behind the negative results
run grid_r3.py               # the headline ratio across the whole 32-cell grid
run horizon_ratio.py         # the ratio by prediction horizon (horizon effect against positive-rate effect)
run covariate_shift_weighting.py   # domain-classifier density-ratio weighting
# 2026-10-22: the coarse grid alone (six steps over 0.0-1.0) fails to match the shift AUC
#   in all six settings (difference 0.063-0.081). The numbers in §33 of the paper came from
#   a second search that re-ran the matching range finely, and that call was only run
#   by hand and was not in the reproduction path. It is spelled out in two lines.
run shift_matched_v2.py      # first pass: the coarse alpha grid (limitation 18)
run shift_matched_v2.py --alphas 0.29,0.31,0.33,0.46,0.48,0.5  # second pass: a fine search of the matching range
run useful_threshold_sweep.py  # sensitivity of the useful-improvement threshold (limitation 23)
run prior_estimation_v2.py   # nine quantification estimators (limitation 16)
run tiebreak_averaged.py     # the arbitrariness removed from the point estimates, mean of 50 repeats (limitation 12)

# ---------------------------------------------------------- 5 audits and tests
run check_determinism.py     # five determinism checks (single model, representation and metric definitions + within- and between-process reproduction)
run check_smiles.py
run_raw ev_years.py
run_raw check_years.py
run_raw check_labels.py
run check_atc.py
run atc_v_sensitivity.py
run atc_kegg.py
run subgroup_calibration.py  # the subgroups on a calibration metric (§14 is AUROC only)
run stats_analysis.py
run permutation_test.py
run multiple_comparison_correction.py
run fdr_all_tests.py         # every test outside a family folded in (limitation 19)

# ---------------------------------------------------------- 6 document generation
# verify10 leaves its cell count in a file and the report's front matter reads it, so
# the report is built twice. The first build is there to let verify10 run.
# 2026-10-22: this call used to sit after the second verify10 (line 78).
#   make_report **reads** precision_fix_20261020.csv and the script that builds
#   that file came after the report - run on a freshly fetched repository,
#   the report used the copy included in the repository and the regenerated values
#   only took effect on the next run. It is moved ahead of the report.
run record_precision_fix.py  # record of before and after the 2026-10-20 precision fix (compared against the backup)

run prefilter_share.py     # the analysis sets before each curation filter, side by side
run make_filter_lists.py   # the lists of compounds the curation filters removed (supplementary tables S13 and S15)
run make_report.py
run make_curation_chain.py    # exclusion-path tally -> results/curation_chain.csv
                              # (make_figures' Fig S2 reads this CSV)
run make_tables.py
run make_figures.py
run make_fig_floats.py        # figures.tex -> manuscript/floats/fig_*.tex

# ---------------------------------------------------------- 7 verification
run verify9.py
run verify10.py
run verify11.py
run make_report.py          # fold verify10's cell count into the front matter
run verify9.py              # re-verify after that
run verify10.py
run make_manuscript.py      # assemble the submission into one file (main.tex -> submission.tex)
run verify12.py             # compare the manuscript prose against the numbers
run verify13.py             # measure with pdflatex whether the tables fit the journal's text block
run verify14.py             # confirm the figures were drawn at the journal's text width
run verify_state.py --save

# ---------------------------------------------------------- 8 missing-file check
echo "" | tee -a "$LOG"
echo "=====================================================" | tee -a "$LOG"
echo ">>> missing-file check - are all the files the report and tables read present" | tee -a "$LOG"
echo "=====================================================" | tee -a "$LOG"
python - <<'PY' 2>&1 | tee -a "$LOG"
import io, os, re
need = set()
for f in ("src/make_report.py", "src/make_tables.py"):
    t = io.open(f, encoding="utf-8").read()
    need |= set(re.findall(r'cv\("([a-z0-9_]+\.csv)"\)', t))
    need |= set(re.findall(r'txt\("([a-z0-9_]+\.txt)"\)', t))
t = io.open("src/make_figures.py", encoding="utf-8").read()
need |= set(re.findall(r'RES / "([a-z0-9_]+\.csv)"', t))
miss = sorted(n for n in need if not os.path.exists(os.path.join("results", n)))
print("result files the report and tables read: %d" % len(need))
if miss:
    print("!!! %d missing:" % len(miss))
    for m in miss:
        print("   ", m)
    raise SystemExit(1)
print("none missing - reproduction complete")
PY
rc=${PIPESTATUS[0]}

echo "" | tee -a "$LOG"
echo "total elapsed $(( $(date +%s) - start ))s" | tee -a "$LOG"
[ $rc -ne 0 ] && echo "!!! files are missing. Check the list above." | tee -a "$LOG"
exit $rc
