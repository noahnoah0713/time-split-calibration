# AUROC survives, calibration fails

Time-split validation of models for drug-induced liver injury and cardiotoxicity.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23583593.svg)](https://doi.org/10.5281/zenodo.23583593)
[![checks](https://github.com/noahnoah0713/calibration-collapse-time-split/actions/workflows/checks.yml/badge.svg)](https://github.com/noahnoah0713/calibration-collapse-time-split/actions/workflows/checks.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](environment.yml)

Drug-induced liver injury (DILIrank) and cardiotoxicity (DICTrank) models lose
about 0.08 AUROC when the held-out set is defined by approval year rather than
at random. Their expected calibration error more than doubles, and with
prevalence held equal on both sides of the split it is still 1.37x and 1.21x
the matched control. This repository holds the analysis code and every
intermediate result behind that claim.

| | DILIrank | DICTrank |
|---|---|---|
| Compounds (training / held out) | 796 (640 / 156) | 919 (652 / 267) |
| AUROC, time split vs random | −0.088 | −0.077 |
| Calibration error, ratio to a size-matched random split | **×3.35** | **×2.08** |
| …after matching the positive rate on both sides | **×1.37** | **×1.21** |
| Share of the Brier increase that is calibration, not discrimination | 86.1% | 82.5% |
| Conformal coverage at a nominal 90% | 73.7% | 82.4% |
| Calibration error recovered by refitting with recalibration | −0.165 | −0.176 |

This table is the only place here where values are typed by hand; they come
from `permutation_test.csv`, `prevalence_control.csv`,
`brier_decomposition.csv`, `conformal_prediction.csv` and
`prequential_retraining_delta.csv` under `results/`. Everywhere else — the
report, the tables and the figures — scripts read the numbers from those
files.

---

## Running it

```bash
pip install -r requirements.txt
bash rerun_all.sh
```

| Output | Where |
|---|---|
| Results report, with all numbers and tables | `RESULTS_REPORT.md` |
| LaTeX tables for the manuscript | `manuscript/tables_main.tex`, `tables_supp.tex` (the run creates the folder) |
| Figures, vector and raster | `figures/` |
| Every intermediate result | `results/` |

`rerun_all.sh` makes 89 calls to 83 scripts. The report and the two
document-side verifiers run twice, because the second pass picks up a cell
count the first produces. If a script fails the run stops there rather than
carrying on with stale inputs.

The run **overwrites** `results/`, so copy it first to keep the values a
particular version produced. It takes several hours: most permutation tests
and control arms repeat 200 to 2,000 times. To look at one analysis quickly,
run its script directly and lower the repetition count — 23 of them take
`--reps`, as in `python src/prevalence_control.py --reps 10`.

---

## Data

| Source | Origin | In this repository |
|---|---|---|
| DILIrank | FDA Liver Toxicity Knowledge Base (LTKB) | processed set only |
| DICTrank | FDA Drug-Induced Cardiotoxicity Rank | processed set only |
| Approval years | Drugs@FDA bulk files (Products / Submissions / Applications) | not included, 42 MB |
| ATC classes | KEGG DRUG–ATC linkage | mapping result only |

The three FDA sources are public releases; the KEGG mapping is a cached
lookup and is subject to KEGG's own terms. What ships here is the processed
analysis set, not the raw downloads.

`data/processed/` is all you need. Five of the 96 scripts in `src/` read raw
files: `map_approval_year.py` and `dictrank_pipeline.py` build the processed
data, and `ev_years.py`, `check_years.py` and `check_labels.py` audit it
against the raw source. One consequence is that `year_evidence.csv`,
`year_corrections.csv` and `year_match_types.csv` cannot be rebuilt without
the raw files; all three are committed and the report reads those copies.

| File | Contents |
|---|---|
| `dilirank2_with_year.csv` | DILIrank analysis set, with approval year, SMILES and InChIKey14 |
| `dictrank_processed.csv` | DICTrank analysis set |
| `*_prefilter.csv` | state before the structure filter, used by the sensitivity analyses |
| `*_preconflict.csv` | state before the label-conflict filter |
| `kegg_atc_map.csv` | ATC class assignments |
| `smiles_failed.csv`, `year_unmatched.csv` | records of what did not match |

### Starting from the raw files

Download the Drugs@FDA bulk files and the two dataset spreadsheets into
`data/raw/`, then:

```bash
python src/fetch_smiles.py          # SMILES from PubChem (needs network)
python src/map_approval_year.py     # approval years from Drugs@FDA
python src/dictrank_pipeline.py     # DICTrank: spreadsheet, years and ATC
python src/apply_structure_filter.py
python src/apply_label_conflict_filter.py
bash rerun_all.sh
```

Both filters back the originals up as `*_prefilter.csv` and `*_preconflict.csv`
on first use and never overwrite an existing backup, so repeated runs keep the
pre-filter data the sensitivity analyses depend on.

---

## Verification

No value in the report is transcribed. `make_report.py` and `make_tables.py`
read every number out of `results/` and format it; five scripts then check the
result from both directions.

- `verify9.py` traces every number in the report back to the file it came from,
  and re-runs the generator to confirm the document on disk is its output.
- `verify10.py` goes the other way, building the expected strings from
  `results/` and looking for them in the document, cell by cell.
- `verify11.py` checks that the 32-cell model × representation grid agrees
  between the two scripts that compute it.
- `verify12.py` does the same for the manuscript prose, and skips itself when
  the manuscript is absent, as it is here.
- `verify_state.py` records hashes of the data, the code and the results, so
  drift between them is visible.

`tests/` compares the shared metric functions against arithmetic done by hand
— 54 unit tests in four files, run with `python -m unittest discover -s tests`.
`ece` is defined seven times across the analysis scripts, so each copy is
measured against the hand-computed value separately rather than against the
others. Every test was written by breaking the function it watches and
confirming the suite turns red.

Randomness is seeded through `numpy.random.default_rng`; LightGBM's thread
dependence is disabled and RandomForest accumulates on a single thread, so
repeated runs reproduce bit for bit (`src/_shared.py`).
`.github/workflows/checks.yml` runs the linters, the unit tests and the
document verifiers on every push.

What this does not cover: whether the rules are the right ones — the choice of
control arm, estimator and test — which no script here can settle; the
analysis-specific maths, where the bootstrap intervals, recalibrators,
conformal coverage and multiplicity correction are checked only by agreeing
with each other and by the end-to-end re-run.

Figures are audited separately. Each generator in `src/figs/` refuses to write
a file it cannot certify, and `src/figs/verify_fig1.py` to `verify_fig6.py`
re-read the generator source to check every drawn number against the result
file it came from, with `verify_figset.py` covering the set. They are run by
hand rather than from `rerun_all.sh`.

---

## Layout

```
src/              96 analysis and verification scripts, plus src/figs/ (20 figure modules)
tests/            unit tests for the shared metric functions
data/processed/   processed data the analyses read
results/          every intermediate and final result: 103 CSV, 70 TXT, 2 JSON
figures/          figures for the manuscript, PDF and 600 dpi PNG
```

The CSV files are the machine-readable record; the TXT files are per-analysis
summaries a reader can skim without running anything, together with
permutation null distributions kept so the tests need not be repeated and
audit records for SMILES, approval years, labels and ATC assignments. The
resume caches the permutation scripts write are not included, so a fresh clone
recomputes those null distributions.

### Scripts `rerun_all.sh` does not call

| Script | Why |
|---|---|
| `_shared.py` | common module: loading, featurisation, models, metrics |
| `fetch_smiles.py`, `fetch_smiles_fix.py` | need the PubChem API |
| `map_approval_year.py`, `dictrank_pipeline.py` | need `data/raw/` |
| `record_env.py` | re-running it would overwrite the recorded environment |
| `ev_years.py` | needs `data/raw/drugsfda/`; builds the evidence behind the seven approval-year candidates |
| `atc_analysis.py`, `baseline.py` | superseded by `atc_kegg.py` and `temporal_split.py` + `baseline_cv.py`, kept because other scripts document their behaviour against them and they produced files under `data/processed/` |
| `verify_refs.py` | checks the bibliography, which lives with the manuscript |
| `figs/verify_fig*.py` | per-figure audits, run by hand |
| `diff_ladder.py`, `diff_results.py` | diagnostics kept from tracking down earlier defects |

Everything the report depends on is inside `rerun_all.sh`.

---

## Environment

Python 3.11.14 on macOS 14.3.1 (arm64), conda environment `pharmml`. The full
package list is in `results/environment.json` and `results/environment.txt`;
`requirements.txt` notes which packages need conda rather than pip.

## Citing

This repository is archived on Zenodo. `10.5281/zenodo.23583593` is the
concept DOI, which always resolves to the newest release and is the one in the
badge above. To cite the exact version an analysis was run with, use that
release's own DOI, shown on its Zenodo record.

`CITATION.cff` holds the same details in the machine-readable form that
GitHub's "Cite this repository" button reads. Bibliographic details for the
paper will be added once it is published.

## Licence

Code in `src/` and `rerun_all.sh` is MIT; see `LICENSE`.

The data follow their original terms. DILIrank and DICTrank are public
releases from the FDA/NCTR, and the ATC classification comes from the WHO
Collaborating Centre for Drug Statistics Methodology. Check each source before
redistributing.
