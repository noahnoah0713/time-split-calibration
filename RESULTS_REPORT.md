# AUROC survives, calibration fails - experimental results report (for the paper)

**Subject** DILIrank 2.0 (drug-induced liver injury) · DICTrank (drug-induced cardiotoxicity)  
**Written** 2026-10-02 · **notation corrected** 2026-10-04 (no numbers changed - 9 denominator, label and missing-explanation items) · it holds only the experiments that go into the paper. The correction history, the reproduction steps and the verifier descriptions are left out.  
**How it is built** `src/make_report.py` reads the numbers straight out of the result files in `results/` and builds this document. There is no step in which a person copies a number.  
**Verification** `verify9` (document -> results tracing, 0 unaccounted) · `verify10` (results -> document, 856 cells) · `verify11` (32 grid cells agree), 0 failures in all. `verify_state` confirms the data and code fingerprints agree as well.

---

## 1. Key results

A model that looks sound when evaluated on a random split, with the same data split by approval year, **loses a little discrimination and has its probability calibration collapse.** It appears in the same direction in both datasets.

| # | Quantity | DILIrank 2.0 | DICTrank | Source |
|---|---|---|---|---|
| 1 | analysis set n (train / held out) | 796 (640 / 156) | 919 (652 / 267) | §2 |
| 2 | AUROC, random 5-fold CV → time split | 0.7284 → **0.6476** | 0.6992 → **0.6198** | §4 |
| 3 | AUROC change (against a 1,000-permutation null) | +0.0876 (p = 0.0070) | +0.0768 (p = 0.0050) | §5 |
| 4 | ECE, random → time split | 0.1207 → **0.4384** | 0.1259 → **0.2702** | §6 |
| 5 | ECE ratio (size-matched control R1, 200 repeats) | **3.35** | **2.08** | §8 |
| 6 | ECE ratio (prevalence fully controlled on both sides, R3) | **1.37** (p = 0.0050) | **1.21** (p = 0.0348) | §8 |
| 7 | calibration slope, random → time split (1 is ideal) | 0.5342 → **0.2700** | 0.4326 → **0.2223** | §6 |
| 8 | calibration's share of the Brier deterioration (main analysis) | **86.1%** | **82.5%** | §7 |
| 9 | the same share, after controlling prevalence on both sides (R3) | **80.6%** | **53.6%** | §7.1 |
| 10 | ECE recovered by recalibration inside the training set (calibration-set fraction 0.15-0.40) | 1.27-20.03% | 34.99-54.40% | §10.1 |
| 11 | conformal, measured coverage at a 90% target | 0.7372 | 0.8240 | §11 |
| 12 | AUC for telling "approved after 2010" from structure alone (2,000 permutations) | **0.6835** (p = 0.0005) | **0.7917** (p = 0.0005) | §13.1 |
| 13 | **reverse** time-split ECE ratio (R1 size matched, 200 repeats) | **2.44** (p = 0.0050) | **1.30** (p = 0.0100) | §12.2 |
| 14 | largest ECE ratio of a split that saturates the shift along an axis other than time | 1.40 | 1.34 | §13.5 |
| 15 | ECE recovered by a prior estimated without **held-out** labels (best) | 5.6% | 0.0% | §10.2 |
| 16 | time-split Brier, model against a constant (the training positive rate) - BSS | **-0.2809** | **-0.1676** | §25 |
| 17 | 95% confidence interval of the R3 ECE ratio (numerator and denominator varying) | **1.37 [1.17, 1.63]** | **1.21 [1.02, 1.52]** | §26 |
| 18 | the same R3 ratio, after removing the ECE bias | **1.66** | **1.35** | §27 |
| 19 | R3 ratio after choosing the hyperparameters inside the training set | **1.31** (fixed 1.35) | **1.22** (fixed 1.23) | §28 |
| 20 | smallest detectable ECE improvement (against the gap to be closed) | 13.9%-18.4% | 24.7%-43.8% | §29 |
| 21 | ECE after density-ratio weighting by a domain classifier (against no weighting) | 0.4557 (+0.0173) | 0.2870 (+0.0168) | §30 |
| 22 | model x representation cells whose R3 ratio exceeds 1 | **16/16** | **16/16** | §31 |
| 23 | approval-year windows whose R3 ratio exceeds 1 | **3/3** | **3/3** | §32 |
| 24 | time-split ECE ratio against a shift-matched non-temporal split (3 axes) | 1.14-1.56 | 0.96-1.35 | §33 |
| 25 | negative-class coverage after a class-conditional guarantee (Mondrian conformal), 90% target | **0.8426** | 0.8641 | §11.1 |
| 26 | ECE after retraining and recalibrating every year (against the fixed model) | **0.2836** (-0.1548) | **0.0960** (-0.1741) | §34 |
| 27 | how many times that ECE is the matched exchangeable baseline | 1.21 | 0.83 | §34 |

**Read row 16 with particular care.** On the time split the probabilities the model gives are worse in Brier than a "constant that simply repeats the training positive rate". On the same split AUROC is 0.6476 / 0.6198, above 0.5. **The ranking is usable and the probabilities are not** (§25). Splitting the same data at random, the same model beats the constant (BSS +0.0868 / +0.0272) - the only thing that changed is the splitting axis.

**In one sentence** - what collapses under the time split is the ability to get the size of a probability right (calibration) rather than the ability to rank (discrimination), and that collapse is **not explained by the difference in held-out positive rate alone.** Writing "the cause is not the positive rate but distribution shift" overstates it in two places - prevalence control does remove 61.8% / 66.1% of the excess (§8), and distribution shift is confirmed to exist but its **size** does not explain the **size** of the calibration collapse (§13.3).

**Three things to read with care.**

1. DICTrank's calibration share falls to 53.6% once prevalence is fully controlled on both sides (§7.1). The phrase "calibration dominates" can be used of DILIrank only.
2. The ECE ratio takes a different value with a different denominator (the control design). Every citation of a ratio has to state which control it is against (§8, §9.1).
3. The era classifier (§13.1) measures the **existence and size** of distribution shift, but does not show that that shift **caused** the calibration collapse. ECE by similarity band does not follow similarity (§13.3).

---

## 2. Data and preprocessing

### 2.1 Sources and labels

| Item | DILIrank 2.0 | DICTrank |
|---|---|---|
| endpoint | drug-induced liver injury | drug-induced cardiotoxicity |
| source | FDA DILIrank 2.0 dataset | DICTrank dataset (Qu et al.) |
| raw rows | 1,336 (distinct keys) | 1,318 (1,292 distinct keys, 26 duplicate-name rows folded) |
| risk column | `concern` (no / less / most / ambiguous) | `concern` (no / less / most / ambiguous) |
| positive defined as | most + less | most + less |
| negative defined as | no | no |
| excluded | ambiguous | ambiguous |
| result of applying the rule (by raw **row**) | 568 positive / 414 negative / 354 excluded | 868 positive / 343 negative / 107 excluded |

**Adding the row-based counts above to the distinct-key counts of §2.2 does not reconcile.** For DICTrank 868 + 343 = 1,211 is the raw 1,318 rows less the 107 ambiguous rows, while §2.2's 1,185 is the 1,292 distinct keys, after folding the 26 duplicate-name rows, less 107. The difference of 26 between the two is that folding. DILIrank has no duplicates to fold, so 568 + 414 = 982 matches §2.2 as it stands.

Taking `most` and `less` together as positive follows the convention of earlier work in this field, and that choice itself has to be justified in Methods. Whether the label binarisation ran as the stated rule says was checked row by row against the raw data, with 0 disagreements.

### 2.2 The exclusion path to the analysis set

| Stage | DILIrank | DICTrank |
|---|---|---|
| distinct keys | 1,336 | 1,292 |
| - ambiguous excluded | -354 | -107 |
| = eligible for binarisation | 982 | 1,185 |
| - no SMILES · no approval-year match · duplicate structure removed · carbon-free compound · label conflict | -186 | -266 |
| **= analysis set** | **796** | **919** |

The exclusion rules were fixed before the results were seen, and each stage's exclusion list is kept as a result file. Salts and hydrates drop out **at the SMILES standardisation stage**, and duplicate structures were then judged on the first 14 characters of the InChIKey (the skeleton key). So what the 14-character key additionally merges is **stereoisomers**. A group whose labels disagreed in that merging was not resolved either way but excluded entirely - a rule applied without looking at the results. That the conclusions hold when stereoisomers are separated by the full 27-character key was confirmed in §16.3.

### 2.3 The time split

Approval year 2010 was taken as the cutoff, with everything before it the training set and everything after it the held-out set. The approval year comes from the first approval date per ingredient in Drugs@FDA.

| | DILIrank | DICTrank |
|---|---|---|
| training n | 640 | 652 |
| held-out n | 156 | 267 |
| training positive rate | 0.6547 | 0.7699 |
| held-out positive rate | 0.3077 | 0.6142 |
| held-out positive / negative | 48 / 108 | 164 / 103 |

**The training and held-out positive rates differ substantially** - DILIrank falls from 0.6547 to 0.3077 and DICTrank from 0.7699 to 0.6142. That difference alone could break the calibration, so §8 separates it out with a prevalence-matched control.

## 3. Model and computing environment

The main model is XGBoost on an ECFP4 fingerprint (radius 2, 2048 bits) with six RDKit descriptors appended (MolWt, MolLogP, TPSA, NumHDonors, NumHAcceptors, NumRotatableBonds). Whether the result holds under a different model or representation was checked in §9.1 over 16 combinations per dataset, 32 cells across the two datasets.

| Item | Value |
|---|---|
| Python | 3.11.14 |
| platform | macOS-14.3.1-arm64-arm-64bit |
| RDKit | 2026.03.5 |
| XGBoost | 3.2.0 |
| scikit-learn | 1.9.0 |
| NumPy | 2.4.6 |
| pandas | 3.0.5 |
| SciPy | 1.17.1 |
| statsmodels | 0.15.0 |
| LightGBM | 4.7.0 |
| random seed | 42 (shared by the model, the split and the bootstrap) |
| environment recorded at | 2026-12-12T08:06:05+00:00 |

Seed dependence was checked in §9.3 over 10 model seeds and 10 split-assignment seeds.

### 3.1 Does the same input give the same numbers - determinism and a single metric definition

Every number in this report is read from the result files by the generator. So whether the result files **reproduce the same values on a re-run** is the premise of every number. `check_determinism.py` checks that and records the numbers in `results/determinism.csv`·`determinism_cross_process.csv`·`metric_duplicates.csv`.

| Scope | Cells | Largest prediction difference | Largest ECE difference | Same within the reported precision |
|---|---|---|---|---|
| within one process | 12 | 0.0e+00 | 0.0e+00 | 12/12 |
| between processes (thread pinning released) | 12 | 0.0e+00 | 0.0e+00 | 12/12 |

The largest difference is 0 for the predictions and for ECE - not merely the same within the reported precision but **the same bit for bit.** It is also the same recomputed in a separate process with the thread pinning released. The arms are the 12 cells of §10's recalibration ladder run on both datasets (A · A' · B · C · D · E).

**The same metric is duplicated across several files.** If the duplicated definitions give different values, the same quantity is written differently from section to section, and that disagreement is not caught by a verification that asks 'is this number in the document accounted for'. Each definition is lifted out of its file, run on the same input and matched bit for bit. For the prevalence-matching function (`subsample_to_rate`) it is not the value but the **selected row numbers** that are matched - because if those part, what differs is not the metric but the composition of the control itself.

| Metric | Definitions | Same as the reference |
|---|---|---|
| `ece` | 7 | 7 |
| `calib_slope` | 3 | 3 |
| `bin_table` | 3 | 3 |
| `murphy_decomposition` | 3 | 3 |
| `subsample_to_rate` | 2 | 2 |
| `ece_mce (alias: ece)` | 1 | 1 |
| `calib_slope_intercept (alias: calib_slope)` | 1 | 1 |

All agree. This check did catch a defect - the functions using the logit were not casting XGBoost's float32 predictions, so **the same quantity had a different precision depending on where it was computed.** Seven places were fixed on 2026-10-20 and an eighth on 10-21. Why the eighth was missed, and what was done about it, is in §10.5.

---

## 4. Comparison of splitting strategies

The same data and the same model were evaluated three ways: random 5-fold CV, Bemis-Murcko scaffold 5-fold CV, and the approval-year time split.

| Dataset | Split | AUROC | ECE |
|---|---|---|---|
| DILIrank | random 5-fold CV | 0.7284 ± 0.0223 | 0.1358 ± 0.0124 |
| DILIrank | scaffold 5-fold CV | 0.7306 ± 0.0183 | 0.1299 ± 0.0289 |
| DILIrank | **time split** | **0.6476** [0.5548–0.7360] | **0.4384** |
| DICTrank | random 5-fold CV | 0.6992 ± 0.0234 | 0.1292 ± 0.0220 |
| DICTrank | scaffold 5-fold CV | 0.6775 ± 0.0355 | 0.1362 ± 0.0297 |
| DICTrank | **time split** | **0.6198** [0.5525–0.6880] | **0.2702** |

Distinct scaffolds number 542 for DILIrank (455 appearing once) and 638 for DICTrank (545 appearing once).

**Two things to note.**

1. **A scaffold split does not stand in for a time split.** The scaffold CV AUROC is almost the same as the random CV one (DILIrank +0.0022, DICTrank -0.0217), and even its direction is opposite between the datasets. The ECE also stays at the random CV level. So preventing structural overlap alone does not show the problem the time split reveals.
2. **The difference is far larger in ECE than in AUROC.** The time-split ECE is 3.38 times the scaffold CV one (DILIrank) and 1.98 times (DICTrank). Reporting AUROC alone hides this gap.

> Always state the denominator when citing a ratio. The 3.38 above is against the **scaffold CV 5-fold ECE**, while the 3.35 in row 5 of §1 is against a **size-matched random control over 200 repeats**. The numerator (the time-split ECE 0.4384) is the same.

---

## 5. The loss of discrimination and its significance

To confirm that the time-split AUROC is not low by chance, **random splits of the same size** were built 1,000 times for a null distribution. The training and held-out sizes are kept and only the membership is randomised.

| Dataset | Time-split AUROC | Null mean (SD) | Null 2.5-97.5% | AUROC change | At or below the observed value | p |
|---|---|---|---|---|---|---|
| DILIrank | **0.6476** | 0.7351 (0.0355) | 0.6626–0.8056 | **+0.0876** | 6/1000 | **0.0070** |
| DICTrank | **0.6198** | 0.6966 (0.0286) | 0.6362–0.7517 | **+0.0768** | 4/1000 | **0.0050** |

p is the Phipson-Smyth bias-corrected estimator `(1 + r) / (1 + N)`. The plain ratio `r/N` gives p = 0 when there are 0 exceeding cases, which is the impossible claim that "the null probability is exactly 0". The estimator's lower bound is set by the number of permutations - at 1,000 it is `1/1001 = 0.0010`. **So it must not be written as `p < 0.001` or `p = 0`.**

The 95% confidence interval of AUROC from 2,000 held-out bootstrap draws is [0.5548–0.7360] for DILIrank and [0.5525–0.6880] for DICTrank. **Both intervals are above 0.5** - discrimination has shrunk, not disappeared. It is, however, **not true to write that "neither interval contains the random CV mean"** - DILIrank's upper bound 0.7360 is above the random 5-fold CV mean 0.7284 and so contains it. DICTrank's upper bound 0.6880 does not contain its mean 0.6992. So a bootstrap interval taken from one held-out set cannot establish DILIrank's gap on its own, and the evidence for the gap's significance is the permutation test above (p = 0.0070 / 0.0050).

> `baseline_cv`'s random 5-fold CV AUROC (§4) and the mean of the permutation test's null distribution are different quantities. Use the CV value in tables and figures and the permutation value in significance statements, and state the distinction in Methods.

**Whether the loss of discrimination is a product of the positive-rate difference was also looked at separately (DILIrank only).** Resampling the held-out set **back up to the training positive rate (0.6547)** leaves n at 73 and AUROC at 0.6324. A positive-rate-matched random split of the same size gives 0.7419. So the discrimination gap remains even with the held-out positive rate made equal to the training one. **This control was computed on DILIrank alone, its n of 73 is small and no confidence interval is attached, so it is used as supporting evidence only** - the main evidence for the loss of discrimination is the permutation test above.

---

## 6. Calibration collapse

The random split (with its held-out size matched to the time split) and the time split are put side by side on the same metrics.

| Metric | DILIrank random | DILIrank time split | DICTrank random | DICTrank time split | Good direction |
|---|---|---|---|---|---|
| AUROC | 0.7419 | **0.6476** | 0.7080 | **0.6198** | higher is better |
| Brier | 0.2112 | **0.4271** | 0.1945 | **0.3050** | lower is better |
| ECE | 0.1207 | **0.4384** | 0.1259 | **0.2702** | lower is better |
| MCE | 0.2945 | **0.6223** | 0.4714 | **0.5932** | lower is better |
| calibration slope | 0.5342 | **0.2700** | 0.4326 | **0.2223** | closer to 1 is better |
| calibration intercept | 0.0526 | **-1.3130** | 0.3264 | **-0.0849** | closer to 0 is better |
| BalAcc @0.5 | 0.6692 | **0.5567** | 0.6017 | **0.5186** | higher is better |
| MCC @0.5 | 0.3506 | **0.1255** | 0.2397 | **0.0622** | higher is better |

**The probabilities lean one way.** On the time split the mean predicted probability is far above the actual positive rate.

| Dataset | Split | Actual positive rate | Mean predicted probability | Lean |
|---|---|---|---|---|
| DILIrank | random | 0.5792 | 0.6010 | +0.0218 |
| DILIrank | time split | 0.3077 | 0.7321 | +0.4244 |
| DICTrank | random | 0.7283 | 0.7683 | +0.0400 |
| DICTrank | time split | 0.6142 | 0.8453 | +0.2310 |

The model gives high probabilities even on a held-out set whose positive rate has fallen. **It is not accurate, though, to write that it "carries the training positive rate straight over"** - the mean predicted probability (0.7321 / 0.8453) is in fact 0.6547 / 0.7699 higher than the training positive rate (0.0774 / 0.0753). As a result the calibration slope falls to 0.2700 (DILIrank) / 0.2223 (DICTrank) - 1 being ideal, this means the predicted probabilities vary far more widely than the actual risk does.

**Moving the threshold brings some of it back.**

| Dataset | Optimal threshold (Youden J) | BalAcc 0.5 -> optimal | MCC 0.5 -> optimal |
|---|---|---|---|
| DILIrank | 0.9199 | 0.5567 → 0.6354 (+0.0787) | 0.1255 → 0.2535 (+0.1281) |
| DICTrank | 0.9401 | 0.5186 → 0.6014 (+0.0828) | 0.0622 → 0.1980 (+0.1358) |

That the optimal threshold is as far from 0.5 as 0.9199 / 0.9401 is itself evidence that the probability scale has gone wrong. **Re-tuning the threshold does not solve the calibration problem, though** - the ranking is unchanged, so AUROC does not move, and any use that takes the probability value as it is (communicating risk, computing expected utility, prioritising screening) still gets a wrong value.

> MCE is set by a single bin, so no conclusion should rest on it. DILIrank's 0.6223 and DICTrank's 0.5932 each come from one sparsely populated bin. Use them as supporting numbers only, with a footnote.

---

## 7. Which of calibration and discrimination collapsed - the Brier decomposition

The Brier score parts into three terms under the Murphy decomposition.

```
Brier = reliability − resolution + uncertainty
  reliability  calibration error (lower is better)
  resolution   discrimination    (higher is better)
  uncertainty  obar(1-obar)      a constant set by the held-out positive rate alone
```

20 random splits were each decomposed and the mean taken as the main analysis. The held-out size has to be the same in both columns, so the random side is drawn at the same n as the time split.

| Term | DILIrank random | DILIrank time split | Difference | DICTrank random | DICTrank time split | Difference |
|---|---|---|---|---|---|---|
| uncertainty | 0.2405 | 0.2130 | -0.0274 | 0.1982 | 0.2370 | +0.0388 |
| resolution (discrimination) | 0.0528 | 0.0191 | -0.0337 | 0.0240 | 0.0125 | -0.0115 |
| reliability (calibration) | 0.0242 | 0.2327 | +0.2085 | 0.0274 | 0.0818 | +0.0544 |
| Brier | 0.2126 | 0.4266 | +0.2140 | 0.2046 | 0.3062 | +0.1017 |

**The uncertainty row alone comes from a different run.** reliability, resolution and Brier come from the main analysis over 20 random splits, and uncertainty from the 200-repeat control (R1, §7.1). So the Murphy identity `Brier = rel - res + unc` **does not close exactly in the random column** - computed from the table's values it gives DILIrank 0.2119 and DICTrank 0.2016 while the table's Brier is 0.2126 / 0.2046 (a difference of 0.0007 / 0.0030). The time-split column comes from one run and does close. **To use the identity as it stands, use the R1 row of §7.1.**

| | DILIrank | DICTrank |
|---|---|---|
| **calibration (reliability) share** | **86.1%** [95% CI 84.6%–97.3%] | **82.5%** [95% CI 75.5%–124.0%] |
| discrimination (resolution) share | 13.9% | 17.5% |
| calibration / discrimination ratio | 6.19 | 4.72 |
| share > 100% among 2,000 bootstrap draws | 0.9% | 26.9% |

**Only DICTrank's upper bound exceeds 100%** (124.0%; DILIrank's is 97.3%, below 100%). That is not a computational error. In some resamples the discrimination in fact **improves**, which makes the denominator smaller than the calibration term. That this happens as often as 26.9% in DICTrank means **DICTrank's loss of discrimination is itself unstable**, and is the reason not to make the loss of discrimination a standalone claim on this dataset.

> Do not use the pooled value as the main number. Pooling the 20 random splits into one block and decomposing once raises the calibration share to 90.4% / 91.8%. That comes from an asymmetry - only the random side's sample grows 20-fold, stabilising the interval estimate - and the main analysis is the mean of the per-split decompositions (86.1% / 82.5%). Reporting both is a strength.

**This share is not specific to the 2010 cutoff.** Moving the cutoff to 2005 or 2015 keeps the reliability share a majority in all six settings (72.9%-90.1%). The table is in §9.7.

### 7.1 Choosing the denominator - matching prevalence removes the dispute

The share above is `delta-reliability / (delta-reliability + delta-resolution)`, **leaving delta-uncertainty out of the denominator**. uncertainty is set by the held-out positive rate alone, so when the time split and the control have different positive rates, delta-uncertainty is not 0 and this ratio is computed not over all of the Brier change but over part of it. With a control whose held-out positive rate is matched (R2, R3), delta-uncertainty is effectively 0 and the choice of denominator stops mattering.

Each of the three control stages was repeated 200 times.

| Control | What is controlled |
|---|---|
| R1 | a random split with only the held-out size matched |
| R2 | R1 + the held-out positive rate matched to the time split |
| R3 | R2 + the training positive rate matched as well (both sides fully controlled) |

| Dataset | Control | delta-reliability | delta-resolution | delta-uncertainty | 2-term share | 3-term share |
|---|---|---|---|---|---|---|
| DILIrank | R1 | +0.2069 | +0.0343 | -0.0274 | 85.8% | 96.8% |
| DILIrank | R2 | +0.1420 | +0.0290 | -0.0000 | 83.0% | 83.0% |
| DILIrank | R3 | +0.0978 | +0.0235 | -0.0000 | 80.6% | 80.6% |
| DICTrank | R1 | +0.0570 | +0.0136 | +0.0388 | 80.7% | 52.1% |
| DICTrank | R2 | +0.0390 | +0.0238 | -0.0000 | 62.1% | 62.1% |
| DICTrank | R3 | +0.0242 | +0.0209 | -0.0000 | 53.6% | 53.6% |

**In R2 and R3 delta-uncertainty sits at 0 and the 2-term and 3-term shares agree.** Strictly it is not exactly 0 - prevalence matching works in whole counts, so the mean positive rate over 200 repeats differs from the target in the fifth decimal place (DILIrank 0.3077 against 0.3077069, DICTrank 0.6142 against 0.6141526). The delta-uncertainty that remains is -1.8e-05 for DICTrank R2 and -1.8e-05 for R3, and the 2-term and 3-term denominators differ by at most 0.0212%p. To the first decimal place they are identical. **Writing "exactly 0" is not true.**

**The main number for the paper is the R3 value (80.6% / 53.6%)** - it has no denominator dispute and is the most conservative design, controlling the training rate as well. The R1 value is reported alongside as a control sensitivity. The denominator parts under R1 because the held-out positive rate is not matched, leaving delta-uncertainty at -0.0274 for DILIrank / +0.0388 for DICTrank.

### 7.2 Correcting for matched sample size

R2 and R3 **shrink the control n** in the course of subsampling to match prevalence - the control is 92 / 189 against the time split's 156 / 267. ECE, reliability and resolution are biased upwards as the sample per bin shrinks. For the squared terms the bias is exactly delta = sum_b (n_b/N).o_b(1-o_b)/n_b; ECE is an absolute deviation, so its own bias is about the square root of that. Either way the comparison was made with the control side alone inflated. The time-split held-out set was stratified-subsampled to the same n (200 repeats) to put both sides on the same size, and the computation redone.

| Dataset | Control | n (control / observed) | ECE ratio | p | 2-term share | bin-noise difference delta (observed - control) |
|---|---|---|---|---|---|---|
| DILIrank | R1 | 156 / 156 | 3.35 | 0.0050 | 85.8% | -0.0027 |
| DILIrank | R2 | 92 / 156 | 1.76 → **1.81** | 0.0050 → **0.0050** | 83.0% → **87.6%** | -0.0076 → **-0.0035** |
| DILIrank | R3 | 92 / 156 | 1.37 → **1.41** | 0.0050 → **0.0050** | 80.6% → **87.0%** | -0.0057 → **-0.0017** |
| DICTrank | R1 | 267 / 267 | 2.08 | 0.0050 | 80.7% | +0.0008 |
| DICTrank | R2 | 189 / 267 | 1.45 → **1.49** | 0.0050 → **0.0050** | 62.1% → **68.6%** | -0.0023 → **-0.0001** |
| DICTrank | R3 | 189 / 267 | 1.21 → **1.25** | 0.0348 → **0.0199** | 53.6% → **62.7%** | -0.0016 → **+0.0006** |

R1 has the same n on both sides to begin with, so the whole row is entirely unchanged - a confirmation that this correction touches the n mismatch only. Three things to note.

1. **The direction of the bias mostly matched the prior expectation.** The bin noise delta was larger on the control side in 5 of the six (delta < 0), and matching n shrinks that gap to effectively 0. **There are 1 exceptions** - DICTrank R1 at +0.0008 has the opposite sign. That row is R1, which has the same n on both sides to begin with and nothing to correct, so it should be read as noise around 0 rather than as bias. reliability is biased down by (delta_observed - delta_control) and resolution up by **almost the same amount**, which cancels in the 2-term denominator and **biases only the ratio downwards** - there is no guarantee the amounts are exactly equal, so this is an approximation, and the actual evidence is the table above, where the share rises once n is matched.
2. **The correction is larger for DICTrank** - DILIrank +6.4%p, DICTrank +9.1%p. Even so DICTrank's 62.7% is not a value that can be written as "calibration dominates".
3. **DICTrank R3's p falls from 0.0348 (6/200 exceeding) to 0.0199 (3/200).** This bears directly on §15's dispute over the family composition.

**Which value goes in the text** - the matched-n value never moves in the unfavourable direction (share up, ratio up, p **the same** or down). p actually fell in only one of the six, DICTrank R3, and the other five sit at the lower bound unchanged. That is not cherry-picking but the one-sidedness of removing the bias. Promoting the favourable side to the main number could read as selective reporting, so **the main number in the text stays the conservative existing one and the matched-n value is reported alongside as a correction.** Also, the time-split ECE headline (0.4384 / 0.2702) has to be computed on the whole held-out set of 156 / 267, so the subsample mean (0.4525 / 0.2781) is not used in its place.

---

## 8. Is it explained by the prevalence difference

The training and held-out positive rates differ (§2.3), so the calibration collapse could come from that difference alone. The three control stages of §7.1 are looked at again on ECE. Each control was repeated 200 times, and the permutation p taken from the number of times "the random control's ECE is at or above the time-split ECE".

| Dataset | Setting | Held-out n | Positive rate | ECE | AUROC | Calibration slope | ECE ratio | Exceeding | p |
|---|---|---|---|---|---|---|---|---|---|
| DILIrank | **T. time split** | 156 | 0.3077 | **0.4384** [0.3741–0.5270] | 0.6476 | 0.2700 | — | — | — |
| DILIrank | R1. random (size matched) | 156 | 0.5907 | 0.1309 ± 0.0285 | 0.7376 | 0.5294 | **3.35** | 0/200 | **0.0050** |
| DILIrank | R2. + held-out rate matched | 92 | 0.3077 | 0.2495 ± 0.0322 | 0.7382 | 0.5267 | **1.76** | 0/200 | **0.0050** |
| DILIrank | R3. + training and held-out rates matched | 92 | 0.3077 | 0.3211 ± 0.0316 | 0.7257 | 0.4828 | **1.37** | 0/200 | **0.0050** |
| DICTrank | **T. time split** | 267 | 0.6142 | **0.2702** [0.2279–0.3358] | 0.6198 | 0.2223 | — | — | — |
| DICTrank | R1. random (size matched) | 267 | 0.7266 | 0.1299 ± 0.0237 | 0.7016 | 0.4137 | **2.08** | 0/200 | **0.0050** |
| DICTrank | R2. + held-out rate matched | 189 | 0.6142 | 0.1866 ± 0.0250 | 0.7023 | 0.4225 | **1.45** | 0/200 | **0.0050** |
| DICTrank | R3. + training and held-out rates matched | 189 | 0.6142 | 0.2226 ± 0.0233 | 0.6933 | 0.3925 | **1.21** | 6/200 | **0.0348** |

**The ratio exceeds 1 even with prevalence fully controlled on both sides.** It is 1.37 for DILIrank and 1.21 for DICTrank. So the calibration collapse does not reduce to the positive-rate difference. The ratio does fall monotonically as the control tightens - DILIrank 3.35 -> 1.76 -> 1.37, DICTrank 2.08 -> 1.45 -> 1.21. That means **the prevalence difference does explain part of the effect**, so it has to be written as "it is not explained by prevalence alone" rather than "it is unrelated to prevalence".

**The share prevalence explains, as a number.**

| Dataset | ECE excess against R1 | What remains at R3 | Share removed by prevalence control |
|---|---|---|---|
| DILIrank | **0.3076** | **0.1174** | **61.8%** |
| DICTrank | **0.1403** | **0.0476** | **66.1%** |

> The values in this table are computed at full precision. Subtracting the printed four-digit values puts the last digit out at a rounding boundary.

**It must not be written as "even the worst of the 200 repeats is better than the time split".** In DICTrank R3 6 repeats exceeded the time-split ECE. The accurate statement is "even under the strictest control (R3) the time-split ECE was 1.21 times the random one, and 194 of 200 repeats were below it (p = 0.0348)".

### 8.1 How large the evidence is when p hits its lower bound - z against the control distribution

Five of the six controls have 0/200 exceeding, so p sits at its lower bound `1/201 = 0.0050`. A bound only says "smaller than this", so how large the evidence is is looked at separately, as how far the observed value sits from the control distribution.

| Dataset | Control | Control ECE (SD) | Observed ECE existing / matched-n | z existing | z matched-n | Exceeding | p existing -> matched-n |
|---|---|---|---|---|---|---|---|
| DILIrank | R1 | 0.1309 (0.0285) | 0.4384 / 0.4384 | 10.80 | 10.80 | 0/200 | 0.0050 → 0.0050 |
| DILIrank | R2 | 0.2495 (0.0322) | 0.4384 / 0.4525 | 5.87 | 6.31 | 0/200 | 0.0050 → 0.0050 |
| DILIrank | R3 | 0.3211 (0.0316) | 0.4384 / 0.4525 | 3.72 | 4.16 | 0/200 | 0.0050 → 0.0050 |
| DICTrank | R1 | 0.1299 (0.0237) | 0.2702 / 0.2702 | 5.93 | 5.93 | 0/200 | 0.0050 → 0.0050 |
| DICTrank | R2 | 0.1866 (0.0250) | 0.2702 / 0.2781 | 3.34 | 3.66 | 0/200 | 0.0050 → 0.0050 |
| DICTrank | R3 | 0.2226 (0.0233) | 0.2702 / 0.2781 | 2.04 | 2.38 | 6/200 | 0.0348 → 0.0199 |

z = (observed ECE - control mean) / control SD. **It is not a formal test** - there is no basis for the control ECE distribution being normal, so z must not be converted into a p. What can be read without a distributional assumption is the permutation p, and this column shows only the **distance** that a p pressed against its bound cannot show.

1. **z falls monotonically as the control tightens** - DILIrank 10.80 -> 5.87 -> 3.72, DICTrank 5.93 -> 3.34 -> 2.04. That prevalence control does remove part of the effect is invisible in p (five of the six are pressed against the bound) and visible only here.
2. **The five at the bound and the one not at it are consistent with z.** The only one not at the bound, DICTrank R3, is also the only one with a z in the 2s. A cross-check that p is reflecting the evidence.
3. **The matched-n correction raises z in all six** (equal or higher). The same direction as the share and the ratio.

---

## 9. Robustness

### 9.1 32 model x representation combinations

All combinations of four representations (ECFP4+descriptors, ECFP4, MACCS, RDKit descriptors) and four models (XGBoost, RandomForest, LogisticRegression, LightGBM) were evaluated on both datasets.

| Dataset | Combinations | AUROC change > 0 | Median AUROC change (range) | ECE ratio > 1 | Median ECE ratio (range) | Median calibration slope |
|---|---|---|---|---|---|---|
| DILIrank | 16 | **15/16** | +0.0953 (-0.0054 ~ +0.1589) | **16/16** | 2.64 (1.64 ~ 5.28) | 0.1842 |
| DICTrank | 16 | **16/16** | +0.0871 (+0.0445 ~ +0.1219) | **16/16** | 1.91 (1.43 ~ 3.65) | 0.1715 |

**State separately how many combinations each claim holds in.** An ECE ratio > 1 holds in **32/32**, but an AUROC change > 0 holds in **31/32**. The one exception is DILIrank's RDKit desc / LogisticReg combination (AUROC change -0.0054). So **the calibration deterioration is more universal than the loss of discrimination.**

The smallest ratio is 1.64 for DILIrank (ECFP4 / LogisticReg) and 1.43 for DICTrank (ECFP4 / LogisticReg). **Do not claim a particular threshold, such as "the ratio exceeds 1.6 in every combination"** - the grid minimum is 1.43.

The median calibration slope is 0.1842 for DILIrank and 0.1715 for DICTrank, far below the ideal of 1. It is, however, **not true to write that "it is compressed in every combination"** - in 6 of the 32 cells the slope exceeds 0.4, and the largest is 0.8550 (DILIrank / ECFP4+desc / RandomForest). The compression is a tendency at the median, with exceptions.

### 9.2 Cutoff year

The cutoff was varied over 2005, 2010 and 2015 (main model combination).

| Dataset | Cutoff | Train n | Held-out n | Held-out positive rate | AUROC random | AUROC time split | AUROC change | ECE ratio | Calibration slope |
|---|---|---|---|---|---|---|---|---|---|
| DILIrank | 2005 | 581 | 215 | 0.3953 | 0.7358 | 0.6945 | +0.0413 | 2.71 | 0.3646 |
| DILIrank | 2010 | 640 | 156 | 0.3077 | 0.7449 | 0.6476 | +0.0973 | 3.67 | 0.2700 |
| DILIrank | 2015 | 704 | 92 | 0.1848 | 0.7508 | 0.6925 | +0.0583 | 3.59 | 0.4372 |
| DICTrank | 2005 | 582 | 337 | 0.6499 | 0.6846 | 0.6061 | +0.0785 | 1.64 | 0.1890 |
| DICTrank | 2010 | 652 | 267 | 0.6142 | 0.7021 | 0.6198 | +0.0822 | 2.08 | 0.2223 |
| DICTrank | 2015 | 739 | 180 | 0.5944 | 0.7051 | 0.6555 | +0.0496 | 2.19 | 0.3115 |

**The AUROC change is not a monotone function of the cutoff year** - DILIrank gives 2010 > 2015 > 2005 and DICTrank 2010 > 2005 > 2015, a different ordering. The **ECE ratio, by contrast, exceeds 1 in all six cases**, with a range of 2.71-3.67 for DILIrank and 1.64-2.19 for DICTrank.

### 9.3 Seeds

**10 model seeds** (the split fixed, only the model's randomness changed)

| Dataset | AUROC mean ± SD (range) | ECE mean ± SD (range) | Main reported value (seed 42) |
|---|---|---|---|
| DILIrank | 0.6472 ± 0.0094 (0.6316–0.6640) | 0.4419 ± 0.0071 (0.4320–0.4572) | AUROC 0.6476, ECE 0.4384 |
| DICTrank | 0.6109 ± 0.0103 (0.5913–0.6261) | 0.2740 ± 0.0074 (0.2658–0.2889) | AUROC 0.6198, ECE 0.2702 |

**10 split-assignment seeds** (the CV fold assignment changed)

| Dataset | Split | AUROC range | ECE range |
|---|---|---|---|
| DILIrank | random CV (10 seeds) | 0.7105-0.7479 | 0.0904-0.1224 |
| DILIrank | scaffold CV (random assignment) (10 seeds) | 0.6868-0.7301 | 0.1023-0.1393 |
| DICTrank | random CV (10 seeds) | 0.6761-0.7168 | 0.1068-0.1434 |
| DICTrank | scaffold CV (random assignment) (10 seeds) | 0.6557-0.6856 | 0.1003-0.1289 |

No seed produces a value anywhere near the time-split ECE (0.4384 / 0.2702) - the spread of the seed noise is far smaller than the gap between the time split and the random one.

### 9.4 ECE binning

ECE is an estimator whose value depends on the number of bins and how they are cut, so it was checked over 8 combinations.

| Dataset | ECE range | reliability range | resolution range | Main reported value (10 equal-width bins) |
|---|---|---|---|---|
| DILIrank | 0.4244–0.4540 | 0.2246–0.2478 | 0.0122–0.0359 | ECE 0.4384 / rel 0.2327 / res 0.0191 |
| DICTrank | 0.2310–0.2820 | 0.0642–0.0937 | 0.0081–0.0267 | ECE 0.2702 / rel 0.0818 / res 0.0125 |

**The conclusion that reliability dominates resolution holds in all 8 combinations** - even in the worst combination the smallest reliability (0.2246 / 0.0642) is larger than the largest resolution (0.0359 / 0.0267).

### 9.5 Prevalence control and conformal across the whole grid

The prevalence control of §8 and the conformal of §11 were repeated in all 32 combinations.

| Dataset | Median R1 ratio (range) | Median R2 ratio (range) | R1 share > 50% | R2 share > 50% | conf90 short | conf80 short |
|---|---|---|---|---|---|---|
| DILIrank | 2.64 (1.64–5.28) | 1.51 (1.38–1.75) | 16/16 | **16/16** | 16/16 | 16/16 |
| DICTrank | 1.91 (1.43–3.65) | 1.43 (1.18–1.76) | 16/16 | **12/16** | 16/16 | 16/16 |

**An ECE ratio > 1 and a conformal coverage shortfall hold in 32/32.** By contrast, **the calibration term being the majority holds in 32/32 against R1 but 28/32 against R2 (held-out prevalence controlled)** - the 4 that fall short are all DICTrank. This is the grid evidence for §1's "the word 'dominant' cannot be used of DICTrank".

**The share in the table is §7.1's 2-term denominator** `delta-rel/(delta-rel+delta-res)`**.** Recounting R1 on the 3-term basis, with delta-uncertainty in the denominator, brings the majority combinations down to 23/32 (DILIrank 16/16, DICTrank 7/16). Under R2 delta-unc is approximately 0, so the 2-term and 3-term values agree (28/32). **So R1's 32/32 is a figure that leans on the choice of denominator and must not be cited on its own** - the value to report from the grid is the prevalence-controlled R2 one, for the same reason as in §7.1.

### 9.6 Arbitrary choices in the implementation

Splitting the internal calibration set by approval year creates ties at the boundary year, and their assignment is decided by the sort function's tie handling. The row order of the fit set also changes XGBoost's subsample. Both are arbitrary choices "that could take any value", so how much that arbitrariness moves the numbers of §10 and §11 was measured.

| Dataset | Metric | 3 current implementations | E1 tie assignment randomised (range) | E2 fit-set row order randomised (range) |
|---|---|---|---|---|
| DILIrank | conf90 marginal coverage | 0.7372 / 0.7372 / 0.7051 | 0.6026-0.6859 (spread 0.0833) | 0.6410-0.7628 (spread 0.1218) |
| DILIrank | conf80 marginal coverage | 0.4808 / 0.4808 / 0.5064 | 0.4744-0.5192 (spread 0.0449) | 0.4808-0.5128 (spread 0.0321) |
| DILIrank | Platt recovery % | 9.37 / 9.37 / 8.23 | 5.20-10.53 (spread 5.33) | 6.40-10.01 (spread 3.61) |
| DILIrank | Isotonic recovery % | 8.39 / 8.39 / 7.87 | 1.86-9.32 (spread 7.46) | 1.81-11.32 (spread 9.51) |
| DILIrank | AUROC | 0.6638 / 0.6638 / 0.6632 | 0.6368-0.6678 (spread 0.0311) | 0.6414-0.6699 (spread 0.0285) |
| DICTrank | conf90 marginal coverage | 0.8240 / 0.8240 / 0.8090 | 0.7903-0.8464 (spread 0.0562) | 0.7828-0.8427 (spread 0.0599) |
| DICTrank | conf80 marginal coverage | 0.6966 / 0.6966 / 0.6779 | 0.6704-0.7079 (spread 0.0375) | 0.6667-0.7154 (spread 0.0487) |
| DICTrank | Platt recovery % | 42.25 / 42.25 / 42.57 | 34.72-45.67 (spread 10.96) | 36.64-43.50 (spread 6.86) |
| DICTrank | Isotonic recovery % | 38.88 / 38.88 / 37.51 | 32.16-42.00 (spread 9.84) | 33.71-40.92 (spread 7.21) |
| DICTrank | AUROC | 0.6191 / 0.6191 / 0.6259 | 0.6070-0.6307 (spread 0.0236) | 0.6051-0.6296 (spread 0.0244) |

The three current implementations are `np.argsort` default (the §11 family), `pandas.sort_values` default (the §10 family) and a stable sort. **The first two give the same assignment on this data, so they are not different values** - which is why the first two of the table's three values agree. What actually parts is the stable sort alone. E1 randomises only the boundary-year ties, and E2 randomises only the fit-set row order with the calibration set fixed, 20 repeats each. The boundary year is 1997 for DILIrank (of that year's training compounds, 16, only 2 in the calibration set) and 1998 for DICTrank (20 of 3).

**The point estimates of §10 and §11 are reproducible but arbitrary.** DILIrank's conf90 coverage in particular moves over 0.6026-0.6859 on the tie assignment alone, and the recovery moves across a spread of 5.20-10.53%p. **The conclusions (coverage short of nominal, only partial recovery from recalibration inside the training set) hold under every variant, but the numbers have to be written as ranges.**

**Two things not to confuse when reading this table.**

1. **The current conf90 value is outside the E1 range.** DILIrank's current 0.7372 is above all 20 repeats with the ties randomised (0.6026-0.6859). So the current assignment is the side that happens to **favour** coverage, and assigning the ties differently takes coverage lower still. The conclusion (short of 0.90) is thereby stronger, but 0.7372 must not be used as a "representative value". It is inside the E2 range, with only the row order changed (0.6410-0.7628).

2. **The 'current' recovery value differs from the value in §10's table.** This sensitivity script refits the model, so DILIrank's Platt recovery is 9.37% here and 8.01% in §10's table (a difference of 1.36%p). DICTrank's is 42.25% against 41.99%. Both differences are inside the E2 (fit noise) range - DILIrank's E2 is 6.40-10.01%. **So what to read from this table is the spread, and the point estimates come from §10's table.**

**Measuring the spread and removing the arbitrariness from the point estimates are different things.** This section shows the spread only. Using the mean over all three randomised at once as a new point estimate is in §10.4, which also counts whether the conclusions hold in every repeat.

### 9.7 Is calibration still the culprit at a different cutoff year

The calibration share of §7 is computed at the single cutoff of 2010. The cutoff was moved to 2005, 2010 and 2015, the Murphy decomposition redone, and each compared against a random-split control of the same size.

| Dataset | Cutoff | Held-out n | reliability random -> time split | resolution random -> time split | Brier random -> time split | Calibration share |
|---|---|---|---|---|---|---|
| DILIrank | 2005 | 215 | 0.0247 → 0.1515 | 0.0477 → 0.0307 | 0.2190 → 0.3598 | **88.2%** |
| DILIrank | 2010 | 156 | 0.0242 → 0.2327 | 0.0528 → 0.0191 | 0.2126 → 0.4266 | **86.1%** |
| DILIrank | 2015 | 92 | 0.0303 → 0.2768 | 0.0698 → 0.0135 | 0.2031 → 0.4139 | **81.4%** |
| DICTrank | 2005 | 337 | 0.0281 → 0.0661 | 0.0231 → 0.0090 | 0.2039 → 0.2847 | **72.9%** |
| DICTrank | 2010 | 267 | 0.0274 → 0.0818 | 0.0240 → 0.0125 | 0.2046 → 0.3062 | **82.5%** |
| DICTrank | 2015 | 180 | 0.0310 → 0.0811 | 0.0295 → 0.0239 | 0.2023 → 0.2982 | **90.1%** |

**In all six settings the majority of the Brier deterioration comes from reliability** (72.9%-90.1%). So "what collapsed is mainly calibration" is not a conclusion that holds only at the 2010 cutoff. The 2010 row has the same value as the main analysis of §7 (DILIrank share 86.1%).

The **share does not move monotonically with the cutoff**, however - DILIrank's falls as the cutoff gets later (88.2% -> 81.4%) while DICTrank's rises (72.9% -> 90.1%). The held-out set also shrinks along with it (DILIrank 215 -> 92, DICTrank 337 -> 180). A later cutoff makes the held-out set smaller and the estimate's variance larger, so **the trend itself is not interpreted.** What is read is limited to the fact that it is "a majority at every cutoff".

Moving the cutoff changes the composition of the training and held-out sets together, so this table is a check of the same character as §9.2's AUROC and ECE (cutoff-year sensitivity), not the addition of a new model setting.

---

## 10. Can it be brought back by recalibration

The training set was split again in time order, the model fitted on the earlier part and the later part (the most recent window inside the training set) used as a calibration set. `Oracle Platt` is an upper bound fitted with the held-out labels actually used, and is not an attainable value.

> **Be clear about which method uses held-out information.** B and C use only a calibration set inside the training set, so they can be deployed as they are. E is an upper bound that uses every held-out label. **D (the prior-shift correction) is in between** - it does not use the individual labels but **assumes the held-out positive rate is known** (in the code, `y_test.mean()`). The prevalence of a future set cannot be known at deployment time, so **D cannot be deployed as it stands either.** So DILIrank's result that D is best must not be read as "it is recovered by recalibration inside the training set alone". Whether the same correction can be applied with the prevalence estimated without held-out labels is verified separately in §10.2.

**DILIrank 2.0 (hepatotoxicity)** - fit set 480 / calibration set 160 / held out 156 (calibration-set fraction 0.25)

| Method | AUROC | ECE | Calibration slope | Intercept | Mean predicted probability | MCC | ECE recovery against uncorrected |
|---|---|---|---|---|---|---|---|
| A. none (fit on all training data) | 0.6603 | 0.4466 | 0.3061 | -1.4110 | 0.7411 | 0.1501 | — |
| A'. none (calibration set held out of the fit) | 0.6559 | 0.4577 | 0.2481 | -1.3060 | 0.7449 | 0.1753 | — |
| B. Platt (inside the training set) | 0.6559 | 0.4147 | 0.4983 | -1.4112 | 0.7082 | 0.1863 | 8.0% |
| C. isotonic (inside the training set) | 0.6403 | 0.4085 | 0.1093 | -0.9912 | 0.7041 | 0.1633 | 9.6% |
| D. prior-shift correction | 0.6603 | 0.2959 | 0.3062 | -0.9671 | 0.5615 | 0.2373 | 37.8% |
| E. oracle Platt (upper bound) | 0.6603 | 0.0482 | 1.0001 | +0.0000 | 0.3077 | 0.0733 | 100.0% |

**DICTrank (cardiotoxicity)** - fit set 489 / calibration set 163 / held out 267 (calibration-set fraction 0.25)

| Method | AUROC | ECE | Calibration slope | Intercept | Mean predicted probability | MCC | ECE recovery against uncorrected |
|---|---|---|---|---|---|---|---|
| A. none (fit on all training data) | 0.6045 | 0.2726 | 0.2037 | -0.0323 | 0.8443 | 0.0703 | — |
| A'. none (calibration set held out of the fit) | 0.6131 | 0.2942 | 0.2097 | -0.1390 | 0.8757 | 0.0268 | — |
| B. Platt (inside the training set) | 0.6131 | 0.1679 | 0.8962 | -0.6994 | 0.7801 | 0.0774 | 42.0% |
| C. isotonic (inside the training set) | 0.6153 | 0.1739 | 0.0782 | +0.2534 | 0.7881 | 0.0774 | 39.6% |
| D. prior-shift correction | 0.6045 | 0.2438 | 0.2036 | +0.1193 | 0.7667 | 0.0803 | 11.5% |
| E. oracle Platt (upper bound) | 0.6045 | 0.0234 | 0.9993 | +0.0001 | 0.6142 | 0.1190 | 100.0% |

**Three things to be clear about.**

1. **AUROC is not changed by recalibration.** Platt and the prior-shift correction are monotone transforms, so the ranking is preserved. Isotonic can change the ranking through its tie handling, and **it is not true to write that it does so 'only slightly'** - in this table (calibration-set fraction 0.25) the change is small (DILIrank -0.0155), but at §10.1's fraction 0.15 the DILIrank AUROC moves as far as 0.6593 -> 0.5980 (-0.0613). **Either way the discrimination gap is not solved by recalibration.**
2. **The method that works best differs between the two datasets.** For DILIrank the prior-shift correction brings ECE down most, from 0.4466 to 0.2959, and for DICTrank Platt does, from 0.2726 to 0.1679. **No single recommendation can be made** - which recalibration is right differs by dataset.
3. **A large gap to Oracle remains.** With the held-out labels available ECE could be brought to 0.0482 / 0.0234, while the best reached without future labels is 0.2959 / 0.1679.

**Row A of this table is the same model and the same split as §6's time split but the numbers differ - they must be read together.** ECE is 0.4466 (§10) against 0.4384 (§6), and AUROC 0.6603 against 0.6476. The cause is the **row order** - `recalibration.py` sorts by approval year in order to take the calibration set as "the most recent window of the training set" before fitting, while `calibration.py` uses the original row order. When the row order changes, XGBoost's tie handling in the histogram splits changes and the fit moves slightly. Both values are inside §9.3's seed-sensitivity range (DILIrank ECE 0.4320-0.4572). **§10's recovery uses this table's A as its denominator, so it is internally consistent, but it must not be subtracted directly from the point estimates of §6 and §8.**

### 10.1 Sensitivity to the calibration-set fraction

The calibration-set fraction was varied over 0.15-0.40. **The recovery has to be reported as a range, not a single value.**

| Dataset | Platt recovery | Isotonic recovery | Platt-or-Isotonic union range |
|---|---|---|---|
| DILIrank | 1.47–20.03% | 1.27–17.86% | **1.27–20.03%** |
| DICTrank | 38.17–54.40% | 34.99–52.45% | **34.99–54.40%** |

**The recovery in this section comes from a different run from §10's table.** The reference uncorrected ECE and the Oracle bound differ - for DILIrank they are 0.4535 / 0.0751 here and 0.4466 / 0.0482 in §10. So the recovery of the same prior-shift correction parts, 42.02% here against 37.82% in §10. **The point estimates in the text use §10's values, and only the range across fractions is read from this section.**

**There are cases where the recovery is positive and yet it is worse than A'.** At DILIrank fraction 0.33, DILIrank fraction 0.40, Platt makes ECE **worse** than the uncorrected arm with the calibration set removed (A') (0.4312 → 0.4392, 0.4059 → 0.4479). The recovery above is positive because the numerator and denominator are referenced to A (fitted on all the training data). Counting the cost of taking the calibration set out, recalibration is a loss at that fraction.

The prior-shift correction uses no calibration set, so it is fixed regardless of the fraction at DILIrank 42.02% and DICTrank 11.43%. **For DILIrank, recalibration inside the training set (Platt, Isotonic) barely works (1.27-20.03%) and the prior-shift correction is far better, while for DICTrank it is the other way round.** This reversal is because the two datasets' positive-rate shifts differ in direction and size, and is the evidence that no single prescription can be made.

### 10.2 Can the prior be estimated without held-out labels - it cannot

D in §10 takes the held-out set's actual positive rate. That is unknown at deployment time, so whether the same intercept correction can be applied with **the prevalence estimated without using the labels** was checked with four methods. The only thing that changes is the prior estimate; the correction function is identical to D's.

**DILIrank 2.0 (hepatotoxicity)** - training positive rate 0.6547 -> actual held-out positive rate 0.3077 (shift -0.3470)

| Estimator | Information used | Estimated prevalence | Error | ECE | Recovery |
|---|---|---|---|---|---|
| P0 train (assume no shift) | training labels only | 0.6547 | +0.3470 | 0.4466 | 0.0% |
| P1 mean_pred (mean predicted probability) | no label | 0.7411 | +0.4334 | 0.4832 | -9.2% |
| P2 EM (Saerens 2002) | no label | 0.8235 | +0.5158 | 0.5158 | -17.4% |
| P3 BBSE (Lipton 2018) | training labels only | 0.5645 | +0.2568 | 0.4244 | 5.6% |
| P4 oracle (D in §10) | **held-out labels** | 0.3077 | +0.0000 | 0.2959 | 37.8% |
| (reference) A. uncorrected | — | — | — | 0.4466 | 0.0% |
| (reference) E. Oracle Platt | every held-out label | — | — | 0.0482 | 100.0% |

**DICTrank (cardiotoxicity)** - training positive rate 0.7699 -> actual held-out positive rate 0.6142 (shift -0.1557)

| Estimator | Information used | Estimated prevalence | Error | ECE | Recovery |
|---|---|---|---|---|---|
| P0 train (assume no shift) | training labels only | 0.7699 | +0.1557 | 0.2726 | 0.0% |
| P1 mean_pred (mean predicted probability) | no label | 0.8443 | +0.2301 | 0.2997 | -10.9% |
| P2 EM (Saerens 2002) | no label | 0.9550 | +0.3408 | 0.3490 | -30.7% |
| P3 BBSE (Lipton 2018) | training labels only | 1.0000 | +0.3858 | 0.3858 | -45.4% |
| P4 oracle (D in §10) | **held-out labels** | 0.6142 | +0.0000 | 0.2438 | 11.5% |
| (reference) A. uncorrected | — | — | — | 0.2726 | 0.0% |
| (reference) E. Oracle Platt | every held-out label | — | — | 0.0234 | 100.0% |

**The result is a clear negative.** Every estimator that does not use the **held-out** labels gets the actual prevalence wrong **upwards** (error +0.1557 to +0.5158, a range that includes P0 - P0 is not an estimator but a baseline assuming "there is no shift", so the lower end rises if only the estimators P1-P3 are considered), and the calibration gets worse as a result. The recovery is negative in 5/8, and even the best without held-out labels, DILIrank 5.6% and DICTrank 0.0%, falls far short of oracle (37.8% / 11.5%). **For DICTrank, "doing nothing" (P0) is the best of the four methods** - whatever estimate is put in, it comes out worse than uncorrected.

**Why they are all wrong in the same direction is the point.** All four estimators start from the model's predicted probabilities or predicted labels. But on the time split the model has pushed its probabilities towards the positive class (§6, mean predicted probability 0.7321 / 0.8453). So a score-based estimate reads it as "there are more positives", and while the actual prevalence has **fallen**, the estimate rises. It is **circular**: in a situation where the calibration has collapsed, it tries to estimate the prevalence with that collapsed calibration. For DICTrank, BBSE's confusion matrix becomes nearly singular (determinant 0.0050) and the estimate blows out to the bound of 1.0000 - because the model predicts almost everything positive.

**So §10's conclusion has to be written this way.** The only deployable recalibration is **B and C (a calibration set inside the training set)**, and their recovery is DILIrank 1.27-20.03% / DICTrank 34.99-54.40% (§10.1). D has to be read as **one of the unattainable upper bounds**, grouped with E, and "the prior-shift correction works best for DILIrank" must not be put forward as a prescription.

> The estimator implementations follow the EM of Saerens et al. (2002) and the BBSE-hard of Lipton et al. (2018) as given. Both have to be added to the references. EM converges in 34 iterations for DILIrank and 85 for DICTrank.

### 10.3 Does attaching a more refined estimator help - the nine of the quantification literature

§10.2 tried four estimators and all failed. The limitation was written at the time as - "a more refined estimator is expected to hit the same wall, **but that is a conjecture and was not verified**." It was the **only item among this paper's limitations stated in the text as an unverified conjecture**. And there is a published candidate counterexample to that conjecture - Alexandari et al. (2020) showed that EM/MLLS works **if the base classifier is calibrated first**, and §10.2's EM was run on uncalibrated probabilities. So the standard estimators of the quantification literature were gathered and the conjecture verified.

TPR, FPR and the score distributions are estimated **on the calibration set inside the training set only** - no held-out label is used. A held-out bootstrap interval is attached to each estimate (predictions fixed, no refit).

**DILIrank 2.0 (hepatotoxicity)** - training prevalence 0.6547, held-out true value 0.3077

| Estimator | Information used | pi estimate | pi error | pi 95% interval | Contains the true value | ECE after correction | Recovery |
|---|---|---|---|---|---|---|---|
| Q1 CC (classify & count) | no label | 0.7821 | +0.4744 | [0.7179, 0.8462] | no | 0.4966 | -12.5% |
| Q2 ACC (adjusted CC) | training labels only | 0.7568 | +0.4491 | [0.5911, 0.9060] | no | 0.4933 | -11.7% |
| Q3 PACC (probabilistic ACC) | training labels only | 0.7277 | +0.4201 | [0.5718, 0.8772] | no | 0.4705 | -6.0% |
| Q4 SLD/EM fit on all training data (= §10.2 P2) | no label | 0.8235 | +0.5158 | [0.7311, 0.9073] | no | 0.5158 | -17.4% |
| Q4b SLD/EM calibration set held out (pair of Q5) | no label | 0.8210 | +0.5133 | [0.7292, 0.8999] | no | 0.5145 | -17.0% |
| Q5 SLD/EM + Platt (Alexandari 2020) | training labels only | 0.8514 | +0.5437 | [0.7253, 0.9682] | no | 0.5314 | -21.3% |
| Q6 ACC/BBSE-hard (inverting the conditional rates) | training labels only | 0.7568 | +0.4491 | [0.5911, 0.9226] | no | 0.4933 | -11.7% |
| Q7 BBSE-soft (algebraically identical to Q3) | training labels only | 0.7277 | +0.4201 | [0.5682, 0.8647] | no | 0.4705 | -6.0% |
| Q8 HDy (Hellinger minimisation) | training labels only | 0.7300 | +0.4223 | [0.6198, 0.8700] | no | 0.4712 | -6.2% |
| Q9 MS (median sweep) | training labels only | 0.7298 | +0.4221 | [0.5864, 0.8677] | no | 0.4711 | -6.1% |
| Q0 true value (oracle / unattainable) | **held-out labels** | 0.3077 | +0.0000 | [0.2372, 0.3846] | yes | 0.2959 | 37.8% |

**DICTrank (cardiotoxicity)** - training prevalence 0.7699, held-out true value 0.6142

| Estimator | Information used | pi estimate | pi error | pi 95% interval | Contains the true value | ECE after correction | Recovery |
|---|---|---|---|---|---|---|---|
| Q1 CC (classify & count) | no label | 0.9176 | +0.3034 | [0.8839, 0.9513] | no | 0.3312 | -23.5% |
| Q2 ACC (adjusted CC) | training labels only | 0.8945 | +0.2803 | [0.0000, 1.0000] | yes | 0.3179 | -18.2% |
| Q3 PACC (probabilistic ACC) | training labels only | 0.5257 | -0.0886 | [0.1187, 0.8763] | yes | 0.2210 | 20.7% |
| Q4 SLD/EM fit on all training data (= §10.2 P2) | no label | 0.9550 | +0.3408 | [0.8974, 1.0000] | no | 0.3490 | -30.7% |
| Q4b SLD/EM calibration set held out (pair of Q5) | no label | 0.9870 | +0.3728 | [0.9503, 1.0000] | no | 0.3701 | -39.2% |
| Q5 SLD/EM + Platt (Alexandari 2020) | training labels only | 1.0000 | +0.3858 | [0.8106, 1.0000] | no | 0.3858 | -45.4% |
| Q6 ACC/BBSE-hard (inverting the conditional rates) | training labels only | 0.8945 | +0.2803 | [0.0000, 1.0000] | yes | 0.3179 | -18.2% |
| Q7 BBSE-soft (algebraically identical to Q3) | training labels only | 0.5257 | -0.0886 | [0.1425, 0.9066] | yes | 0.2210 | 20.7% |
| Q8 HDy (Hellinger minimisation) | training labels only | 1.0000 | +0.3858 | [0.9700, 1.0000] | no | 0.3858 | -45.4% |
| Q9 MS (median sweep) | training labels only | 0.4620 | -0.1522 | [0.0189, 1.0000] | yes | 0.2064 | 26.6% |
| Q0 true value (oracle / unattainable) | **held-out labels** | 0.6142 | +0.0000 | [0.5581, 0.6704] | yes | 0.2438 | 11.5% |

The recovery is defined as in §10 - (uncorrected ECE - corrected ECE) / (uncorrected - Oracle Platt) x 100. **A small pi error is not a prescription unless the recovery is positive.**

#### The published prescription does not work

**EM after Platt calibration (Q5) fails on both datasets.** In a paired comparison on the same base model the recovery goes -17.0% -> -21.3% (DILIrank) and -39.2% -> -45.4% (DICTrank), so **calibrating first makes it slightly worse.** For DICTrank the post-calibration EM stopped at the iteration limit without even converging (the script marks that estimate as untrustworthy). Q4b and Q5 share the same base model, so this difference is the **net effect of the calibration** - §10.2's EM having used uncalibrated probabilities was not the cause of the failure.

#### DILIrank is blocked completely

**All ten estimators get the prevalence wrong upwards (error from +0.4201 to +0.5437), every recovery is negative, and the interval covers the true value in 0/10.** The estimation is not merely imprecise but **biased.** Even the best, Q3 PACC, has an error of +0.4201 and a recovery of -6.0%.

#### DICTrank's positive recovery looks like a side effect of underestimation

**For DICTrank 3 estimators give a positive recovery** - Q3, Q7, Q9. But **all 3 of them got the prevalence wrong downwards** (error from -0.0886 to -0.1522). §23 has already shown something: getting the prevalence wrong downwards makes ECE lower **than oracle's**. Here too, Q3's post-correction ECE of 0.2210 is in fact below the oracle prior-shift correction's 0.2438. **So this recovery may not be the estimation succeeding but a side effect of underestimation.**

**And those estimators are not identified.** The pi interval is [Q9, 0.0189] for 1.0000 and [Q2, 0.0000] for 1.0000, which is effectively no information. They landed low in one draw, and this material cannot say where the same procedure would go on another sample.

#### Three things to state alongside

1. **Q3 PACC and Q7 BBSE-soft are algebraically the same estimator in a binary problem.** Their values agreeing is not an error but an implementation check. So the distinct estimators number nine, not ten.
2. **Two implementations under the name BBSE differ greatly.** P3 in §10.2 solves the joint confusion matrix P(yhat, y), while Q6 here uses the conditional rates (CC-FPR)/(TPR-FPR). The estimates diverge by 0.19 / 0.11 (§10.2's determinant is 0.0802 / 0.0050, nearly singular). **That two reasonable implementations diverge that far is itself evidence that prior estimation is unstable on this task.**
3. **Q4 (EM on all the training data) reproduces §10.2's P2 to the decimal** (difference 0.0000). A confirmation that the same sorting and the same calibration-set design were used. If it does not reproduce, the script flags it on the spot.

### 10.4 Removing the arbitrariness from the point estimates of §10 and §11 - 50 simultaneous randomisations

§9.6 showed how much the arbitrary choices move the numbers, as a **spread**. Writing the spread down and detaching the point estimates themselves from the arbitrariness are different things. The numbers in the tables of §10 and §11 are still **one realisation** fixed by a single sort function. So all three arbitrary choices are randomised **at once** over 50 repeats, and their mean used as the new point estimate. A mean does not depend on the arbitrary choice.

Three things are varied together - (1) the calibration-set assignment of the boundary-year ties, (2) the fit-set row order, and (3) **the row order of the model trained on all the data**. (3) is included because the recovery's denominator (A - E) comes from the model trained on all the data. Varying only the numerator and fixing the denominator measures half of the recovery's arbitrariness. The seed is fixed per repeat (42 + 7000 + repeat number), so an interrupted run resumes at the same values. The calibration-set size is as in §10 (25% of the training set, 160 for DILIrank / 163 for DICTrank).

| Dataset | Quantity | Mean | SD | 2.5-97.5 percentile | Min-max over 50 repeats | Current §10/§11 value | Where the current value sits |
|---|---|---|---|---|---|---|---|
| DILIrank | A uncorrected ECE | **0.4419** | 0.0076 | 0.4295–0.4557 | 0.4293–0.4577 | 0.4466 | +0.6 SD |
| DILIrank | A' ECE with the calibration set excluded | **0.4596** | 0.0051 | 0.4510–0.4690 | 0.4504–0.4695 | 0.4577 | -0.4 SD |
| DILIrank | B Platt ECE | **0.4223** | 0.0048 | 0.4130–0.4312 | 0.4112–0.4362 | 0.4147 | -1.6 SD |
| DILIrank | C Isotonic ECE | **0.4280** | 0.0066 | 0.4156–0.4388 | 0.4125–0.4417 | 0.4085 | -3.0 SD |
| DILIrank | D prior ECE | **0.2966** | 0.0099 | 0.2824–0.3156 | 0.2766–0.3285 | 0.2959 | -0.1 SD |
| DILIrank | E Oracle bound ECE | **0.0446** | 0.0162 | 0.0198–0.0869 | 0.0160–0.0912 | 0.0482 | +0.2 SD |
| DILIrank | B recovery (%) | **4.89** | 2.38 | 0.66–8.77 | 0.14–9.63 | 8.01 | +1.3 SD |
| DILIrank | C recovery (%) | **3.46** | 2.44 | -0.91–8.16 | -1.10–10.83 | 9.58 | +2.5 SD |
| DILIrank | D recovery (%) | **36.64** | 3.06 | 30.63–42.37 | 29.65–44.39 | 37.82 | +0.4 SD |
| DILIrank | conformal 90% coverage | **0.6699** | 0.0305 | 0.6168–0.7229 | 0.5897–0.7436 | 0.7372 | +2.2 SD |
| DILIrank | conformal 80% coverage | **0.4897** | 0.0133 | 0.4679–0.5128 | 0.4679–0.5192 | 0.4808 | -0.7 SD |
| DILIrank | AUROC (uncorrected) | **0.6463** | 0.0085 | 0.6325–0.6637 | 0.6300–0.6696 | 0.6603 | +1.6 SD |
| DICTrank | A uncorrected ECE | **0.2720** | 0.0064 | 0.2608–0.2829 | 0.2584–0.2882 | 0.2726 | +0.1 SD |
| DICTrank | A' ECE with the calibration set excluded | **0.2945** | 0.0070 | 0.2809–0.3053 | 0.2796–0.3160 | 0.2942 | -0.0 SD |
| DICTrank | B Platt ECE | **0.1741** | 0.0046 | 0.1650–0.1829 | 0.1627–0.1833 | 0.1679 | -1.3 SD |
| DICTrank | C Isotonic ECE | **0.1829** | 0.0063 | 0.1688–0.1940 | 0.1662–0.1993 | 0.1739 | -1.4 SD |
| DICTrank | D prior ECE | **0.2270** | 0.0082 | 0.2131–0.2424 | 0.2085–0.2438 | 0.2438 | +2.1 SD |
| DICTrank | E Oracle bound ECE | **0.0323** | 0.0116 | 0.0154–0.0537 | 0.0154–0.0591 | 0.0234 | -0.8 SD |
| DICTrank | B recovery (%) | **40.89** | 3.18 | 36.31–48.24 | 35.18–49.28 | 41.99 | +0.3 SD |
| DICTrank | C recovery (%) | **37.20** | 3.51 | 32.78–44.42 | 29.14–46.04 | 39.60 | +0.7 SD |
| DICTrank | D recovery (%) | **18.83** | 3.66 | 12.81–25.77 | 12.32–27.37 | 11.55 | -2.0 SD |
| DICTrank | conformal 90% coverage | **0.8168** | 0.0158 | 0.7903–0.8456 | 0.7790–0.8502 | 0.8240 | +0.5 SD |
| DICTrank | conformal 80% coverage | **0.6942** | 0.0152 | 0.6667–0.7257 | 0.6629–0.7303 | 0.6966 | +0.2 SD |
| DICTrank | AUROC (uncorrected) | **0.6122** | 0.0083 | 0.5969–0.6262 | 0.5929–0.6265 | 0.6045 | -0.9 SD |

Three things to note.

1. **The current numbers of §10 and §11 are not outliers.** 24 of the 22 compared sit inside the min-max range over 50 repeats. 2 fall outside it.
   - DILIrank C Isotonic ECE - current 0.4085, range over 50 repeats 0.4125-0.4417 (mean 0.4280). It is lower than the range. The current table is on the **optimistic** side of the mean.
   - DICTrank D recovery (%) - current 11.55, range over 50 repeats 12.32-27.37 (mean 18.83). It is lower than the range. The current table is on the **conservative** side of the mean.

   For the ECE family smaller is better and for recovery, coverage and AUROC larger is better, so the direction is read on that basis. The entries outside the range fall on **both the optimistic and the conservative side** - meaning this is not a realisation tilted one way.

2. **The conclusions hold in all 50 repeats.** The conformal 90% coverage is short of nominal in DILIrank 50/50 and DICTrank 50/50 repeats, and the Platt recovery inside the training set is below 100% in DILIrank 50/50 and DICTrank 50/50. If it reversed even once, that count would be printed here instead.

3. **That the two datasets' recommendations differ is also not a product of the arbitrary choices.** The best of B, C and D is the **same** for both datasets in 0/50 repeats. For DILIrank it is prior-shift correction 50/50 and for DICTrank Platt 46/50, Isotonic 4/50. **DICTrank's recommendation is not unanimous, however** - of the two deployable methods (B and C), Isotonic wins in 4 repeats. The two methods' ECE values are close (mean 0.1741 against 0.1829). The basis on which §10 wrote that "no single recommendation can be made" is confirmed here in all 50 repeats.

**The form to use in the text.** DILIrank Platt recovery 4.9% [0.7, 8.8], conformal 90% coverage 0.6699 [0.6168, 0.7229]. DICTrank Platt recovery 40.9% [36.3, 48.2], conformal 90% coverage 0.8168 [0.7903, 0.8456]. The brackets are the 2.5-97.5 percentile over 50 repeats. The tables of §10 and §11 keep their single realisation (which corresponds one-to-one with the reproduction steps), and the values with the arbitrariness removed are read here.

### 10.5 Was the conclusion reached on only two calibrators - four more were added

§10 tested recalibration with three methods: Platt, Isotonic and the prior shift. A referee who knows the calibration literature asks at once - **was recalibration declared not to work after trying only two calibrators.** So four more were added. Beta calibration (Kull 2017) uses log p and log(1-p) separately and bends the two ends of the probability scale separately. Venn-ABERS (Vovk 2014) puts Isotonic inside a conformal frame, and since this paper already uses conformal in §11 it is the most natural complement. Temperature scaling uses a single slope on the logit. The last is a composite that **chains** §10's B and D.

The split, model, calibration set and recovery definition are as in §10. Recomputing B, C, A and E, the largest difference against §10 is 0.0e+00, so the split is right.

**This comparison once gave 3.6e-05, and that is what found a code defect.** The difference was first written down as "lbfgs reaches a different solution from run to run", which was wrong. `src/diff_ladder.py` ran the two paths side by side in one process and compared fifteen stages bit for bit, and the place they parted was **the logit's dtype** - XGBoost's `predict_proba` returns float32, and §10's `to_logit` did not cast it, so **the Platt fit happened in single precision**. The effect was concentrated in the DICTrank Platt row - of the 431 cells that changed, 35 change in the fourth decimal place and **all of them are in that row** (`results/precision_fix_20261020.csv`). ECE agreed to four places (0.1679) but **the calibration slope parted into 0.3061 and 0.3061, so §10's table and this section's table were writing the same value differently.** Because each table was only checked against its own result file, the verifiers did not catch it either.

Three things were fixed. (1) A float64 cast was added in the seven functions that compute the logit and the calibration slope (`recalibration.to_logit` and `calib_line`, `recalibration_sensitivity.logit`, `tiebreak_sensitivity.to_logit`, `_shared.calib_slope`, `prevalence_control.calib_slope`, `robustness.calib_slope` - all scripts from before 10-04; the ones added afterwards were float64 from the start). (2) Check [1d] was added to `check_determinism.py` to confirm every time that the same float32 value and that value widened in advance give **bit-identical results**. (3) This section's comparison was widened from the one ECE column to four columns - ECE, slope, AUROC and mean prediction - because looking at one column misses a disagreement like this.

**2026-10-21: there was an eighth.** The 10-20 fix searched for the duplicates **by name** - the four names `to_logit`, `logit`, `calib_slope` and `calib_line`. `calibration.py`'s `calib_slope_intercept` does the same logit fit under a different name, so it was not caught by that list, and it did have no cast. On 10-21 it was found by sweeping **every function whose body contains a logit transform**, not by name. This function builds §4's calibration table (`results/calibration_results.csv`), and that table is the source of the calibration slope in the text. Two things were done - the cast was added, making it bit-identical to `_shared.calib_slope`, and [1c] was widened to compare **aliased duplicates under different names** as well (the last two rows of §3.1's table). 8 cells changed across the fix and all of them are calibration slopes and intercepts. Of those, 0 change in the fourth decimal place and the largest difference is 4e-06 - **nothing moved at all in the places written into the text** (`results/precision_fix_20261021.csv`). That does not mean the defect was harmless, but that the fact that the same quantity was being written differently in two places was something to fix regardless of the size of the numbers.
| Dataset | Calibrator | ECE | ECE 95% CI | Recovery | AUROC | Calibration slope | Mean predicted probability |
|---|---|---|---|---|---|---|---|
| DILIrank | B. Platt (reproducing §10) | 0.4147 | [0.3456, 0.4844] | 8.0% | 0.6559 | 0.4983 | 0.7082 |
| DILIrank | C. isotonic (reproducing §10) | 0.4085 | [0.3367, 0.4836] | 9.6% | 0.6403 | 0.1093 | 0.7041 |
| DILIrank | F. temperature scaling | 0.3968 | [0.3306, 0.4660] | 12.5% | 0.6559 | 0.4553 | 0.6837 |
| DILIrank | G. beta calibration | 0.4200 | [0.3521, 0.4895] | 6.7% | 0.6559 | 0.4491 | 0.7072 |
| DILIrank | H. Venn-ABERS (midpoint) | 0.4052 | [0.3331, 0.4760] | 10.4% | 0.6531 | 0.4468 | 0.6995 |
| DILIrank | I. Platt then prior shift | 0.1476 | [0.1092, 0.2315] | 75.0% | 0.6559 | 0.4984 | 0.4370 |
| DICTrank | B. Platt (reproducing §10) | 0.1679 | [0.1152, 0.2258] | 42.0% | 0.6131 | 0.8962 | 0.7801 |
| DICTrank | C. isotonic (reproducing §10) | 0.1739 | [0.1206, 0.2328] | 39.6% | 0.6153 | 0.0782 | 0.7881 |
| DICTrank | F. temperature scaling | 0.1475 | [0.1037, 0.2077] | 50.2% | 0.6131 | 0.5292 | 0.7418 |
| DICTrank | G. beta calibration | 0.1640 | [0.1086, 0.2194] | 43.6% | 0.6118 | 0.7710 | 0.7782 |
| DICTrank | H. Venn-ABERS (midpoint) | 0.1590 | [0.1059, 0.2171] | 45.6% | 0.6135 | 0.5796 | 0.7732 |
| DICTrank | I. Platt then prior shift | 0.0546 | [0.0293, 0.1191] | 87.5% | 0.6131 | 0.8953 | 0.6344 |

Three things to read.

1. **No new calibrator significantly beats the existing ones.** DILIrank has an existing best of isotonic (ECE 0.4085, recovery 9.6%) against a new best of temperature (0.3968, 12.5%), so the intervals overlap. DICTrank has an existing best of Platt (ECE 0.1679, recovery 42.0%) against a new best of temperature (0.1475, 50.2%), so the intervals overlap. So §10's conclusion is **not a product of the choice of calibrator.** Comparing point estimates alone it looks lower, but the ECE bootstrap intervals overlap, so it cannot be written as "better".

2. **Temperature scaling beating Platt was the opposite of what was expected, and the reason connects to §10.2.** Temperature scaling fixes the intercept at 0, so it was expected not to correct a case where "everything is pushed one way", but its ECE is lower than Platt's on both datasets (0.3968 against 0.4147, 0.1475 against 0.1679). The reason is the opposite - Platt learns **an intercept suited to the training era's prevalence** on the calibration set inside the training set and carries it to the held-out set, and that intercept being wrong is what does the harm. Fixing the intercept keeps that wrong intercept out. So the very reason recalibration inside the training set works poorly is the **intercept**.

3. **What is missing is a single number.** Pushing the intercept again with the held-out prevalence after Platt inside the training set brings the recovery to 75.0% / 87.5% - higher than any prescription this paper produced, and higher than §10's D on its own (37.8% / 11.5%). But this composite **needs the held-out prevalence** and so cannot be deployed. What §10.2 and §10.3 showed is exactly that this one number cannot be estimated without labels. **This section raises the value of that negative result** - because it means what is missing is neither the model nor the calibrator but a single parameter.

**Venn-ABERS's interval width** averages 0.0559 / 0.0529. It is narrow - the interval does not widen even with calibration sets of 160 and 163. So §10's failure to recover is not because the calibration set is small.

---

## 11. Split conformal prediction

Whether a procedure that guarantees coverage without a distributional assumption keeps that guarantee under the time split was checked. The calibration set is the same window inside the training set as in §10.

| Dataset | Target | Marginal coverage random | Marginal coverage time split | Positive class | Negative class | Mean prediction-set size |
|---|---|---|---|---|---|---|
| DILIrank | 90% | 0.9074 | **0.7372** | 0.9533 → 0.9583 | 0.8417 → **0.6389** | 1.5913 → 1.4936 |
| DILIrank | 80% | 0.8099 | **0.4808** | 0.8895 → 0.9167 | 0.6967 → **0.2870** | 1.3026 → 1.0385 |
| DICTrank | 90% | 0.8991 | **0.8240** | 0.9823 → 0.9939 | 0.6962 → **0.5534** | 1.4719 → 1.4307 |
| DICTrank | 80% | 0.8069 | **0.6966** | 0.9391 → 0.9878 | 0.4836 → **0.2330** | 1.1893 → 1.1536 |

**The guarantee is almost kept on the random split and breaks on the time split.** Strictly speaking the random coverage at DICTrank's 90% target is 0.8991, which is 0.0009 below nominal - a size that comes out of a finite sample, and not comparable with the time split's shortfall. The marginal coverage on the random side matches nominal (0.90 / 0.80) almost exactly, while on the time split it falls far short, at DILIrank 0.7372 / 0.4808 and DICTrank 0.8240 / 0.6966.

**The shortfall is concentrated in the negative class.** The positive-class coverage in fact rises under the time split (because the model pushes everything towards the positive side), while the negative class collapses from DILIrank 0.8417 to 0.6389 and DICTrank 0.6962 to 0.5534. In toxicity prediction, under-covering the negative class is **a failure in the direction of being unable to call a safe drug safe**, and it makes useful drugs get discarded at the screening stage.

> split conformal theoretically guarantees **marginal coverage** only. The per-class coverage in the table above is descriptive rather than guaranteed, so it has to be written as "the marginal guarantee broke and the shortfall concentrated in the negative class" rather than "the per-class guarantee broke".

**The empty-set rate is not "0 under every condition".** 1 of the eight cells are not 0 - DICTrank target 80% random 0.003 / time split 0.000. Every other cell is 0, and **all four cells on the time-split side are 0**. An empty set arises when neither class clears the nonconformity threshold, so on the time split, where the probabilities are pushed towards the positive side, it does not occur, and it occurs in the random control instead.

**The per-class coverage in this section carries no guarantee** - what marginal split conformal guarantees is the overall coverage alone. The result of measuring again with a procedure that attaches a guarantee per class is in §11.1.

### 11.1 With a per-class guarantee attached - label-conditional (Mondrian) conformal

The per-class coverage in §11 carries no guarantee. What marginal split conformal guarantees is the overall coverage alone, and the per-class numbers are descriptive. Measuring again with a procedure that carries a guarantee is what allows the claim "it broke per class as well". That procedure is **label-conditional conformal** (Mondrian conformal) - the calibration set is split by true label and a quantile taken separately for each class. The true label need not be known at prediction time, because for each candidate label y it is enough to compare against that y's quantile.

Below, p_y(x) is the probability the model gives label y to compound x.

| Procedure | Condition for putting label y in the prediction set | Where the quantile is taken | Guarantee |
|---|---|---|---|
| marginal (§11) | 1 - p_y(x) <= q | the whole calibration set | overall coverage >= 1 - alpha |
| Mondrian (this section) | 1 - p_y(x) <= q_y | the calibration set whose true label is y | **per-class** coverage >= 1 - alpha |

**This is not a simple complement.** Label-conditional conformal uses only exchangeability within a class, so **the per-class guarantee survives however much P(y) changes**. That is, it is valid under arbitrary label shift. This data's positive rate falls from 0.6547 / 0.7699 in the training set to 0.3077 / 0.6142 in the held-out set (§2.3). So this section closes limitation 5 and asks one more thing - **is §11's coverage collapse explained by label shift.** If Mondrian recovers nominal coverage it is explained, and if it does not, there is a component that does not reduce to label shift.

There are three splits. **A** is the same time split as §11, **B** is a size-matched random split over 20 repeats (a baseline where exchangeability holds), and **C** subsamples B's held-out set to the time-split held-out positive rate. C has no covariate shift and only P(y) changes - a **pure label-shift mock-up** and at the same time a confirmation that the implementation is right. The marginal time split reproduces §11's numbers exactly (all four cells differing by 0.00e+00). If it does not reproduce, the script flags it on the spot.

| Dataset | Target | Split | Method | Overall coverage | Positive | Negative | Mean set size | Positive z | Negative z |
|---|---|---|---|---|---|---|---|---|---|
| DILIrank | 90% | A. time split | marginal | 0.7372 | 0.9583 | 0.6389 | 1.49 | +1.35 | -9.05 |
| DILIrank | 90% | A. time split | Mondrian | 0.8654 | 0.9167 | 0.8426 | 1.60 | +0.38 | -1.99 |
| DILIrank | 90% | B. random | marginal | 0.9087 ± 0.0279 | 0.9531 | 0.8450 | 1.59 | — | — |
| DILIrank | 90% | B. random | Mondrian | 0.9186 ± 0.0333 | 0.9136 | 0.9255 | 1.65 | — | — |
| DILIrank | 90% | C. random + positive rate matched | marginal | 0.8786 ± 0.0417 | 0.9542 | 0.8450 | 1.61 | — | — |
| DILIrank | 90% | C. random + positive rate matched | Mondrian | 0.9202 ± 0.0398 | 0.9080 | 0.9255 | 1.63 | — | — |
| DILIrank | 80% | A. time split | marginal | 0.4808 | 0.9167 | 0.2870 | 1.04 | +2.02 | -13.33 |
| DILIrank | 80% | A. time split | Mondrian | 0.7628 | 0.8333 | 0.7315 | 1.38 | +0.58 | -1.78 |
| DILIrank | 80% | B. random | marginal | 0.8151 ± 0.0336 | 0.8907 | 0.7091 | 1.32 | — | — |
| DILIrank | 80% | B. random | Mondrian | 0.8266 ± 0.0310 | 0.8233 | 0.8314 | 1.38 | — | — |
| DILIrank | 80% | C. random + positive rate matched | marginal | 0.7654 ± 0.0512 | 0.8922 | 0.7091 | 1.34 | — | — |
| DILIrank | 80% | C. random + positive rate matched | Mondrian | 0.8267 ± 0.0368 | 0.8162 | 0.8314 | 1.36 | — | — |
| DICTrank | 90% | A. time split | marginal | 0.8240 | 0.9939 | 0.5534 | 1.43 | +4.01 | -11.73 |
| DICTrank | 90% | A. time split | Mondrian | 0.9213 | 0.9573 | 0.8641 | 1.76 | +2.45 | -1.22 |
| DICTrank | 90% | B. random | marginal | 0.9062 ± 0.0277 | 0.9827 | 0.7020 | 1.48 | — | — |
| DICTrank | 90% | B. random | Mondrian | 0.9195 ± 0.0318 | 0.9216 | 0.9128 | 1.70 | — | — |
| DICTrank | 90% | C. random + positive rate matched | marginal | 0.8734 ± 0.0390 | 0.9809 | 0.7020 | 1.50 | — | — |
| DICTrank | 90% | C. random + positive rate matched | Mondrian | 0.9201 ± 0.0361 | 0.9247 | 0.9128 | 1.70 | — | — |
| DICTrank | 80% | A. time split | marginal | 0.6966 | 0.9878 | 0.2330 | 1.15 | +6.01 | -14.39 |
| DICTrank | 80% | A. time split | Mondrian | 0.8464 | 0.8720 | 0.8058 | 1.55 | +2.30 | +0.15 |
| DICTrank | 80% | B. random | marginal | 0.8182 ± 0.0337 | 0.9466 | 0.4787 | 1.21 | — | — |
| DICTrank | 80% | B. random | Mondrian | 0.8219 ± 0.0313 | 0.8231 | 0.8177 | 1.42 | — | — |
| DICTrank | 80% | C. random + positive rate matched | marginal | 0.7657 ± 0.0407 | 0.9458 | 0.4787 | 1.22 | — | — |
| DICTrank | 80% | C. random + positive rate matched | Mondrian | 0.8265 ± 0.0359 | 0.8321 | 0.8177 | 1.42 | — | — |

z is given for the time split (one run) only - it is a one-sided value against the coverage's binomial standard error sqrt(target(1-target)/n), and a large negative value means it falls short of nominal. For the controls, the overall coverage over 20 repeats is given with its standard deviation.

There is an order to read it in.

1. **Under B (the exchangeable baseline) Mondrian keeps nominal coverage per class** - DILIrank 90% positive 0.9136 · negative 0.9255, DILIrank 80% positive 0.8233 · negative 0.8314, DICTrank 90% positive 0.9216 · negative 0.9128, DICTrank 80% positive 0.8231 · negative 0.8177. A confirmation that the guarantee works.

2. **Under C (pure label shift) only the marginal procedure moves.** The only thing that changes from B to C is the held-out positive rate, and yet the overall coverage falls by 0.0301–0.0525 under the marginal procedure while it moves by only 0.0046 or below under Mondrian. The reason is right there in the table's per-class columns - **per-class coverage is not affected by label shift** (subsampling does not change the distribution within a class). What label shift changes is the mixing ratio of the two classes' coverages. Under the marginal procedure the per-class coverage is tilted one way, so a change in the mixing ratio collapses the whole, while Mondrian keeps nominal coverage in each class and so stays at or above nominal overall **at any mixing ratio**.

3. **So A (the time split) is read next.** There are 2 cells below nominal (on the uncorrected one-sided z) - DILIrank target 90% negative class 0.8426 (n=108, z=-1.99), DILIrank target 80% negative class 0.7315 (n=108, z=-1.78). **Cells remain whose coverage does not recover even with a label-conditional guarantee attached, and that shortfall does not reduce to label shift.** This z does not survive the FDR correction, however (§15.2) - so this claim is made on **the size of the shortfall** and not used as a significance claim.

   What matters is that the shortfall remains **in DILIrank only**. In DICTrank, Mondrian is not significantly below nominal in either class. So DICTrank's coverage collapse is explained by label shift and the marginal procedure's class tilt, while DILIrank's collapse has a component left that is not explained by those. This runs in the same direction as §33's conclusion (the time split is worse even at the same amount of shift - there is a component specific to the time axis), and they even agree on which of the two datasets that component shows up in.

4. **The price is the prediction-set size.** Under the time split, Mondrian increases the set size by 0.11–0.40 (DILIrank 90% 1.49 → 1.60, DILIrank 80% 1.04 → 1.38, DICTrank 90% 1.43 → 1.76, DICTrank 80% 1.15 → 1.55). It is because the negative class's quantile rises as far as 0.9895, so almost every compound comes in as "possibly negative". The empty-set rate is 0.0000 in all eight cells.

**Two limitations of this section.** First, A's z of -1.99, -1.78 is close to the boundary - there are only 108 / 103 negative held-out compounds, and since the same data is used twice, at the 90% and 80% targets, the two tests are not independent. Second, **putting this z into §15.2's family and applying the FDR correction leaves none of Mondrian's eight cells significant** (smallest q 0.0575). What was at the boundary before the correction does not survive it. So this section's evidence is used as **the effect size** (DILIrank's negative-class coverage shortfall of 0.0574–0.0685, in the same direction at both targets) and z is used only in support.

---

## 12. Controlling for label censoring

A recently approved drug has had a short market exposure and its toxicity may not have been reported yet. If so, some of the held-out negative labels are not "safe" but "not yet known", and the performance loss could be due to immature labels rather than distribution shift.

**Evidence that censoring is real** - the shorter the exposure, the lower the positive rate.

| Dataset | 0–7 years | 8–11 years | 12–15 years | 16–25 years | 26–100 years |
|---|---|---|---|---|---|
| DILIrank positive rate | 14.0% (n=57) | 28.6% (n=49) | 52.0% (n=50) | 67.7% (n=124) | 64.9% (n=516) |
| DICTrank positive rate | 59.3% (n=150) | 61.8% (n=89) | 77.2% (n=57) | 78.4% (n=148) | 76.1% (n=472) |

The bands' approval-year ranges are 2018-2025 · 2014-2017 · 2010-2013 · 2000-2009 · 1939-1999 for DILIrank and 2016-2023 · 2012-2015 · 2008-2011 · 1998-2007 · 1939-1997 for DICTrank - the label observation ends in 2025 and 2023 respectively, so the same exposure length corresponds to a different year range.

**Check the sum of the band n's first.** DILIrank comes to 796, exactly the analysis set's 796, but **DICTrank comes to only 916, which is 919 short of its analysis set's 3.** The exposure length is defined as `label observation end year - approval year`, and DICTrank's observation ends in 2023 while 3 compounds are recorded with an approval year later than that, so their exposure length is negative and they fall into no band of 0 years or more. Those compounds are AMANTADINE(2024) · NILOTINIB(2025) · SELUMETINIB(2025). 2 of them (AMANTADINE · NILOTINIB) are **the same compounds as §16.1's approval-year correction candidates**, so this omission should be read not as an analysis error but as another trace of the approval-year assignment error.

Three controls were applied. **(1)** cut the short-exposure drugs out of the held-out set and re-evaluate, **(2)** weight the negative labels' reliability in proportion to the observation period (positives always 1.0), **(3)** cut the training and held-out sets on the same criterion at once for a fair comparison.

| Dataset | Condition | Held-out n | Positive rate | AUROC | Gap against random | Against the baseline |
|---|---|---|---|---|---|---|
| DILIrank | reference (all) | 156 | 0.3077 | 0.6476 | +0.0944 | reference |
| DILIrank | cut>=8 years | 99 | 0.4040 | 0.6585 | +0.0835 | +0.0109 |
| DILIrank | cut>=10 years | 76 | 0.4474 | 0.6653 | +0.0767 | +0.0177 |
| DILIrank | cut>=12 years | 50 | 0.5200 | 0.6699 | +0.0721 | +0.0223 |
| DILIrank | weight tau=5 | 156 | 0.3077 | 0.6472 | +0.0948 | -0.0004 |
| DILIrank | weight tau=8 | 156 | 0.3077 | 0.6482 | +0.0937 | +0.0007 |
| DILIrank | weight tau=10 | 156 | 0.3077 | 0.6497 | +0.0923 | +0.0021 |
| DILIrank | weight tau=15 | 156 | 0.3077 | 0.6500 | +0.0920 | +0.0024 |
| DILIrank | two-sided cut>=10 years | 76 | 0.4474 | 0.6653 | +0.1059 | -0.0115 |
| DICTrank | reference (all) | 267 | 0.6142 | 0.6198 | +0.0882 | reference |
| DICTrank | cut>=8 years | 114 | 0.6316 | 0.5909 | +0.1171 | -0.0289 |
| DICTrank | cut>=10 years | 65 | 0.7231 | 0.6147 | +0.0934 | -0.0052 |
| DICTrank | weight tau=5 | 267 | 0.6142 | 0.6219 | +0.0862 | +0.0020 |
| DICTrank | weight tau=8 | 267 | 0.6142 | 0.6156 | +0.0924 | -0.0042 |
| DICTrank | weight tau=10 | 267 | 0.6142 | 0.6158 | +0.0922 | -0.0040 |
| DICTrank | weight tau=15 | 267 | 0.6142 | 0.6131 | +0.0949 | -0.0067 |
| DICTrank | two-sided cut>=10 years | 65 | 0.7231 | 0.6147 | +0.1111 | -0.0229 |

**Censoring explains part of the gap in DILIrank and does not explain it in DICTrank.** With the exposure cut hardest, DILIrank's gap shrinks by 0.0944, from 0.0721 to 23.6%. By contrast **DICTrank's grows by 0.0882, from 0.0934 to 5.9%** - the gap widens as more is cut, so there is no share explained by censoring. Writing "the gap shrinks in both datasets" is not true. **Under no condition does the gap reach 0.**

**Weighting the negatives barely changes the gap** - varying tau over 5, 8, 10 and 15 years moves the gap by at most 0.0067 from the baseline (exactly 0.006729). Writing "within 0.0067" from the rounded four digits is wrong at the boundary, so do not attach an inequality. The direction differs by dataset - for DILIrank a larger tau shrinks the gap slightly and for DICTrank it grows it slightly. If censoring were a problem at the level of label reliability, this weighting should have removed the effect, and it did not.

**Cutting the training set as well makes the gap larger** - under the both-sides truncation it is 0.1059 for DILIrank and 0.1111 for DICTrank, above the baseline (0.0944 / 0.0882). That a control in the direction of removing censoring **strengthens** the effect means censoring is not the main cause.

### 12.1 The censoring controls repeated on ECE

The table above looks at AUROC only. The same controls were repeated on ECE and the Brier decomposition (against the prevalence-matched control).

| Dataset | Condition | n | Positive rate | ECE | ECE ratio | Calibration share |
|---|---|---|---|---|---|---|
| DILIrank | T. time split (reference) | 156 | 0.3077 | 0.4384 | 1.75 | 83.1% |
| DILIrank | A1 exposure>=8 years | 99 | 0.4040 | 0.3615 | 1.75 | 73.6% |
| DILIrank | A1 exposure>=10 years | 76 | 0.4474 | 0.3266 | 1.74 | 61.8% |
| DILIrank | A1 exposure>=12 years | 50 | 0.5200 | 0.3136 | 1.58 | 45.1% |
| DILIrank | A2 two-sided cut>=10 years | 76 | 0.4474 | 0.3266 | 1.51 | 55.0% |
| DICTrank | T. time split (reference) | 267 | 0.6142 | 0.2702 | 1.48 | 62.3% |
| DICTrank | A1 exposure>=8 years | 114 | 0.6316 | 0.2856 | 1.50 | 50.8% |
| DICTrank | A1 exposure>=10 years | 65 | 0.7231 | 0.2078 | 1.28 | 3.5% |
| DICTrank | A2 two-sided cut>=10 years | 65 | 0.7231 | 0.2078 | 1.20 | -7.5% |

**For DILIrank, label maturity does not explain the ECE ratio** - the ratio is 1.51-1.75, almost the same as the baseline (1.75). **For DICTrank the possibility of a contribution remains** - under the exposure >=10 years condition the calibration share falls as far as 3.5% and goes negative under the both-sides truncation (meaning the discrimination side got worse). But that condition's held-out set has only 65 compounds, so **it cannot be settled on this sample.**

### 12.2 Reversing the time axis - the head-on control for the censoring hypothesis

All three controls of §12 go in the direction of "removing immature labels from the held-out set", so they cannot refute the censoring hypothesis. **Reversing it parts them head-on** - training on post-2010 and validating on pre-2010 makes the held-out set mature labels observed over decades. If censoring were the cause, the calibration should not collapse in this direction. The controls are the same R1, R2 and R3 design as §8, over 200 repeats.

| Dataset | Direction | Setting | Train n | Held-out n | AUROC | ECE | Calibration slope | ECE ratio | Calibration share | Valid repeats | p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DILIrank | forward (reference) | T. time split | 640 | 156 | 0.6476 | 0.4384 | 0.2700 | — | — | — | — |
| DILIrank | reverse | T. time split | 156 | 640 | 0.5635 | 0.4857 | 0.1331 | — | — | — | — |
| DILIrank | reverse | R1. random (standard) | 156 | 640 | 0.6341 | 0.1990 | 0.2406 | **2.44** | 95.0% | 200/200 | 0.0050 |
| DILIrank | reverse | R2. random + held-out rate matched | 156 | 573 | 0.6342 | 0.1911 | 0.2423 | **2.54** | 95.5% | 200/200 | 0.0050 |
| DILIrank | reverse | R3. random + train and held-out rates matched | 156 | 583 | 0.5948 | 0.3916 | 0.1745 | **1.24** | 96.0% | 40/200 | 0.0244 |
| DICTrank | forward (reference) | T. time split | 652 | 267 | 0.6198 | 0.2702 | 0.2223 | — | — | — | — |
| DICTrank | reverse | T. time split | 267 | 652 | 0.6284 | 0.2060 | 0.2384 | — | — | — | — |
| DICTrank | reverse | R1. random (standard) | 267 | 652 | 0.6542 | 0.1589 | 0.2714 | **1.30** | 86.1% | 200/200 | 0.0100 |
| DICTrank | reverse | R2. random + held-out rate matched | 267 | 614 | 0.6529 | 0.1443 | 0.2686 | **1.43** | 91.1% | 200/200 | 0.0050 |
| DICTrank | reverse | R3. random + train and held-out rates matched | 267 | 614 | 0.6462 | 0.1821 | 0.2517 | **1.13** | 76.0% | 200/200 | 0.1294 |

**The calibration collapses in the reverse direction too.** The reverse ECE is 0.4857 for DILIrank and 0.2060 for DICTrank, and the ratio against the size-matched control is 2.44 / 1.30 (p = 0.0050 / 0.0100). The held-out set is drugs approved 1939-2009, so **it cannot be explained by immature labels.** The calibration share is 95.0% / 86.1%, in fact above the forward R1 (85.8% / 80.7%).

**Three things must be stated together.**

1. **Under the strictest control (R3) the two datasets part.** DILIrank is significant with a ratio of 1.24 and p = 0.0244, but **DICTrank is not, with a ratio of 1.13 and p = 0.1294** (25/200 exceeding). The reverse-direction evidence is weaker than the forward one (§8's R3 at 0.0050 / 0.0348).
2. **DILIrank R3's valid repeats number 40, not 200.** R3 has to match the control's training positive rate to the reverse training set's (= the forward held-out set's) 0.3077, and pulling it down that far from the overall rate of 0.5867 needs so much subsampling that most repeats hit the minimum-sample condition and were discarded. So that p is the bound `1/41 = 0.0244`, a different value from the 200-repeat bound (0.0050). **p must not be cited without stating the number of repeats.**
3. **Do not compare the reverse AUROC with the forward one.** The reverse training set has only 156 / 267 compounds, so the discrimination itself is low (DILIrank 0.5635). The control uses the same training size, so **the ECE ratio is** a fair comparison, but the absolute AUROC is mixed with a sample-size effect.

> This design is the unrealistic setting of "training on the future to predict the past". It must be read only as **a control experiment that parts the censoring hypothesis**, not as a deployment scenario.

---

## 13. Temporal covariate shift

Whether the time split **actually** creates a distribution difference between the training and held-out sets (§13.1-13.2), and whether that difference explains the calibration collapse (§13.3), are separate questions.

### 13.1 Measuring the shift directly - the era classifier

A classifier telling "is this compound post-2010" from structure alone was trained with the same representation and model and its 5-fold CV AUC taken. 0.5 means the training and held-out sets are structurally indistinguishable and 1.0 means they separate completely. The null distribution was built by shuffling the era labels at random, **2,000 times**.

| Dataset | n (post-2010) | Era AUC | Null mean (SD) | Null 2.5-97.5% | At or above the observed value | p | z against the null SD |
|---|---|---|---|---|---|---|---|
| DILIrank | 796 (156) | **0.6835** | 0.5003 (0.0359) | 0.4297–0.5707 | 0/2000 | **0.0005** | 5.11 |
| DICTrank | 919 (267) | **0.7917** | 0.4982 (0.0293) | 0.4394–0.5528 | 0/2000 | **0.0005** | 10.02 |

0 of the 2,000 are at or above the observed value, so p is the Phipson-Smyth bound `1/2001 = 0.0005`. The actual p is smaller. z is (observed - null mean) / null SD and **is not a formal test** - there is no basis for the null distribution being normal, so do not convert it into a p. It shows only the distance that a p pressed against its bound cannot show.

**The control that forestalls the objection "a classifier will hit anything"** - applying the same procedure to a size-matched **random** split's labels gives an AUC of 0.4991 for DILIrank and 0.4924 for DICTrank, at chance level.

**It was confirmed once more with a different permutation design.** Running 1,000 repeats again against a null distribution with the training and held-out n matched gives the same result - the era AUC is the same 0.6835 / 0.7917 as the table above, null mean 0.5004 / 0.4988, z against the null SD 5.13 / 9.96, and 0 / 0 of the 1,000 at or above the observed value. Changing the number of permutations (2,000 -> 1,000) and the null design does not move the conclusion.

### 13.2 Shift at the descriptor level

The era is distinguishable from the six RDKit descriptors alone, without the fingerprint (AUC 0.5951 / 0.6805). The held-out set's medians move in one direction relative to the training set's.

| Descriptor | DILIrank train -> held out (difference) | DICTrank train -> held out (difference) |
|---|---|---|
| MolWt | 336.2 → 441.0 (+104.8) | 340.0 → 450.3 (+110.4) |
| MolLogP | 2.26 → 2.99 (+0.73) | 2.19 → 3.43 (+1.24) |
| TPSA | 75.4 → 98.5 (+23.0) | 76.1 → 96.9 (+20.8) |
| NumHAcceptors | 4 → 6 (+2) | 4 → 6 (+2) |
| NumRotatableBonds | 4 → 6 (+2) | 5 → 6 (+1) |
| NumHDonors | 2 → 2 (+0) | 2 → 2 (+0) |

Recently approved drugs are larger (MolWt +105 / +110), more hydrophobic (MolLogP +0.73 / +1.24), and have more polar surface area (TPSA +23.0 / +20.8). **The distribution shift the time split creates is real at the structural level.**

### 13.3 Are the size of the shift and the calibration collapse connected - they are not

Each held-out molecule's nearest-neighbour Tanimoto similarity to the training set was computed (DILIrank: median 0.2709, mean 0.3398). Similarity below 0.4 (the extrapolation region) accounts for 115/156 (73.7%).

**AUROC rises with similarity in DILIrank only.** DICTrank is not monotone - the AUROC of the most similar band [0.4-0.6) is below that of the middle band [0.3-0.4) (table below).

| Dataset | Similarity band | n | AUROC | ECE |
|---|---|---|---|---|
| DILIrank | [0.0-0.3) | 92 | 0.5429 | 0.4734 |
| DILIrank | [0.3-0.4) | 23 | 0.7105 | 0.5564 |
| DILIrank | [0.4-0.6) | 29 | 0.8571 | 0.3903 |
| DICTrank | [0.0-0.3) | 171 | 0.5665 | 0.2974 |
| DICTrank | [0.3-0.4) | 36 | 0.7565 | 0.2864 |
| DICTrank | [0.4-0.6) | 42 | 0.6346 | 0.3452 |

**This table holds only similarities below 0.6.** The band n's sum to 144 for DILIrank and 249 for DICTrank, which is 156 and 267 short of the held-out sets' 12 / 18 - molecules at similarity 0.6 or above are too few for a band of their own (counting directly in DILIrank gives 12). The "115/156 below 0.4" just above is the sum of the first two bands and is unrelated to this omission. **Adding the per-band n's to match the held-out count does not reconcile.**

**It is not statistically supported, however, and the direction of ECE is opposite between the datasets.** The tests below were run **on DILIrank only** - the same bootstrap and correlation tests were not run on DICTrank, so it must not be written as "it is not supported in either dataset".

| Test | Value | p |
|---|---|---|
| DILIrank AUROC difference, high against low similarity (2,000 bootstrap draws) | +0.0675 (high n=78 0.6557, low n=78 0.5882) | 0.5270 |
| DILIrank similarity against true-class probability, Spearman | rho = +0.1163 | 0.1481 |
| DILIrank **ECE**, high against low similarity | 0.4700 against 0.4227 (**the more similar side is worse**) | — |

In DICTrank the AUROC follows similarity strongly (high 0.7083 against low 0.5250) while the ECE difference is small, 0.2763 against 0.3140.

**So do not join the following two sentences into one.**

- (holds) the time split creates a distribution shift at the structural level - era classifier AUC 0.6835 / 0.7917, against 0.50 at random.
- (**does not hold**) the **size** of that shift explains the **size** of the calibration collapse - split by similarity, the ECE does not follow similarity.

The existence of the shift is established by direct measurement, but the causal chain joining the size of the shift to the size of the calibration collapse cannot be verified with two datasets.

### 13.4 Trend by year window

| Dataset | Approval window | n | Positive rate | AUROC | ECE |
|---|---|---|---|---|---|
| DILIrank | 2010-2013 | 50 | 0.5200 | 0.6699 | 0.3136 |
| DILIrank | 2014-2017 | 49 | 0.2857 | 0.6367 | 0.4385 |
| DILIrank | 2018-2026 | 57 | 0.1404 | 0.7041 | 0.6158 |
| DICTrank | 2010-2013 | 65 | 0.7231 | 0.6147 | 0.2078 |
| DICTrank | 2014-2017 | 82 | 0.5732 | 0.6182 | 0.3162 |
| DICTrank | 2018-2026 | 120 | 0.5833 | 0.6263 | 0.3074 |

**In DILIrank the most recent window has the worst ECE** (0.6158, positive rate 0.1404) - the direction in which the calibration collapses further as time passes. In DICTrank that trend is not clear. No per-window control can be defined, so no ratio was computed and only the absolute ECE trend is reported.

### 13.5 Creating the same shift along an axis other than time - the collapse does not follow the size of the shift

§13.3 was a negative result: the **size** of the shift does not explain the **size** of the calibration collapse. That negative is reinforced with a positive control - three splits that create a distribution shift **without using time** were constructed and the collapse measured on the same scale. The held-out size was matched to the time split's in all of them, and a random control of 200 repeats **matched to that split's own held-out prevalence** (the R2 design of §8) was attached to each split.

| Dataset | Split | Held-out n | Train positive rate | Held-out positive rate | Prevalence shift | Shift AUC | AUROC | ECE | Control ECE | ECE ratio | Calibration share | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DILIrank | T. time split (reference) | 156 | 0.6547 | 0.3077 | -0.3470 | 0.6835 | 0.6476 | 0.4384 | 0.2495 | **1.76** | 83.0% | 0.0050 |
| DILIrank | X1. high molecular weight | 156 | 0.6000 | 0.5321 | -0.0679 | 1.0000 | 0.6889 | 0.1868 | 0.1431 | **1.30** | 50.3% | 0.0746 |
| DILIrank | X2. high logP | 156 | 0.5750 | 0.6346 | +0.0596 | 1.0000 | 0.6592 | 0.1789 | 0.1282 | **1.40** | 48.7% | 0.0348 |
| DILIrank | X3. fingerprint cluster hold-out | 156 | 0.5828 | 0.6026 | +0.0198 | 0.9827 | 0.7195 | 0.1570 | 0.1284 | **1.22** | 113.5% | 0.1741 |
| DILIrank | R. random (reference) | 156 | 0.5984 | 0.5385 | -0.0600 | 0.4761 | 0.7068 | 0.1340 | 0.1410 | **0.95** | -72.1% | 0.5672 |
| DICTrank | T. time split (reference) | 267 | 0.7699 | 0.6142 | -0.1557 | 0.7917 | 0.6198 | 0.2702 | 0.1866 | **1.45** | 62.1% | 0.0050 |
| DICTrank | X1. high molecular weight | 267 | 0.7454 | 0.6742 | -0.0712 | 0.9993 | 0.5528 | 0.2011 | 0.1529 | **1.31** | 50.0% | 0.0249 |
| DICTrank | X2. high logP | 267 | 0.7224 | 0.7303 | +0.0079 | 0.9990 | 0.5901 | 0.1726 | 0.1284 | **1.34** | 44.5% | 0.0299 |
| DICTrank | X3. fingerprint cluster hold-out | 267 | 0.7209 | 0.7341 | +0.0132 | 0.9880 | 0.7081 | 0.1255 | 0.1262 | **0.99** | 13.5% | 0.5075 |
| DICTrank | R. random (reference) | 267 | 0.7117 | 0.7566 | +0.0449 | 0.4532 | 0.6834 | 0.1237 | 0.1190 | **1.04** | 1.0% | 0.4030 |

**The implementation check first.** Row T is the same design as §8's R2, so the ratio has to agree - it is 1.76 / 1.45 here and §8's R2 is 1.76 / 1.45. A cross-check that the new script gives the same values as the existing pipeline.

**The design intent was to "match the amount of shift", and it was not matched. That is stated first.** X1 and X2 are splits cut at a molecular-weight or logP threshold, and because those two descriptors are **in the model's input**, a classifier predicting membership saturates at a shift AUC of 1.0000. X3 (fingerprint cluster) is 0.9827 / 0.9880. Far above the time split's 0.6835 / 0.7917. So this table has to be read as **an upper-bound control that gave a much larger shift, not a matched-shift comparison**.

**The result from that upper-bound control is in fact stronger.** Even with the shift saturated the ratio does not exceed the time split's - the six non-temporal cells' ratios are 0.99-1.40 while the time split is 1.76 / 1.45. X3 in particular has a shift AUC of 0.9827 / 0.9880 and yet a ratio of 1.22 / 0.99, effectively 1. **However large the covariate shift is made, the calibration collapse does not grow in proportion.** That the random split (shift AUC 0.4761 / 0.4532) has a ratio of 0.95 / 1.04, near 1, is a confirmation that this measurement works.

**What the ratio follows is not the shift AUC but the prevalence shift.** Across all 10 cells the Spearman correlation with the ratio is rho = +0.255 for the shift AUC and rho = +0.515 for the absolute prevalence shift (**with only 10 split cells, no significance is claimed for the correlation. Read it as an ordering comparison only**). The cell with the largest prevalence shift (the time split, -0.3470 / -0.1557) also has the largest ratio, and X3, where the prevalence barely moved (+0.0198 / +0.0132), has a ratio near 1. What matters is that this relation remains even though the control matched each split's held-out prevalence - the same phenomenon as the ratio exceeding 1 in §8 even with prevalence controlled by R2 and R3.

**Distinguish the sentences this section supports from the ones it does not.**

- (supported) the calibration collapse is **not proportional to the size of the covariate shift.** Even in a split with the shift saturated, the ratio is below the time split's. The same direction as §13.3's negative result.
- (supported) **the label-distribution (prevalence) shift is more involved** in the time split's collapse. Across the 10 cells the ratio follows the prevalence shift.
- (**not supported**) "there is a factor intrinsic to the time axis" - X1, X2 and X3 are not controls with the amount of shift matched, so no comparison can be made that the time split alone is worse at the same amount of shift. Matching the amount of shift would need a split along an axis absent from the model's input (an external property, say). That was not done on this dataset and is recorded as a limitation.
- (**not supported**) causality. It is an observed correlation over 10 split cells, with two datasets.

> The shift AUC was computed by the same procedure as §13.1's era classifier (same representation, same model, 5-fold CV). Row T's value (0.6835 / 0.7917) can be checked against §13.1's era classifier AUC.

---

## 14. Subgroup analysis (exploratory)

**Every test in this section is a post-hoc exploration, and on §15's three-family split not one is significant after correction.** Grouping the document's 22 tests into a single family, however, makes two significant (DILIrank ATC L and DICTrank MW>500) (§15.1). It depends on which family composition is used, so it must not be written as "not significant under any correction". They are reported as hypothesis-generating observations only.

### 14.1 By ATC therapeutic class

The ATC codes come from a KEGG mapping. The coverage is DILIrank 778/796 (97.7%) and DICTrank 897/919 (97.6%).

| ATC | Description | DILI n | Positive rate | AUROC | DICT n | Positive rate | AUROC |
|---|---|---|---|---|---|---|---|
| A | Alimentary and metabolism | 24 | 20.8% | 0.5684 | 31 | 22.6% | 0.6369 |
| B | Blood | 12 | 25.0% | 0.7778 | 15 | 33.3% | 0.2000 |
| C | Cardiovascular | 11 | 18.2% | 0.5556 | 13 | 84.6% | 0.8636 |
| J | Anti-infectives | 10 | 50.0% | 0.7200 | 22 | 50.0% | 0.4380 |
| **L** | **Antineoplastic and immune** | 32 | 84.4% | 0.2889 | 94 | 75.5% | 0.5903 |
| N | Nervous system | 31 | 12.9% | 0.4074 | 38 | 71.1% | 0.8114 |
| V | Various | 15 | 0.0% | undefined | 18 | 44.4% | 0.5250 |

Rows with n <= 15 (DILIrank B, DICTrank B, DILIrank C, DICTrank C, DILIrank J, DILIrank V) should be taken as carrying no information. **Listing only the DILIrank side misses some** - DICTrank has such rows too.

**What the table above lists is only the classes with a held-out n >= 10.** The molecules carrying an ATC code in the held-out set number DILIrank 150 / DICTrank 261, while the 7 rows' n's sum to 135 / 231 - the difference (15 and 30) is the classes with n < 10, for which no row was made. The denominator of the "class L against the rest" table below is not the 7 rows' sum but all the molecules carrying an ATC code (150 / 261), so **adding the two tables' n's to match does not reconcile.**

**Write the name of ATC class L exactly.** The formal name of the top-level ATC L is **"antineoplastic and immunomodulating agents"**. Its composition has to be given **per dataset** - the row count of the two datasets added together double-counts the shared molecules (the 283 L rows summed below come from only 190 distinct molecules). DILIrank L 106 rows (L01 79 · L02 12 · L03 2 · L04 13) / DICTrank L 177 rows (L01 136 · L02 18 · L04 23). Looking at the held-out set alone gives DILIrank 32 rows (L01 22 · L02 3 · L04 7) / DICTrank 94 rows (L01 72 · L02 5 · L04 17). **Writing only "antineoplastics" is inaccurate.**

**Class L against the rest**

| Dataset | L | The rest | Difference | Bootstrap p |
|---|---|---|---|---|
| DILIrank | n=32, positive 84.4%, AUROC 0.2889 | n=118, positive 16.9%, AUROC 0.6490 | **-0.3601** | 0.0211 |
| DICTrank | n=94, positive 75.5%, AUROC 0.5903 | n=167, positive 53.8%, AUROC 0.6385 | **-0.0482** | 0.5520 |

**It does not reproduce even though DICTrank's L subgroup is 2.9 times larger (94 against 32).** DILIrank's large difference comes from a sample of 32, and is not significant after the multiple-comparison correction (§15).

That the overall AUROC (DICTrank 0.6198) hides a per-class spread of 0.2000-0.8636 is worth reporting in itself. **Both ends of that range, however, are the n <= 15 cells just called "carrying no information"** (B n=15 AUROC 0.2000 / C n=13 AUROC 0.8636). Taking only the n > 15 cells narrows the range to 0.4380-0.8114. State which one is meant when citing a range.

### 14.2 Structure-based stratification

| Dataset | Criterion | True (n, AUROC) | False (n, AUROC) | Difference | p |
|---|---|---|---|---|---|
| DILIrank | MW>500 | 45, 0.6789 | 111, 0.6424 | +0.0365 | 0.7160 |
| DILIrank | aromatic rings>=4 | 32, 0.5686 | 124, 0.6593 | -0.0907 | 0.4280 |
| DILIrank | N>=6 | 40, 0.7812 | 116, 0.5893 | +0.1920 | 0.0600 |
| DILIrank | logP>=3 | 77, 0.5553 | 79, 0.7132 | -0.1578 | 0.1150 |
| DICTrank | MW>500 | 98, 0.5162 | 169, 0.6840 | -0.1679 | 0.0200 |
| DICTrank | aromatic rings>=4 | 63, 0.5860 | 204, 0.6300 | -0.0439 | 0.6240 |
| DICTrank | N>=6 | 84, 0.5166 | 183, 0.6740 | -0.1574 | 0.0500 |
| DICTrank | logP>=3 | 152, 0.5791 | 115, 0.6514 | -0.0723 | 0.2970 |

**The sign is opposite between the datasets in 2 of the four criteria** - opposite at MW>500, N>=6 and the same direction at aromatic rings>=4, logP>=3. Writing "the sign is opposite between the datasets" without qualification overstates it. The N >= 6 condition, for example, is opposite at DILIrank +0.1920 and DICTrank -0.1574. The cell sizes in this table run from 32 (DILIrank aromatic rings>=4 true) to 204, a wide spread.

### 14.3 The subgroups again on a calibration metric - §14.1 and §14.2 give AUROC only

§14.1 and §14.2 report the subgroups **on AUROC only**. This paper's thesis is that what collapsed is calibration, so without measuring the subgroups on calibration there is no answer to "is the calibration collapse concentrated in a particular therapeutic class or a particular structural group". If it were concentrated, a prescription would follow - do not use the probabilities in that group. So the design §21 (applicability domain) applied to the Tanimoto bands was applied to the ATC classes and the structural strata as they are. Each stratum gets a **size- and prevalence-matched random control** of 30 repeats, and the ECE ratio with its bootstrap interval is produced.

The underpowered criterion is the same as §21's and §17.2's (n < 40 or the minority class < 10). On that criterion 46 of the 27 strata drop out - **almost all the ATC classes drop out.** It is because the largest class in the DILIrank held-out set, L (antineoplastic and immunomodulating), has only 32 compounds (limitation 8). So ATC cannot be read class by class and is read only as L against the rest.

| Dataset | Stratum | n | Positive rate | AUROC | ECE | Control ECE | ECE ratio | Ratio 95% CI | p |
|---|---|---|---|---|---|---|---|---|---|
| DILIrank | ATC L vs the rest: the rest | 118 | 0.1780 | 0.6490 | 0.5405 | 0.3572 | **1.51** | [1.32, 1.75] | 0.0323 |
| DILIrank | structure MW>500 true | 45 | 0.3556 | 0.6789 | 0.3775 | 0.2634 | **1.43** | [1.01, 2.02] | 0.0323 |
| DILIrank | structure MW>500 false | 111 | 0.2883 | 0.6424 | 0.4822 | 0.2818 | **1.71** | [1.43, 2.05] | 0.0323 |
| DILIrank | structure aromatic rings>=4 false | 124 | 0.2661 | 0.6593 | 0.4531 | 0.2978 | **1.52** | [1.29, 1.83] | 0.0323 |
| DILIrank | structure N>=6 true | 40 | 0.4000 | 0.7812 | 0.3658 | 0.2407 | **1.52** | [1.02, 2.13] | 0.0323 |
| DILIrank | structure N>=6 false | 116 | 0.2759 | 0.5893 | 0.4765 | 0.2915 | **1.63** | [1.39, 1.97] | 0.0323 |
| DILIrank | structure logP>=3 true | 77 | 0.3766 | 0.5553 | 0.4717 | 0.2267 | **2.08** | [1.67, 2.64] | 0.0323 |
| DILIrank | structure logP>=3 false | 79 | 0.2405 | 0.7132 | 0.4343 | 0.3030 | **1.43** | [1.15, 1.77] | 0.0323 |
| DICTrank | ATC L | 94 | 0.7553 | 0.5903 | 0.1676 | 0.1333 | 1.26 | [0.77, 1.94] | 0.2581 |
| DICTrank | ATC L vs the rest: the rest | 167 | 0.5449 | 0.6385 | 0.3345 | 0.2440 | **1.37** | [1.12, 1.70] | 0.0323 |
| DICTrank | structure MW>500 true | 98 | 0.6224 | 0.5162 | 0.2752 | 0.1983 | **1.39** | [1.06, 1.97] | 0.0323 |
| DICTrank | structure MW>500 false | 169 | 0.6095 | 0.6840 | 0.2892 | 0.1958 | **1.48** | [1.17, 1.84] | 0.0323 |
| DICTrank | structure aromatic rings>=4 true | 63 | 0.6825 | 0.5860 | 0.2830 | 0.1796 | **1.58** | [1.09, 2.19] | 0.0323 |
| DICTrank | structure aromatic rings>=4 false | 204 | 0.5931 | 0.6300 | 0.2930 | 0.2173 | **1.35** | [1.10, 1.68] | 0.0323 |
| DICTrank | structure N>=6 true | 84 | 0.7024 | 0.5166 | 0.2387 | 0.1599 | **1.49** | [1.09, 2.20] | 0.0323 |
| DICTrank | structure N>=6 false | 183 | 0.5738 | 0.6740 | 0.3035 | 0.2292 | **1.32** | [1.09, 1.65] | 0.0645 |
| DICTrank | structure logP>=3 true | 152 | 0.6645 | 0.5791 | 0.2371 | 0.1617 | **1.47** | [1.19, 2.03] | 0.0323 |
| DICTrank | structure logP>=3 false | 115 | 0.5478 | 0.6514 | 0.3273 | 0.2388 | **1.37** | [1.07, 1.80] | 0.0323 |

Two things to read.

1. **The collapse is not concentrated in any stratum - it is in all of them.** Of the 19 strata that can be computed, the ECE ratio exceeds 1 and the interval excludes 1 in **17**. The ratio ranges over 1.32-2.08. That is, no prescription of the form "do not use probabilities for this therapeutic class or this structural group" comes out. It means this is not a problem that can be avoided by subgroup, and it runs in the same direction as §21's conclusion on the similarity axis (5 of the 6 bands exclude 1).

2. **Reading AUROC alone can miss the stratum whose calibration collapsed most.** For DILIrank the stratum with the lowest AUROC is structure logP>=3 true (0.5553) and the stratum with the largest ECE ratio is structure logP>=3 true (2.08), so they agree. For DICTrank the stratum with the lowest AUROC is structure MW>500 true (0.5162) and the stratum with the largest ECE ratio is structure aromatic rings>=4 true (1.58), so they **differ**.

   The two orderings parting on one side is not on its own grounds for writing "AUROC is useless" - the two metrics measure different things, so their orderings parting is normal. What can be said here is that **a subgroup table carrying AUROC alone has no information in it corresponding to this paper's thesis (calibration)**. So §14.1 and §14.2 have to be read together with this section.

**The limitation of this section.** The control's resampling variability is not inside the ratio interval, so the interval is narrower than it really is (the same limitation as §21). And 27 strata dropped out, so rather than "it collapses in every stratum" the accurate statement is **"it collapses in every stratum that could be seen"**.

---

## 15. Multiple-comparison correction (Benjamini-Hochberg FDR, alpha = 0.05)

The tests were separated into three families of different character and corrected within a family only. Grouping pre-planned confirmatory tests with post-hoc exploratory ones treats the former too harshly and the latter too leniently. **This three-family classification was decided post hoc and is not a pre-registered plan.**

**Family 1 - core confirmatory tests (n = 2) -> 2/2 significant**

| Dataset | Test | p | q (BH) |
|---|---|---|---|
| DICTrank | time-split performance loss (1000 permutations) | 0.0050 | **0.0070** |
| DILIrank | time-split performance loss (1000 permutations) | 0.0070 | **0.0070** |

**Family 2 - prevalence-control arms (n = 6) -> 6/6 significant**

| Dataset | Test | p | q (BH) |
|---|---|---|---|
| DILIrank | R1. random (standard) (ECE ratio 3.35) | 0.0050 | **0.0060** |
| DILIrank | R2. random + held-out rate matched (ECE ratio 1.76) | 0.0050 | **0.0060** |
| DILIrank | R3. random + train and held-out rates matched (ECE ratio 1.37) | 0.0050 | **0.0060** |
| DICTrank | R1. random (standard) (ECE ratio 2.08) | 0.0050 | **0.0060** |
| DICTrank | R2. random + held-out rate matched (ECE ratio 1.45) | 0.0050 | **0.0060** |
| DICTrank | R3. random + train and held-out rates matched (ECE ratio 1.21) | 0.0348 | **0.0348** |

**Family 3 - exploratory subgroups (n = 12) -> 0/12 significant**

| Dataset | Test | p | q (BH) |
|---|---|---|---|
| DICTrank | structure: MW>500 | 0.0200 | 0.1263 |
| DILIrank | ATC L (antineoplastic and immunomodulating) vs the rest | 0.0211 | 0.1263 |
| DICTrank | structure: N>=6 | 0.0500 | 0.1800 |
| DILIrank | structure: N>=6 | 0.0600 | 0.1800 |
| DILIrank | structure: logP>=3 | 0.1150 | 0.2760 |
| DILIrank | Spearman between similarity and the probability of the true class | 0.1481 | 0.2962 |
| DICTrank | structure: logP>=3 | 0.2970 | 0.5091 |
| DILIrank | structure: aromatic rings>=4 | 0.4280 | 0.6420 |
| DILIrank | AUROC difference between the upper and lower similarity halves | 0.5270 | 0.6624 |
| DICTrank | ATC L (antineoplastic and immunomodulating) vs the rest | 0.5520 | 0.6624 |
| DICTrank | structure: aromatic rings>=4 | 0.6240 | 0.6807 |
| DILIrank | structure: MW>500 | 0.7160 | 0.7160 |

The core claims (the time-split performance loss, not reducible to prevalence) stay significant after correction in both datasets. The smallest family-3 q is 0.1263, shared by DILIrank ATC L and DICTrank MW>500.

> **q was computed from the unrounded, full-precision p.** Re-running BH on the four-digit p's printed above puts the last digit out - family 3's smallest q is 0.1263, while computing from the printed values gives 0.1266. The difference is because ATC L's full-precision p is 0.021052632 and its printed value is 0.0211. The q values of §15.1 are all on full-precision p as well. **Do not check q against the table's p.**

### 15.1 The family composition holds the conclusions up - this must be self-reported

**1. §13.1's two era-classifier tests are in none of the three families above.** Whichever family they go in, the test itself is significant - q = 0.0010 folded into family 1, 0.0020 into family 2, 0.0035 into family 3, and 0.0055 as a single family of 22 (all computed on unrounded full-precision p). But having no assignment rule in the document is a defect.

**2. Grouping all 22 tests in the document into a single family changes the result.** The two exploratory findings(DILIrank ATC L p = 0.0211, DICTrank MW>500 p = 0.0200) **become significant** (q = 0.0421). §8's DICTrank R3 parts on which p is used - with the unmatched-n p = 0.0348 it **loses significance at q = 0.0638**, and with the both-sides-matched p = 0.0199 (§7.2) it **keeps it at q = 0.0386.** So it cannot be said that the three-family split holds that test's significance up **on its own**, but the fact that both grounds (the three-family split and the matched-n correction) were secured post hoc stands.

**3. Family 3's m = 12 is smaller than the number of comparisons actually swept.** §14.1 swept ATC's 7 classes x 2 = 14 cells, of which **AUROC was actually computed in 13** (DILIrank V is undefined at a positive rate of 0%). L was chosen after seeing those values. §14.2 is 4 thresholds x 2 = 8 tests. So family 3's q has to be read as a bound. Fortunately, raising m makes "0/12 significant" stronger, so self-reporting costs nothing.

**4. The new p values of §12.2 and §13.5 are also in no family.** The reverse time split's 6 tests (R1, R2, R3 x 2) and the non-temporal splits' 8 tests (X1, X2, X3, R x 2) sit outside the correction. By character the reverse direction is close to family 2 (control tests) and the non-temporal splits to family 3 (exploratory), but **that assignment is also a post-hoc decision, so it amounts to redrawing the family.** In the text these two are used as effect sizes (ratios) and p only in support - that way no conclusion hangs on the family composition. Those p values are reverse R1 0.0050 / 0.0100 and the non-temporal X family 0.0249-0.5075.

**5. So do not rest §8's DICTrank R3 defence on the p value.** That p (0.0348) is not a value pressed against the permutation bound - with 6/200 exceeding, and the bound at 0.0050, it is 7 times that bound. Raising the repeat count tenfold only converges near 0.03 and does not fall. What actually moved this value was not the repeat count but the n-mismatch correction (0.0348 -> 0.0199, §7.2). **The substantive evidence is the effect size** (ratio 1.21, or 1.25 with n matched - both above 1), and p is used only in support.

**6. The 25 p values of the sections added after §18 were also in no family at first.** §18 concept shift has 4, §21 applicability domain 9 and §24 label binarisation 12. These sections were all added after §17 to ask about mechanism and prescription, so as **exploratory analyses** they were not folded post hoc into the confirmatory family (family 1's 2 tests). **No confirmatory claim hangs on these p values** - §18 is read on the AUROC and ECE changes, §21 on bootstrap intervals and §24 on the ratio. The interval of the core ratio itself is attached separately in §26, and all six settings exclude 1. So **this document's confirmatory conclusions stand on the 8 pre-planned tests of families 1 and 2 and §26's effect-size intervals, and the 57 exploratory p values hold up no conclusion.** **These 57 were gathered into one family and the BH correction re-run in §15.2** - it was not left at setting them aside.

### 15.2 With every test that was outside a family folded in - closing limitation 19

Points 5 and 6 of §15.1 went as far as **self-reporting** the p values outside a family, and stated that no confirmatory claim is made on those p's. That is not enough - a referee asks "why were those p's alone left outside the correction". So **they were not set aside but folded in.** The 57 tests that were outside a family (§11.1 16 · §12.2 6 · §13.5 10 · §18 4 · §21 9 · §24 12) were gathered and the BH correction re-run, and further, the most conservative composition merging **even the existing 20 into one family** (F0, 77 tests) was used to count whether the existing conclusions survive. No model is refitted - only the stored p and z are used.

The negative-control rows were folded in too rather than set aside (§13.5's R. random, §12.2's forward reference, and so on). A larger family makes the correction more conservative, so **folding them in is the choice against one's own interest**. §11.1's coverage z was converted to a one-sided p by the normal approximation before folding in.

| Section | Tests folded in | Significant under F4 | Smallest q (F4) | Note |
|---|---|---|---|---|
| §11.1 | 16 | **4** | < 0.0001 | read as an effect size |
| §12.2 | 6 | **4** | 0.0315 | read as an effect size |
| §13.5 | 10 | **2** | 0.0315 | read as an effect size |
| §18 | 4 | **0** | 0.0537 | not used for a confirmatory claim |
| §21 | 9 | **0** | 0.0575 | not used for a confirmatory claim |
| §24 | 12 | **8** | 0.0315 | read as an effect size |
| **total** | **57** | **18** | < 0.0001 | — |

Three things to read.

1. **Even under the most conservative composition (F0, 77 tests) the existing confirmatory conclusions hold almost unchanged.** Of the 8 previously significant, 1 lose significance under F0 — DICTrank R3. random + train and held-out rates matched (q 0.0348 → 0.0624). That is the item point 5 of §15.1 already recorded, and that section's conclusion hangs from the start not on p but on the effect size (ratio 1.21).

2. **57 of the 18 folded in are significant under F4.** The most survive in §24's label binarisation control tests (8/12) and §12.2's reverse split (4/6). That is, the tests that had been left outside a family **withstand the correction** - evidence that they were not left outside to avoid it. By contrast §18 and §21 have only 0 significant under F4, and these two sections' conclusions were written from the start to be read not on p but on bootstrap intervals and the ECE change (point 6 of §15.1).

3. **§11.1 carries two procedures together, so it has to be read separately.** The marginal procedure's 4 negative-class shortfalls are significant under F4 as well (smallest q < 0.0001) - that is the coverage collapse §11 already reported. But **the shortfall that remains after attaching a per-class guarantee (Mondrian) is not significant after the FDR correction in any of the 8** (q 0.0575-1.0000). Dropping the marginal rows from the family changes nothing. So §11.1's "component not reducible to label shift" is **claimed as an effect size(a coverage shortfall of 0.0359-0.0685) and not used as a significance claim.**

---

## 16. Data-curation sensitivity

### 16.1 Approval-year assignment

The approval-year audit produced 7 correction candidates that cross the cutoff. Each candidate's first approval record was checked directly in the Drugs@FDA raw data inside the project (Products, Submissions, Applications).

| Dataset | Compound | Current assignment | First NDA approval date | Supporting product (ApplNo) | Verdict |
|---|---|---|---|---|---|
| DILIrank | Riboflavin 5'-phosphate | 2016 → 1947 | 1947-07-28 | BEROCCA PN (6071) | **insufficient evidence** |
| DICTrank | DESVENLAFAXINE | 2013 → 2008 | 2008-02-29 | PRISTIQ (21992) | sound |
| DICTrank | NILOTINIB | 2025 → 2007 | 2007-10-29 | TASIGNA (22068) | sound |
| DICTrank | AMPHETAMINE | 2015 → 1960 | 1960-01-19 | ADDERALL 10 (11522) | sound |
| DICTrank | OXYCODONE | 2016 → 1950 | 1950-04-12 | PERCODAN-DEMI (7337) | sound |
| DICTrank | AMANTADINE | 2024 → 1968 | 1968-02-14 | SYMMETREL (16023) | sound |
| DICTrank | DICLOFENAC | 2013 → 1988 | 1988-07-28 | VOLTAREN (19201) | sound |

For 6 of them the first NDA of a single branded new drug is clear. **Only one, Riboflavin 5'-phosphate, has weak evidence** - the 1947 record is a multivitamin combination containing the ingredient (NDA 006071) and not the first approval of a single-ingredient product. So S1 below is **an upper-bound scenario that deliberately includes even a weakly evidenced correction**, and the conclusions holding under it makes it a stronger statement rather than a weaker one.

Three scenarios - **S0** the baseline (no correction, the numbers in the text) / **S1** all 7 applied / **S2** S1 + Phenobarbital sodium excluded (in clinical use since 1912, while the first NDA record in Drugs@FDA is 2022).

| Dataset | Scenario | n | Held out | AUROC | ECE | Control ECE | ECE ratio | Calibration share |
|---|---|---|---|---|---|---|---|---|
| DILIrank | S0 reference | 796 | 156 | 0.6476 | 0.4384 | 0.1300 | 3.37 | 86.1% |
| DILIrank | S1 years corrected | 796 | 155 | 0.6415 | 0.4386 | 0.1300 | 3.37 | 86.2% |
| DILIrank | S2 years corrected and removed | 795 | 154 | 0.6449 | 0.4426 | 0.1201 | 3.68 | 84.7% |
| DICTrank | S0 reference | 919 | 267 | 0.6198 | 0.2702 | 0.1377 | 1.96 | 82.5% |
| DICTrank | S1 years corrected | 919 | 261 | 0.6021 | 0.2816 | 0.1377 | 2.05 | 80.3% |
| DICTrank | S2 years corrected and removed | 919 | 261 | 0.6021 | 0.2816 | 0.1377 | 2.05 | 80.3% |

- **DILIrank** - against the baseline (S0) the ECE ratio moves by at most 0.31 and the calibration share by at most 1.4%p. **The largest spread among the three scenarios is a little wider, 1.5%p in the share** (giving only the difference from the baseline makes it look smaller). (ratio > 1, share > 50%) holds in all three scenarios. **The ECE ratio's denominator differs by scenario** - when the analysis set changes, the control is drawn again (S0 0.1300 · S1 0.1300 · S2 0.1201). The table's `Control ECE` column is each row's denominator, and it is also a different run from §8's R1 (0.1309). **When citing a ratio, give the same row's control ECE with it** - with a single denominator written down, S2's ratio does not recompute.
- **DICTrank** - against the baseline (S0) the ECE ratio moves by at most 0.08 and the calibration share by at most 2.2%p. **The largest spread among the three scenarios is a little wider, 2.2%p in the share** (giving only the difference from the baseline makes it look smaller). (ratio > 1, share > 50%) holds in all three scenarios. **The ECE ratio's denominator differs by scenario** - when the analysis set changes, the control is drawn again (S0 0.1377 · S1 0.1377 · S2 0.1377). The table's `Control ECE` column is each row's denominator, and it is also a different run from §8's R1 (0.1299). **When citing a ratio, give the same row's control ECE with it** - with a single denominator written down, S2's ratio does not recompute.

**The numbers in the text are S0, and S1 and S2 show that the year-assignment errors did not create the conclusions.**


**By which rule was the approval year attached.** Of DILIrank's 796, 785 were attached because the ingredient name matched the Drugs@FDA record exactly. The remaining 11 were attached by a relaxed rule - salt notation removed 5, first word 4, substring 2. These 11 compounds' approval years span 1947-2018, with 10 of them below the cutoff (2010) and 1 above. So the room for name-matching uncertainty to change time-split membership is limited to 1 compounds. **The DICTrank pipeline uses the same three rules but does not record which rule applied, so the same tally cannot be produced** - this is left as a limitation.

### 16.2 Excluding the ATC V (other) class

ATC V is a heterogeneous group gathered as "other", including diagnostic contrast agents and radiopharmaceuticals. Whether they create the results was checked.

| Dataset | Scenario | n | Held out | AUROC | ECE | Control ECE | ECE ratio | Calibration share |
|---|---|---|---|---|---|---|---|---|
| DILIrank | all (main analysis) | 796 | 156 | 0.6476 | 0.4384 | 0.1300 | 3.37 | 86.1% |
| DILIrank | ATC V removed | 752 | 141 | 0.6335 | 0.4574 | 0.1329 | 3.44 | 91.2% |
| DICTrank | all (main analysis) | 919 | 267 | 0.6198 | 0.2702 | 0.1377 | 1.96 | 82.5% |
| DICTrank | ATC V removed | 875 | 249 | 0.6178 | 0.2547 | 0.1375 | 1.85 | 86.7% |

**The ratio is almost unchanged but the share rises on both sides** - DILIrank 86.1% -> 91.2% (+5.1%p), DICTrank 82.5% -> 86.7% (+4.2%p). Writing only "almost unchanged" hides this change. The direction strengthens the conclusions, so the conclusions stand, but the numbers do not. **The ECE ratio's denominator differs by row** - the table's `Control ECE` column is that value (DILIrank all 0.1300 / V excluded 0.1329, DICTrank all 0.1377 / V excluded 0.1375).

The result of removing 44 V-class compounds (DILIrank) and 44 (DICTrank).

### 16.3 Structure-key length (stereoisomers)

The main analysis removes duplicates on the first 14 characters of the InChIKey (the skeleton key), so stereoisomers are merged. They were separated with the full 27-character key and the computation redone.

| Dataset | Variant | n | Train / held out | AUROC | ECE | Control ECE | ECE ratio | Calibration share |
|---|---|---|---|---|---|---|---|---|
| DILIrank | 14 characters (the analysis set) | 796 | 640 / 156 | 0.6476 | 0.4384 | 0.2500 | 1.75 | 83.1% |
| DILIrank | 27 characters (stereoisomers separated) | 797 | 641 / 156 | 0.6481 | 0.4325 | 0.2462 | 1.76 | 84.6% |
| DICTrank | 14 characters (the analysis set) | 919 | 652 / 267 | 0.6198 | 0.2702 | 0.1831 | 1.48 | 62.3% |
| DICTrank | 27 characters (stereoisomers separated) | 930 | 660 / 270 | 0.6331 | 0.2724 | 0.1922 | 1.42 | 77.3% |

**This table's ECE ratio has a different denominator from §16.1's and §16.2's** - here a prevalence-matched control is used (§8's R2 family), while §16.1 and §16.2 use a size-matched control. So the same time-split ECE in the **14-character** row comes out as 1.75 here (denominator 0.2500) and as 3.37 in §16.1's S0 (denominator 0.1300). **The 27-character row has a different analysis set, so its control is drawn again and the denominator differs again** (DILIrank 0.2462, DICTrank 0.1922) - which is why recomputing the 27-character ratio with the 14-character denominator does not come out right. Each row's denominator is in the table's `Control ECE` column. This applies §35's ratio-notation rule to this table as well.

Separating the stereoisomers grows the analysis set from 796 to 797 for DILIrank and 919 to 930 for DICTrank, but the conclusions do not change. **DICTrank's calibration share does move considerably, though, from 62.3% to 77.3%** - one more piece of evidence that this dataset's share estimate is sensitive to curation choices, and one more reason the word "dominant" cannot be used.

---

### 16.4 Checking the curation against the raw data - the year, label and structure audits

§16.1-§16.3 asked whether the conclusions hold when the curation's **choices** change. This section asks a different question - is that curation **right in the first place**. Four audit scripts (`check_years.py`, `check_labels.py`, `check_smiles.py`, `check_atc.py`) compare each compound against the raw data and build `results/year_audit.csv`, `label_audit.csv`, `smiles_audit.csv` and `label_conflict_groups.csv`. **Until 2026-10-21 not one number from these four files was in this report** - they were computed and nobody read them. The reason `verify9.py`'s other checks did not catch this is that those checks ask 'is a number in the document accounted for'. Something that has evidence but is not in the document is the opposite direction, so it passed quietly. So a result-file inventory check was added to `verify9.py` - a result file the generator does not read is caught as a failure unless it is registered with a reason as intermediate or raw. And the numbers are written here.

**(a) Approval year.** The assigned year is compared against the earliest approval evidence for the same molecule. `gap` is the assigned year minus the earliest evidence year. The labels were published in 2025 for DILIrank and 2023 for DICTrank, and an approval year assigned later than that is a contradiction in itself - because it would mean a molecule that already carries a label has not yet been approved.

| Dataset | Audited n | gap>0 | gap>=5 years | Largest gap | Evidence missing | Assigned after the label publication year | Of those, held out (2010-) |
|---|---|---|---|---|---|---|---|
| DILIrank | 796 | 10 | 7 | 69 years | 6 | 0 | 0 |
| DICTrank | 919 | 30 | 21 | 66 years | 10 | 3 | 3 |

Across both datasets, 1715 of 28 have a gap of 5 years or more (1.6%). The median is 0 years - most do not disagree. Molecules **whose approval year is assigned later than the label publication year** number 3 and are all in the held-out set - NILOTINIB(2025) · AMANTADINE(2024) · SELUMETINIB(2025). **These 3 are exactly the molecules §12 recorded as falling out of the bands with a negative exposure length** (the reason §12's band n's sum to 3 less than the analysis set). Two different audits point at the same molecules.

**(b) 7 year-correction candidates.** Molecules whose evidence is clearly earlier than the assigned year. **A candidate is not a correction** - §16.1 checked these 7 one by one in the Drugs@FDA raw data (Products, Submissions, Applications), gave a verdict for each, and split three scenarios by whether they are applied, showing that the conclusions do not change. The 'Evidence' column of the table below is the value the audit put forward, and the numbers in the text use the 'Assigned' column.

| Dataset | Compound | Assigned | Evidence | Difference |
|---|---|---|---|---|
| DILIrank | Riboflavin 5'-phosphate | 2016 | 1947 | 69 years |
| DICTrank | DESVENLAFAXINE | 2013 | 2008 | 5 years |
| DICTrank | NILOTINIB | 2025 | 2007 | 18 years |
| DICTrank | AMPHETAMINE | 2015 | 1960 | 55 years |
| DICTrank | OXYCODONE | 2016 | 1950 | 66 years |
| DICTrank | AMANTADINE | 2024 | 1968 | 56 years |
| DICTrank | DICLOFENAC | 2013 | 1988 | 25 years |

**(c) Labels.** The binary label is re-derived from the raw data's concern-grade string and compared. The disagreements number 0 for DILIrank and 0 for DICTrank.

Groups that share the same skeleton key (the first 14 characters of the InChIKey) but **carry different labels** are also counted - molecules whose label depends on which one the duplicate removal keeps.

| Dataset | Conflicting groups | Compounds involved |
|---|---|---|
| DILIrank | 1 | 2 |
| DICTrank | 13 | 34 |

In total 14 groups and 36 compounds. Recomputing the main results in a variant that excludes these conflicts is the exclusion path of §2.2, and the record of that variant's run is in `results/label_conflict_filter_log.txt`. The numbers look small, but the asymmetry that **DICTrank's conflicting groups are 13 times DILIrank's** is worth recording - it appears to follow from DICTrank's compound names being in upper case with more varied salt notation, so the same skeleton came in under several names.

To show that this exclusion rule did not create the results, the same Brier decomposition was re-run on the pre-filter set and the calibration shares compared.

| Dataset | Stage | n | Held-out n | AUROC | ECE | ECE ratio | Calibration share |
|---|---|---|---|---|---|---|---|
| DILIrank | before the filter | 797 | 156 | 0.648 | 0.432 | 3.33 | 85.6% |
| DILIrank | after the filter (reported) | 796 | 156 | 0.648 | 0.438 | 3.37 | 86.1% |
| DICTrank | before the filter | 932 | 270 | 0.602 | 0.277 | 2.10 | 84.5% |
| DICTrank | after the filter (reported) | 919 | 267 | 0.620 | 0.270 | 1.96 | 82.5% |

DILIrank goes 85.6% -> 86.1% and DICTrank 84.5% -> 82.5%, so the directions cross. Had they moved the same way, the filter could be suspected of having been chosen to favour the reported results, and since they cross it cannot. The same four numbers go into Results §15 of the main text as they are.

**(d) Structures.** The salt and hydrate notation is stripped, the structure standardised and the skeleton key rebuilt. A molecule whose `skel_raw` and `skel_std` differ is one where the standardisation actually did something.

| Dataset | Audited n | Salt notation in the name | Skeleton changed by standardisation | PubChem CID missing |
|---|---|---|---|---|
| DILIrank | 860 | 351 | 375 | 1 |
| DICTrank | 919 | 392 | 409 | 0 |

The audit's n is the count **before** the exclusion path (§2.2) - which is why DILIrank's 860 is larger than the analysis set's 796. Molecules with salt notation in the name are 40.8% for DILIrank / 42.7% for DICTrank, and the molecules whose skeleton key changes under standardisation are of a similar scale. It means not that the preprocessing passed the molecules by untouched but that **most molecules go through the standardisation**, and that is why §16.3 varied the key length - the duplicate removal rests on this standardisation.

## 17. The two datasets' overlap and recomputation on the non-overlapping subsets

### 17.1 The size of the overlap

| Dataset | Analysis-set n | Shared molecules | Share | Exclusive molecules | Of the exclusive, train / held out | Exclusive held-out positive / negative |
|---|---|---|---|---|---|---|
| DILIrank | 796 | 595 | **74.7%** | 201 | 180 / 21 | 6 / 15 |
| DICTrank | 919 | 595 | **64.7%** | 324 | 199 / 125 | 84 / 41 |

**The two datasets share most of their compounds** - 595 molecules in common on InChIKey14, which is 74.7% of DILIrank and 64.7% of DICTrank. The labels (hepatotoxicity / cardiotoxicity) differ, but the structures, approval years, time-split membership and training-set composition largely coincide, so the two datasets' AUROC and ECE estimates are **correlated.** "Reproduced in two datasets" is not reproduction in two independent samples but **a confirmation in the same chemical space with only the endpoint changed**.

### 17.2 Recomputation on the non-overlapping subsets

To check whether the overlap created the conclusions, the computation was redone under five designs (200 random control repeats, 2,000 bootstrap draws). The underpowered criterion is a held-out n < 40 or a minority class < 10.

| Design | Training set | Held-out set |
|---|---|---|
| V0 | all | all (reproduction check for the values in the text) |
| V1 | exclusive molecules only | exclusive molecules only (the strongest independence) |
| V1c | the same number drawn at random from all (20 repeats) | the same as V1 |
| V2 | all | exclusive molecules only |
| V3 | all | shared molecules only (the control for V2) |

| Dataset | Design | Train n | Held-out n | Positive/negative | AUROC | ECE | Control ECE | Ratio | p | Calibration share | Note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DILIrank | V0 | 640 | 156 | 48/108 | 0.6476 | 0.4384 | 0.1309 | **3.35** | 0.0050 | 85.8% |  |
| DILIrank | V1 | 180 | 21 | 6/15 | 0.6000 | 0.4700 | 0.2892 | **1.63** | 0.0199 | 76.7% | underpowered |
| DILIrank | V1c | 180 | 21 | 6/15 | 0.6344 | 0.4791 | 0.2892 | **1.66** | 0.0199 | 78.9% | underpowered |
| DILIrank | V2 | 640 | 21 | 6/15 | 0.6778 | 0.4292 | 0.2333 | **1.84** | 0.0100 | 61.0% | underpowered |
| DILIrank | V3 | 640 | 135 | 42/93 | 0.6421 | 0.4409 | 0.1337 | **3.30** | 0.0050 | 85.9% |  |
| DICTrank | V0 | 652 | 267 | 164/103 | 0.6198 | 0.2702 | 0.1299 | **2.08** | 0.0050 | 80.7% |  |
| DICTrank | V1 | 199 | 125 | 84/41 | 0.5070 | 0.2357 | 0.1866 | **1.26** | 0.1045 | 67.7% |  |
| DICTrank | V1c | 199 | 125 | 84/41 | 0.5621 | 0.2473 | 0.1866 | **1.32** | 0.0498 | 69.7% |  |
| DICTrank | V2 | 652 | 125 | 84/41 | 0.6344 | 0.2475 | 0.1432 | **1.73** | 0.0100 | 67.6% |  |
| DICTrank | V3 | 652 | 142 | 80/62 | 0.6131 | 0.3113 | 0.1401 | **2.22** | 0.0050 | 81.8% |  |

**The key is V2 against V3** - the same model applied to the same dataset's held-out set, with only the evaluated molecules split into 'exclusive' and 'shared'. In DICTrank **the calibration collapse remains even on the 125 exclusive molecules (ratio 1.73, p = 0.0100, share 67.6%) but is smaller than on the 142 shared ones (ratio 2.22, share 81.8%).** That is, **the overlap did not create the result but it inflates the effect size.**

**Of V1's AUROC of 0.5070, neither "discrimination is at chance" nor "it is not at chance" can be asserted.** V1's 95% confidence interval is [0.3914–0.6143] and V1c's [0.4652–0.6792], and **both contain 0.5.** On this sample the presence or absence of discrimination cannot be settled.

**What V1c decomposes is the cause of the loss, not its significance.** Drawing the same number (199) at random from the full training set and evaluating V1's held-out set gives an AUROC of 0.5621. **V0 and V1c have different held-out sets, though** (all 267 against 125 exclusive), so the V0 -> V1c difference cannot be called "training-set size" as it stands. Putting **V2, with the same held-out set and the full training set, as an intermediate reference** separates the three effects.

| Step | What changes | AUROC change | Share |
|---|---|---|---|
| V0 0.6198 → V2 0.6344 | held-out swap (all 267 → exclusive 125) | +0.0146 | — |
| V2 0.6344 -> V1c 0.5621 | training-set size (652 -> 199) | 0.0723 | **56.8%** |
| V1c 0.5621 -> V1 0.5070 | training-molecule composition (random -> exclusive) | 0.0551 | **43.2%** |

So writing only that "the loss is due to the training-set size and not to a property of the exclusive molecules" leaves out half of it - on the same held-out set the **size share is 56.8% and the composition share 43.2%**, which are similar. The held-out swap is +0.0146 and runs the other way (the exclusive molecules are in fact slightly easier), which is why dividing the total drop of 0.1129 from V0 to V1 into two shares alone underestimates the size share.

**One confound remains** - V2 and V3 have different held-out positive rates (0.6720 against 0.5634). ECE is sensitive to the positive rate, so the V2/V3 ratio difference (1.73 against 2.22) has to be read as an **upper bound** on the overlap effect.

**DILIrank cannot answer this question** - its exclusive held-out set has only 21 compounds (6 positive / 15 negative), so V1, V1c and V2 are all underpowered.


### 17.3 Correlation of the estimates on the shared held-out molecules

§17.1 looked at **how many overlap** and §17.2 at **what happens using only the non-overlapping part**. One question remains - on the overlapping molecules, do **the two datasets' errors actually move together.** If the errors run independently even with the molecules shared, the two results are effectively independent information.

On the 135 molecules in both held-out sets (both post-2010), the per-molecule values of each dataset's forward model were paired and correlated. 2,000 bootstrap draws.

| Quantity | n | Pearson r | 95% CI | Spearman |
|---|---|---|---|---|
| residual y - p (signed) | 135 | +0.2340 | [0.075, 0.384] | +0.1498 |
| absolute residual abs(y - p) | 135 | +0.0888 | [-0.079, 0.253] | +0.0483 |
| label y (phi coefficient) | 135 | +0.1600 | [-0.011, 0.324] | +0.1600 |
| predicted probability p | 135 | +0.0981 | [-0.127, 0.294] | -0.0588 |

**The line to read is the first.** ECE is built from the **signed** mean residual per bin, so the right quantity for the dependence between two ECE estimates is the signed residual correlation. An absolute-residual correlation measures only how error **size** moves together and understates the dependence.

The signed residual correlation is +0.2340 [0.075, 0.384], so **the confidence interval excludes - there is a correlation 0**. Averaging the two estimates gives (1+r)/2 = 0.62 times the variance of one, which corresponds to an effective sample of **1.62** datasets (using the interval's upper bound +0.3844 gives 1.44). On absolute residuals it is +0.0888, a weak signal, and the labels' own agreement is phi = +0.1600, essentially unrelated.

So **the two results are not a fully independent reproduction, and this section writes down how far.** The effective-sample approximation assumes the two estimates have equal variance, and that assumption was not tested. phi is computed on these 135 molecules and differs from its value over all the shared molecules.

---

## 18. Concept shift - has P(y|x) changed with the era

§16 controlled the label distribution P(y) and §13 the input distribution P(x). The third remains - **has the structure-toxicity relation P(y|x) itself changed with the era.** If it has, the calibration collapse arose not 'because the sample is small' but 'because the relation differs', and the account rises from reporting a phenomenon to stating a mechanism.

The design **holds the held-out set fixed and changes one property of the training set at a time**. All five arms use every post-2010 molecule as the held-out set (DILIrank 156 / DICTrank 267). A and A2 are out-of-fold predictions, so no prediction comes from a model trained on that molecule.

| Dataset | Arm | Training era | Train n | Train positive rate | AUROC | ECE | Calibration slope | Reliability | Ratio against A | p |
|---|---|---|---|---|---|---|---|---|---|---|
| DILIrank | A. era matched (random 5-fold) | post-2010 | 125 | 0.3077 | 0.7290 | 0.1443 | 0.4205 | 0.0305 | — | — |
| DILIrank | A2. era matched (scaffold 5-fold) | post-2010 | 125 | 0.3077 | 0.6925 | 0.1553 | 0.3533 | 0.0276 | — | — |
| DILIrank | B. forward, all (the §8 setting) | pre-2010 | 640 | 0.6547 | 0.6476 | 0.4384 | 0.2700 | 0.2327 | — | — |
| DILIrank | C. forward size matched | pre-2010 | 125 | 0.6550 | 0.6148 | 0.4643 | 0.1918 | 0.2526 | **3.22** | 0.0196 |
| DILIrank | D. forward size and prevalence matched | pre-2010 | 125 | 0.3040 | 0.6177 | 0.2231 | 0.1953 | 0.0751 | **1.55** | 0.0392 |
| DICTrank | A. era matched (random 5-fold) | post-2010 | 214 | 0.6142 | 0.5822 | 0.2165 | 0.1535 | 0.0629 | — | — |
| DICTrank | A2. era matched (scaffold 5-fold) | post-2010 | 214 | 0.6142 | 0.5636 | 0.2496 | 0.1241 | 0.0743 | — | — |
| DICTrank | B. forward, all (the §8 setting) | pre-2010 | 652 | 0.7699 | 0.6198 | 0.2702 | 0.2223 | 0.0818 | — | — |
| DICTrank | C. forward size matched | pre-2010 | 214 | 0.7746 | 0.5705 | 0.2908 | 0.1337 | 0.0939 | **1.34** | 0.0196 |
| DICTrank | D. forward size and prevalence matched | pre-2010 | 214 | 0.6121 | 0.5771 | 0.2380 | 0.1467 | 0.0715 | **1.10** | 0.2549 |

**The line to read is A against D.** The training size, training positive rate and held-out set are all the same and only the **era** of the training molecules differs. The difference is +0.0788 for DILIrank (p = 0.0392, only 1/50 control repeats matched A) and +0.0216 for DICTrank (p = 0.2549, 12/50). So **concept shift is confirmed for hepatotoxicity and not confirmed for cardiotoxicity.**

**The analog-leakage objection is blocked.** A's training set comes from the same sample as its held-out set, so an analog series can cross folds and flatter A. With the scaffolds separated, A2's ECE is only +0.0110 / +0.0331 worse than A's, which is smaller than DILIrank's era share of +0.0788.

**Internal consistency** - arm B is the same setting as §8's time split. The two values have to agree to four places for this experiment to be on the same pipeline.

| Dataset | Item | §8 value | Arm B value | Agree |
|---|---|---|---|---|
| DILIrank | AUROC | 0.6476 | 0.6476 | yes |
| DILIrank | ECE | 0.4384 | 0.4384 | yes |
| DILIrank | calibration slope | 0.2700 | 0.2700 | yes |
| DICTrank | AUROC | 0.6198 | 0.6198 | yes |
| DICTrank | ECE | 0.2702 | 0.2702 | yes |
| DICTrank | calibration slope | 0.2223 | 0.2223 | yes |

**The A->D->C->B three-way decomposition** - the three shares sum exactly to B - A.

| Dataset | Era (concept) A->D | Training prevalence D->C | Training size C->B | Sum = B-A |
|---|---|---|---|---|
| DILIrank | +0.0788 (26.8%) | +0.2412 (82.0%) | -0.0258 (-8.8%) | +0.2941 |
| DICTrank | +0.0216 (40.2%) | +0.0527 (98.1%) | -0.0206 (-38.3%) | +0.0537 |

**The three shares belong to this path order** - a different order distributes the interactions differently (the sum is always B-A). The training-size share being **negative** means the calibration in fact improved slightly when the training molecules were grown from the matched size to all of pre-2010. The explanation 'it is because the sample is small' does not hold in the forward direction.

p is not a permutation test assuming exchangeability but a **reference-distribution comparison** - the Phipson-Smyth estimator of the share of the 50 resampled control repeats that calibrated at least as well as arm A. The effect size (the ECE difference) has to be read first. A's and A2's pooled predictions come from five different models, so differences in their intercepts enter the pooled calibration.

---

## 19. Sweeping the training-prevalence gap

In §18's three-way decomposition the training-prevalence share was the largest, at 82.0% / 98.1%. The next question is then one - is that a **functional relation**, or did §16's three points happen to fall that way.

Here **time is taken out entirely** and only random splits are used. The held-out set is fixed at the time split's size and positive rate, and the training set's size is held fixed while only its positive rate is varied in steps. 100 repeats per step.

| Dataset | Train positive rate | Gap | Train n | AUROC | ECE | ECE sd | Calibration slope | Reliability |
|---|---|---|---|---|---|---|---|---|
| DILIrank | 0.2000 | -0.1077 | 262 | 0.6392 | 0.2153 | 0.0205 | 0.2656 | 0.0544 |
| DILIrank | 0.3000 | -0.0077 | 262 | 0.6629 | 0.1752 | 0.0284 | 0.3036 | 0.0419 |
| DILIrank | 0.3077 (held-out positive rate) | +0.0000 | 262 | 0.6507 | 0.1827 | 0.0308 | 0.2750 | 0.0464 |
| DILIrank | 0.4000 | +0.0923 | 262 | 0.6668 | 0.1813 | 0.0349 | 0.3025 | 0.0531 |
| DILIrank | 0.5000 | +0.1923 | 262 | 0.6736 | 0.2238 | 0.0328 | 0.3114 | 0.0788 |
| DILIrank | 0.6000 | +0.2923 | 262 | 0.6758 | 0.3034 | 0.0288 | 0.3153 | 0.1288 |
| DILIrank | 0.6547 (pre-2010 positive rate) | +0.3470 | 262 | 0.6635 | 0.3602 | 0.0291 | 0.2910 | 0.1683 |
| DILIrank | 0.7000 | +0.3923 | 262 | 0.6589 | 0.4023 | 0.0267 | 0.2872 | 0.1976 |
| DILIrank | 0.8000 | +0.4923 | 262 | 0.6434 | 0.5079 | 0.0257 | 0.2632 | 0.2836 |
| DICTrank | 0.2000 | -0.4142 | 178 | 0.6256 | 0.4441 | 0.0246 | 0.2303 | 0.2172 |
| DICTrank | 0.3000 | -0.3142 | 178 | 0.6316 | 0.3544 | 0.0278 | 0.2310 | 0.1531 |
| DICTrank | 0.4000 | -0.2142 | 178 | 0.6443 | 0.2681 | 0.0322 | 0.2509 | 0.0969 |
| DICTrank | 0.5000 | -0.1142 | 178 | 0.6424 | 0.2190 | 0.0298 | 0.2474 | 0.0650 |
| DICTrank | 0.6000 | -0.0142 | 178 | 0.6398 | 0.2045 | 0.0277 | 0.2370 | 0.0537 |
| DICTrank | 0.6142 (held-out positive rate) | +0.0000 | 178 | 0.6398 | 0.2001 | 0.0310 | 0.2429 | 0.0513 |
| DICTrank | 0.7000 | +0.0858 | 178 | 0.6387 | 0.2189 | 0.0232 | 0.2436 | 0.0564 |
| DICTrank | 0.7699 (pre-2010 positive rate) | +0.1557 | 178 | 0.6245 | 0.2517 | 0.0238 | 0.2257 | 0.0717 |
| DICTrank | 0.8000 | +0.1858 | 178 | 0.6222 | 0.2697 | 0.0192 | 0.2215 | 0.0808 |

**The point of this table is the contrast between two columns.** Changing only the training positive rate from 0.20 to 0.80, the ECE spreads by a factor of 2.90 / 2.22 while the AUROC varies by only 0.0366 / 0.0221. And this on a pure random split with no time, no covariate shift and no concept shift - **discrimination is fine while the calibration collapses**, this paper's claim, reproduced in a single controlled experiment.

| Dataset | Position of the minimum ECE (gap) | Minimum ECE | Slope per 0.10 of absolute gap | 95% CI | Negative-gap side | Positive-gap side |
|---|---|---|---|---|---|---|
| DILIrank | -0.0077 | 0.1752 | **0.0646** | [0.063, 0.066] | 0.0401 | 0.0681 |
| DICTrank | +0.0000 | 0.2001 | **0.0576** | [0.056, 0.059] | 0.0571 | 0.0501 |

The minimum falls **within one grid point of a gap of 0** in both datasets. The slopes are also almost the same in the two datasets - the calibration error is not a function of time but **a function of the training-held-out prevalence gap**. The two sides' slopes are not equal, though, so a single absolute-gap slope has to be read as a mean value only.

**One more mechanism shows - it is a location error, not a spread error.** The calibration slope stays within 0.2632 to 0.3153 (mean 0.29) / 0.2215 to 0.2509 (mean 0.24) across the whole range while the reliability jumps by a factor of 6.77 / 4.23. The prevalence gap shifts the predictions bodily and creates an **intercept error**, and **barely touches the spread of the predictions.** The defect parts in two - a slope defect always present regardless of the gap, and an intercept defect created by the gap.

| Dataset | ECE at gap 0 | §8's actual gap | ECE at that gap | Difference | Ratio |
|---|---|---|---|---|---|
| DILIrank | 0.1827 | +0.3470 | 0.3601 | +0.1775 | 1.97 |
| DICTrank | 0.2001 | +0.1557 | 0.2517 | +0.0516 | 1.26 |

**This sweep must not be used to estimate shares - it is only for the shape and the slope.** The training size was fixed small, at 262 / 178, so the gap-0 baseline (0.1827 / 0.2001) is above §8's random-split value and the measurable span is compressed by that much. The shares come from §16's ladder and §18's three-way decomposition.

---

## 20. Recency weighting - can it be fixed at the training stage

§10 dealt with correcting the predictions **after the fact**. Transcribing that result exactly - prevalence estimates that use no labels at all (P1 mean prediction, P2 EM) had a negative recovery in both datasets (P2 at -17.4% / -30.7%), and BBSE (P3), which uses the training labels only, was **mixed** at DILIrank 5.6% / DICTrank -45.4%. This section goes the other way - it fixes things **at the training stage**.

In §18, **DILIrank's** model trained on 125 post-2010 molecules (AUROC 0.7290) **beat** the pre-2010 model of 640 molecules (0.6476). DICTrank's did not (0.5822 against 0.6198). The question still stands for both, though - "does lowering the weight of the older molecules work."

The weight is w = 0.5^((2010 - approval year) / tau), with tau the half-life in years. With no tau it is uniform weighting, which is the §8 setting. A hard cutoff (training on the most recent K years only) was also run as a comparison. The held-out set is fixed at everything post-2010 in every setting.

**The effective sample size n_eff = (sum w)^2/sum w^2 has to be read alongside.** Weighting is not free - the more it concentrates on the recent side, the smaller the effective sample.

**DILIrank**

| Setting | Train n | Effective n | Train positive rate | Gap | AUROC | ECE | ECE 95% CI | Calibration slope | Reliability | Resolution |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform weights (= §8) | 640 | 640.0 | 0.6547 | +0.3470 | 0.6476 | 0.4384 | [0.3741, 0.5270] | 0.2700 | 0.2327 | 0.0191 |
| half-life 30 years | 640 | 553.7 | 0.6893 | +0.3816 | 0.6501 | 0.4424 | [0.3779, 0.5337] | 0.2597 | 0.2378 | 0.0172 |
| half-life 20 years | 640 | 486.9 | 0.6995 | +0.3918 | 0.6493 | 0.4448 | [0.3776, 0.5354] | 0.2590 | 0.2367 | 0.0094 |
| half-life 15 years | 640 | 426.4 | 0.7057 | +0.3980 | 0.6399 | 0.4567 | [0.3840, 0.5407] | 0.2433 | 0.2415 | 0.0141 |
| half-life 10 years | 640 | 333.3 | 0.7096 | +0.4019 | 0.6458 | 0.4615 | [0.3953, 0.5473] | 0.2674 | 0.2464 | 0.0151 |
| half-life 7 years | 640 | 255.0 | 0.7047 | +0.3970 | 0.6508 | 0.4543 | [0.3905, 0.5420] | 0.2970 | 0.2440 | 0.0202 |
| half-life 5 years | 640 | 189.6 | 0.6914 | +0.3838 | 0.6375 | 0.4587 | [0.3871, 0.5356] | 0.3130 | 0.2364 | 0.0240 |
| half-life 3 years | 640 | 111.9 | 0.6590 | +0.3513 | 0.6586 | 0.4385 | [0.3674, 0.5139] | 0.3998 | 0.2134 | 0.0207 |
| last 30 years only | 367 | 367.0 | 0.7384 | +0.4307 | 0.6173 | 0.5121 | [0.4408, 0.5949] | 0.2214 | 0.2937 | 0.0101 |
| last 20 years only | 272 | 272.0 | 0.7574 | +0.4497 | 0.6512 | 0.5180 | [0.4469, 0.5932] | 0.2832 | 0.2955 | 0.0251 |
| last 15 years only | 221 | 221.0 | 0.7421 | +0.4344 | 0.6698 | 0.5047 | [0.4311, 0.5820] | 0.3058 | 0.2862 | 0.0167 |
| last 10 years only | 124 | 124.0 | 0.6774 | +0.3697 | 0.6466 | 0.4693 | [0.4008, 0.5536] | 0.2748 | 0.2566 | 0.0148 |

**DICTrank**

| Setting | Train n | Effective n | Train positive rate | Gap | AUROC | ECE | ECE 95% CI | Calibration slope | Reliability | Resolution |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform weights (= §8) | 652 | 652.0 | 0.7699 | +0.1557 | 0.6198 | 0.2702 | [0.2251, 0.3347] | 0.2223 | 0.0818 | 0.0125 |
| half-life 30 years | 652 | 573.7 | 0.7837 | +0.1695 | 0.5975 | 0.2809 | [0.2319, 0.3426] | 0.1956 | 0.0843 | 0.0066 |
| half-life 20 years | 652 | 512.7 | 0.7884 | +0.1741 | 0.5712 | 0.2664 | [0.2246, 0.3346] | 0.1573 | 0.0830 | 0.0034 |
| half-life 15 years | 652 | 455.9 | 0.7918 | +0.1775 | 0.5557 | 0.2810 | [0.2318, 0.3422] | 0.1244 | 0.0909 | 0.0098 |
| half-life 10 years | 652 | 365.0 | 0.7957 | +0.1815 | 0.5343 | 0.2804 | [0.2329, 0.3432] | 0.0807 | 0.0912 | 0.0038 |
| half-life 7 years | 652 | 284.1 | 0.7979 | +0.1836 | 0.5047 | 0.2818 | [0.2324, 0.3408] | 0.0242 | 0.0925 | 0.0056 |
| half-life 5 years | 652 | 213.9 | 0.7994 | +0.1852 | 0.4792 | 0.2679 | [0.2203, 0.3320] | -0.0395 | 0.0841 | 0.0050 |
| half-life 3 years | 652 | 129.0 | 0.8053 | +0.1911 | 0.5163 | 0.2258 | [0.1861, 0.2935] | 0.0438 | 0.0657 | 0.0026 |
| last 30 years only | 414 | 414.0 | 0.8043 | +0.1901 | 0.5413 | 0.3197 | [0.2676, 0.3793] | 0.0844 | 0.1141 | 0.0084 |
| last 20 years only | 309 | 309.0 | 0.8058 | +0.1916 | 0.4938 | 0.3252 | [0.2768, 0.3905] | -0.0147 | 0.1178 | 0.0069 |
| last 15 years only | 252 | 252.0 | 0.7897 | +0.1755 | 0.4933 | 0.3171 | [0.2710, 0.3828] | -0.0079 | 0.1204 | 0.0101 |
| last 10 years only | 143 | 143.0 | 0.7692 | +0.1550 | 0.4870 | 0.2748 | [0.2302, 0.3367] | -0.0185 | 0.0957 | 0.0034 |
| last 5 years only | 70 | 70.0 | 0.7857 | +0.1715 | 0.5267 | 0.2816 | [0.2373, 0.3519] | 0.0582 | 0.0931 | 0.0096 |

### 20.1 A protocol for choosing tau without looking at the future

Seeing the whole sweep on the held-out set and picking the best tau is held-out leakage. So pre-2010 is split again - an inner training set before 2000 and an inner held-out set of 2000-2009. The tau* with the minimum ECE on the inner held-out set is chosen, and with that tau* **all** of pre-2010 is retrained and evaluated on post-2010. It looks at no future data, so it is a rule that could actually be deployed.

| Dataset | Uniform ECE (= §8) | Honest-choice tau* | Honest-choice ECE | Against uniform | Sweep minimum (held-out inspected, an upper bound) |
|---|---|---|---|---|---|
| DILIrank | 0.4384 | half-life 30 years | 0.4424 | +0.0040 (worse 0.9%) | 0.4384 (uniform weights (= §8)) |
| DICTrank | 0.2702 | half-life 3 years | 0.2258 | -0.0444 (better 16.4%) | 0.2258 (half-life 3 years) |

**No tau beat uniform weighting for DILIrank** - the sweep minimum is uniform itself (0.4384), and the honest choice is 0.4424, worse by 0.9%. Every hard cutoff was worse still.

**DICTrank's 16.4% improvement is paid for in resolution.** At the honest choice tau*=3 years the ECE falls from 0.2702 to 0.2258, but the Murphy resolution drops from 0.0125 to 0.0026, **about a fifth of what it was**, and AUROC goes from 0.6198 to 0.5163, the calibration slope from 0.2223 to 0.0438 and the effective sample from 652 to 129. Flattening the predictions brings ECE down - it just makes the model useless. **Calling that an improvement on ECE alone is the very error this paper criticises.**

**One thing is salvaged methodologically** - the honest protocol found the sweep's optimum for DICTrank without looking at the future. The setting it chose was useless; the selection rule itself worked. The limitation remains that the inner shift (prevalence +0.0282 / -0.0009) is far smaller than the actual shift (-0.3470 / -0.1557).

**This section's DICTrank conclusion is not "the ECE does not fall", however.** In §29's paired test that ECE improvement (change of -0.0444) has an interval containing 0 (-0.0836, +0.0023) and **the interval allows an improvement of as much as 59.6% of the gap** (verdict withheld). So the grounds for rejecting recency weighting for DICTrank are **not that the ECE does not fall but the resolution collapse recorded above** - that side is clear from the point estimates alone (resolution 0.0125 -> 0.0026). For DILIrank the largest improvement the interval allows is only 8.1% of the gap, so "there is no usable improvement" can be written as it stands.

### 20.2 A predictive test of §19's law - a partial failure

§19 said the calibration error is a function of the training-held-out prevalence gap. Recency weighting changes the training positive rate, so the gap changes too. The ECE change can then **be computed in advance** from §19's slope alone. This is not a post-hoc explanation but an a-priori predictive test in an independent experiment.

| Dataset | Setting | Gap | Change in absolute gap | Predicted ECE change | Observed ECE change | Difference |
|---|---|---|---|---|---|---|
| DILIrank | half-life 30 years | +0.3816 | +0.0346 | +0.0223 | +0.0040 | -0.0184 |
| DILIrank | half-life 20 years | +0.3918 | +0.0448 | +0.0289 | +0.0064 | -0.0226 |
| DILIrank | half-life 15 years | +0.3980 | +0.0510 | +0.0330 | +0.0182 | -0.0148 |
| DILIrank | half-life 10 years | +0.4019 | +0.0549 | +0.0355 | +0.0231 | -0.0124 |
| DILIrank | half-life 7 years | +0.3970 | +0.0500 | +0.0323 | +0.0159 | -0.0165 |
| DILIrank | half-life 5 years | +0.3838 | +0.0368 | +0.0238 | +0.0202 | -0.0035 |
| DILIrank | half-life 3 years | +0.3513 | +0.0043 | +0.0028 | +0.0001 | -0.0027 |
| DICTrank | half-life 30 years | +0.1695 | +0.0138 | +0.0079 | +0.0107 | +0.0028 |
| DICTrank | half-life 20 years | +0.1741 | +0.0184 | +0.0106 | -0.0037 | -0.0144 |
| DICTrank | half-life 15 years | +0.1775 | +0.0218 | +0.0126 | +0.0108 | -0.0017 |
| DICTrank | half-life 10 years | +0.1815 | +0.0258 | +0.0148 | +0.0102 | -0.0046 |
| DICTrank | half-life 7 years | +0.1836 | +0.0279 | +0.0161 | +0.0116 | -0.0045 |
| DICTrank | half-life 5 years | +0.1852 | +0.0295 | +0.0170 | -0.0023 | -0.0192 |
| DICTrank | half-life 3 years | +0.1911 | +0.0354 | +0.0204 | -0.0444 | -0.0648 |

The prediction exceeds the observation in **14** of 12 rows, and the sign disagrees in 3. **The direction is mostly right but the magnitude does not transfer.** §19 was a random split with the training size held fixed, while here the effective sample varies greatly by setting. So §19's slope is **an approximate description and not a transportable quantitative predictor.** It must not be used for more than that in the text.

### 20.3 The objection this section closes

§10.2 shows that label-free prevalence estimation (P1, P2) produces no recovery in either dataset, and this section shows that training-stage recency weighting is no prescription. Putting the two together leaves the conclusion that **a calibration collapse caused by temporal shift cannot be fixed without held-out information.**

What does produce recovery is **only a method that uses the held-out labels** - the prior-shift correction that knows the held-out prevalence (P4) at 37.8% / 11.5%, and Oracle Platt, which uses every held-out label, at 100% by definition. P4's recovery differs greatly by dataset, though (37.8% against 11.5%), so it must not be generalised as 'all you need is the prior'. This is not an avoidable modelling mistake but a problem of what data can be had.

---

## 21. Applicability domain - is the unexplained part concentrated in 'unfamiliar molecules'

§18-§20 explained a substantial part of the ECE excess through prevalence, size and concept shift. The remaining question is **where it is concentrated**. There is one hypothesis a referee is certain to propose - "is it not because the post-2010 molecules are chemically unfamiliar to the training set." If that were right, a prescription would follow: **give no prediction for unfamiliar molecules (an AD filter).**

§14 already produced an ECE stratified by nearest-neighbour Tanimoto, but it cannot be used for a conclusion. (1) There is no per-band random control (§14's summary self-reports this), and (2) the positive rate differs by band while §19 showed that ECE is a function of the prevalence gap, so a between-band difference **could be prevalence confounding.** So here each stratum is given a **size- and prevalence-matched random control**. The underpowered criterion is as in §17.2 (n < 40 or a minority class < 10).

**DILIrank**

| Stratum | n | Positive rate | AUROC | ECE | Mean residual | Control ECE | Ratio | Ratio 95% CI | p |
|---|---|---|---|---|---|---|---|---|---|
| Tanimoto low third | 56 | 0.4107 | 0.5731 | 0.4254 | -0.4254 | 0.2368 | **1.80** | [1.32, 2.38] | 0.0323 |
| Tanimoto middle third | 48 | 0.2292 | 0.4816 | 0.5897 | -0.4892 | 0.3429 | **1.72** | [1.39, 2.08] | 0.0323 |
| Tanimoto high third | 52 | 0.2692 | 0.8214 | 0.3764 | -0.3634 | 0.3211 | **1.17** | [0.87, 1.58] | 0.1935 |
| scaffold seen | 34 | — | — | — | — | — | — | — | underpowered |
| scaffold new | 122 | 0.3361 | 0.6022 | 0.4518 | -0.4308 | 0.2622 | **1.72** | [1.48, 2.10] | 0.0323 |

**DICTrank**

| Stratum | n | Positive rate | AUROC | ECE | Mean residual | Control ECE | Ratio | Ratio 95% CI | p |
|---|---|---|---|---|---|---|---|---|---|
| Tanimoto low third | 90 | 0.6111 | 0.5512 | 0.3085 | -0.2216 | 0.2102 | **1.47** | [1.06, 1.95] | 0.0323 |
| Tanimoto middle third | 88 | 0.5909 | 0.6031 | 0.3123 | -0.2681 | 0.2173 | **1.44** | [1.05, 1.90] | 0.0323 |
| Tanimoto high third | 89 | 0.6404 | 0.7171 | 0.2724 | -0.2039 | 0.1852 | **1.47** | [1.01, 2.01] | 0.0323 |
| scaffold seen | 50 | 0.6000 | 0.7883 | 0.2820 | -0.2336 | 0.2457 | **1.15** | [0.68, 1.66] | 0.1613 |
| scaffold new | 217 | 0.6175 | 0.5820 | 0.2813 | -0.2304 | 0.2051 | **1.37** | [1.10, 1.73] | 0.0323 |

**The calibration collapse happens everywhere in chemical space.** Of the 9 strata that can be computed, **7 have a ratio whose confidence-interval lower bound exceeds 1.** That is, whether the similarity is high or low and whether the scaffold is seen or new, the time split is worse than a random split of the same size and the same positive rate. It is not a local phenomenon.

One number that came out incidentally - among the post-2010 molecules, **those with a Bemis-Murcko scaffold absent from the training set are 122 / 217 / 78.2% / 81.3%**. It shows the size of the structural unfamiliarity the time split creates in a single number.

### 21.1 The similarity slope - do calibration and discrimination move together

| Dataset | Quantity | Lower minus upper | 95% CI | Contains 0 |
|---|---|---|---|---|
| DILIrank | calibration (ECE ratio) | 0.63 | [-0.04, 1.27] | yes - **no claim possible** |
| DILIrank | discrimination (AUROC) | 0.2484 | [0.0239, 0.4510] | no |
| DICTrank | calibration (ECE ratio) | -0.01 | [-0.70, 0.66] | yes - **no claim possible** |
| DICTrank | discrimination (AUROC) | 0.1656 | [0.0019, 0.3337] | no |

**Discrimination does vary with similarity** - the AUROC difference between the top and bottom thirds is 0.2484 / 0.1656 and neither confidence interval contains 0. It runs in the same direction as Sheridan et al.'s observation that molecules more similar to the training set are discriminated better.

**No change could be detected in the calibration ratio on the same sample** - both intervals contain 0. **But it has to stop here.** The contrast 'one is significant and the other is not' is not a test that the two effects differ, and the two quantities are on different scales and cannot be compared directly. Besides, the calibration-side interval allows a slope as large as 1.27. So **'calibration is unrelated to similarity' is not established.** Only two lines can be said - discrimination varies with similarity, and no change could be found in the calibration ratio at this sample size.

The calibration-side interval reflects only the held-out resampling and does not carry the control's resampling variability, so it is **narrower than it really is.** Since even that narrow interval contains 0, a claim that there is a slope stands even less.

### 21.2 An AD filter is no prescription

"Give no prediction for the most unfamiliar x%" was run over x = 0-50%, with **a control that discards the same number at random** set alongside. The predictions are fixed, so there is no refit. If the two agree, the filter did not pick out the difficult molecules but simply shrank the sample.

**DILIrank**

| Discarded | Application rate | Remaining n | ECE | AUROC | ECE of the random discard | Difference |
|---|---|---|---|---|---|---|
| 0.0% | 1.000 | 156 | 0.4384 | 0.6476 | 0.4384 | -0.0000 |
| 10.0% | 0.897 | 140 | 0.4333 | 0.6556 | 0.4413 | -0.0079 |
| 20.0% | 0.801 | 125 | 0.4288 | 0.6654 | 0.4434 | -0.0147 |
| 30.0% | 0.699 | 109 | 0.4650 | 0.6531 | 0.4447 | +0.0204 |
| 40.0% | 0.603 | 94 | 0.4741 | 0.6604 | 0.4469 | +0.0272 |
| 50.0% | 0.500 | 78 | 0.4700 | 0.6557 | 0.4521 | +0.0179 |

**DICTrank**

| Discarded | Application rate | Remaining n | ECE | AUROC | ECE of the random discard | Difference |
|---|---|---|---|---|---|---|
| 0.0% | 1.000 | 267 | 0.2702 | 0.6198 | 0.2702 | +0.0000 |
| 10.0% | 0.899 | 240 | 0.2965 | 0.6160 | 0.2726 | +0.0239 |
| 20.0% | 0.801 | 214 | 0.2952 | 0.6426 | 0.2749 | +0.0204 |
| 30.0% | 0.700 | 187 | 0.2856 | 0.6570 | 0.2766 | +0.0090 |
| 40.0% | 0.599 | 160 | 0.2500 | 0.6846 | 0.2792 | -0.0292 |
| 50.0% | 0.498 | 133 | 0.2785 | 0.7058 | 0.2820 | -0.0034 |

The difference column has to be negative for the filter to be worth anything, and in **10** of the 7 settings other than 0% it is **positive instead**. The sign is not consistent and the magnitude is small - it is noise. **An AD filter is no prescription.** The most natural remedy a referee would propose is closed off by a design with a control.

### 21.3 A correction to §14's table

The ECE by similarity band in §14 cannot be used for between-band comparison because the positive rate differs by band (in this section's table too, DILIrank has 0.4107 / 0.2292 / 0.2692). **This section's ratio, with a control attached, replaces §14's raw ECE.** §14's table must be read as descriptive only.

---

## 22. The decision curve - the decision cost of the calibration collapse

§8-§21 speak in the language of metrics. The next question a reader is certain to ask is **"so what changes when it is used"**. Net benefit fills that gap - NB(p_t) = TP/N - (FP/N) x p_t/(1-p_t). The threshold probability p_t is the ratio at which the decision-maker holds 'the cost of missing one positive' against 'the cost of wrongly screening out one negative'.

**A note on interpretation.** A 'positive call' in toxicity prediction is not administration but **further testing or a hold**. Also, NB depends directly on the held-out prevalence, so the NB of the time split and that of a random split cannot be compared on the same scale. The table below must be read only as **a comparison within the same held-out set, changing only the calibration method**.

**DILIrank** (held out 156, positive rate 0.3077)

| p_t | all positive | time split without recalibration | time split + Platt (training set) | time split + prior-shift correction |
|---|---|---|---|---|
| 0.05 | +0.2713 | +0.2740 | +0.2598 | +0.2696 |
| 0.10 | +0.2308 | +0.2322 | +0.2222 | +0.2215 |
| 0.15 | +0.1855 | +0.1938 | +0.1817 | +0.1753 |
| 0.20 | +0.1346 | +0.1522 | +0.1426 | +0.1362 |
| 0.25 | +0.0769 | +0.1068 | +0.0876 | +0.0983 |
| 0.30 | +0.0110 | +0.0549 | +0.0403 | +0.0559 |
| 0.40 | -0.1538 | -0.0791 | -0.0791 | -0.0342 |
| 0.50 | -0.3846 | -0.2500 | -0.2436 | -0.1346 |
| 0.60 | -0.7308 | -0.4583 | -0.4872 | -0.2564 |

**DICTrank** (held out 267, positive rate 0.6142)

| p_t | all positive | time split without recalibration | time split + Platt (training set) | time split + prior-shift correction |
|---|---|---|---|---|
| 0.05 | +0.5939 | +0.5902 | +0.5687 | +0.5866 |
| 0.10 | +0.5714 | +0.5643 | +0.5402 | +0.5605 |
| 0.15 | +0.5462 | +0.5393 | +0.5171 | +0.5263 |
| 0.20 | +0.5178 | +0.5047 | +0.4916 | +0.4972 |
| 0.25 | +0.4856 | +0.4719 | +0.4557 | +0.4607 |
| 0.30 | +0.4489 | +0.4345 | +0.4179 | +0.4147 |
| 0.40 | +0.3571 | +0.3408 | +0.3433 | +0.3446 |
| 0.50 | +0.2285 | +0.2247 | +0.2397 | +0.2210 |
| 0.60 | +0.0356 | +0.0787 | +0.0730 | +0.1030 |

**In DILIrank the uncorrected model has a negative net benefit for p_t >= 0.40** (lowest -0.4583). A model with an AUROC of 0.6476 is **worse than doing nothing** in that range. It is a loss invisible to a discrimination metric, and exactly what this paper set out to measure.

In **DICTrank**, by contrast, **the uncorrected NB is at or above 0 across the whole range.** The loss at the level of a decision also parts by dataset - the same direction as what §18 (concept shift) and §21 (the similarity slope) showed.

| Dataset | Calibration method | Largest NB difference against uncorrected | Smallest | Mean for p_t >= 0.40 |
|---|---|---|---|---|
| DILIrank | B. time split + Platt (training set) | +0.0064 (p_t 0.50) | -0.0288 (p_t 0.60) | -0.0075 |
| DILIrank | C. time split + prior-shift correction | +0.2019 (p_t 0.60) | -0.0185 (p_t 0.15) | +0.1207 |
| DICTrank | B. time split + Platt (training set) | +0.0150 (p_t 0.50) | -0.0241 (p_t 0.10) | +0.0040 |
| DICTrank | C. time split + prior-shift correction | +0.0243 (p_t 0.60) | -0.0198 (p_t 0.30) | +0.0081 |

**Only a correction that uses the held-out labels (the prior-shift correction) recovers meaningfully.** Platt inside the training set brings back almost nothing, which is consistent with Platt's small ECE recovery in §10.

**That the relation is not monotone has to be stated alongside.** An over-predicting model behaves close to 'all positive' at a low threshold probability, so its loss is small in that range. The loss appears at a **high threshold probability**, where false positives are avoided. This asymmetry is due to the **direction** of the over-prediction, and a model whose direction is the opposite could show the opposite. So it must not be generalised as 'a large ECE means a large decision loss'.

---

## 23. Class weighting at training time - correcting after the fact against preventing in advance

Since §19 put the calibration error as a function of the prevalence gap, the most natural prescription is **to move the effective prevalence towards the held-out set at the training stage**. What has been tested so far is only the post-hoc prior-shift correction (§10's D) and weighting along the time axis (§20); **weighting along the label axis** was empty. The target prevalence is created with XGBoost's positive weight and the model trained.

**DILIrank** (training positive rate 0.6547 -> held-out positive rate 0.3077, gap -0.3470)

| Setting | Target prevalence | Positive weight | AUROC | ECE | ECE 95% CI | Calibration slope | Resolution |
|---|---|---|---|---|---|---|---|
| W0. no weighting (= §8) | — | 1.000 | 0.6476 | 0.4384 | [0.3741, 0.5270] | 0.2700 | 0.0191 |
| W2. prevalence misspecified by -0.20 | 0.1077 | 0.064 | 0.6389 | 0.2279 | [0.1712, 0.3087] | 0.2525 | 0.0171 |
| W2. prevalence misspecified by -0.10 | 0.2077 | 0.138 | 0.6516 | 0.3157 | [0.2561, 0.3985] | 0.2716 | 0.0161 |
| W1. held-out prevalence matched (oracle) | 0.3077 | 0.234 | 0.6503 | 0.3504 | [0.2879, 0.4345] | 0.2876 | 0.0188 |
| W3. prevalence misspecified by +0.10 | 0.4077 | 0.363 | 0.6590 | 0.3804 | [0.3168, 0.4630] | 0.2913 | 0.0185 |
| W3. prevalence misspecified by +0.20 | 0.5077 | 0.544 | 0.6582 | 0.4064 | [0.3392, 0.4893] | 0.2971 | 0.0194 |
| P. post-hoc prior-shift correction (§10 D) | 0.3077 | — | 0.6476 | 0.3043 | [0.2365, 0.3798] | 0.2700 | 0.0138 |

**DICTrank** (training positive rate 0.7699 -> held-out positive rate 0.6142, gap -0.1557)

| Setting | Target prevalence | Positive weight | AUROC | ECE | ECE 95% CI | Calibration slope | Resolution |
|---|---|---|---|---|---|---|---|
| W0. no weighting (= §8) | — | 1.000 | 0.6198 | 0.2702 | [0.2251, 0.3347] | 0.2223 | 0.0125 |
| W2. prevalence misspecified by -0.20 | 0.4142 | 0.211 | 0.5786 | 0.2127 | [0.1699, 0.2823] | 0.1823 | 0.0162 |
| W2. prevalence misspecified by -0.10 | 0.5142 | 0.316 | 0.5964 | 0.2358 | [0.1894, 0.2991] | 0.1965 | 0.0151 |
| W1. held-out prevalence matched (oracle) | 0.6142 | 0.476 | 0.6006 | 0.2356 | [0.1949, 0.3052] | 0.2147 | 0.0099 |
| W3. prevalence misspecified by +0.10 | 0.7142 | 0.747 | 0.6070 | 0.2722 | [0.2205, 0.3295] | 0.2127 | 0.0094 |
| W3. prevalence misspecified by +0.20 | 0.8142 | 1.310 | 0.6241 | 0.2818 | [0.2337, 0.3434] | 0.2451 | 0.0155 |
| P. post-hoc prior-shift correction (§10 D) | 0.6142 | — | 0.6198 | 0.2428 | [0.1867, 0.2980] | 0.2222 | 0.0201 |

**Taking the held-out prevalence itself as the target is not optimal.** In DILIrank, DICTrank the setting with the minimum ECE is not W1 (oracle) but **W2. prevalence misspecified by -0.20** (0.2279 against 0.3504). So the damage is not a pure prior shift, and the weighting changes not only the intercept but the fit itself. This result **refutes** the simple prescription 'just match the prevalence'.

| Dataset | Worse among the under-specified | Worse among the over-specified | Post-hoc (§10 D) ECE | A-priori (W1) ECE | Which is better |
|---|---|---|---|---|---|
| DILIrank | 0/2 | 0/2 | 0.3043 | 0.3504 | post-hoc correction |
| DICTrank | 0/2 | 2/2 | 0.2428 | 0.2356 | weighting at training time |

**Under- and over-specification are not symmetric** - setting the target prevalence below the actual one is safe, while setting it above can come out worse than no weighting. And there is no consistent winner between post-hoc and a-priori. Both methods **need to know the held-out prevalence**, and §10.2 showed that attempts to estimate that value without labels fail, so both have to be read as **upper bounds rather than deployable prescriptions**.

---

## 24. Label-binarisation sensitivity - is the conclusion a product of the label threshold

Both raw datasets carry three-level labels. The main analysis grouped the middle and top grades together as positive. Another choice used in the literature is to take **the top grade alone as positive**, which drops the positive rate to less than half. **This paper's central claim hangs on the prevalence gap, and it is this choice that sets that prevalence.** §16 (curation sensitivity) covers three decisions but the label threshold was not among them.

| Dataset | Label definition | Held-out positive n | Train positive rate | Held-out positive rate | Gap | Time-split ECE |
|---|---|---|---|---|---|---|
| DILIrank | L1 less+most | 48 | 0.6547 | 0.3077 | -0.3470 | 0.4384 |
| DILIrank | L2 most only | 21 | 0.2031 | 0.1346 | -0.0685 | 0.2026 |
| DICTrank | L1 less+most | 164 | 0.7699 | 0.6142 | -0.1557 | 0.2702 |
| DICTrank | L2 most only | 78 | 0.2684 | 0.2921 | +0.0237 | 0.1624 |

| Dataset | Label definition | R1 ratio | R2 ratio | R3 ratio | R1 p | R3 p | All ratios >1 | Ladder monotone |
|---|---|---|---|---|---|---|---|---|
| DILIrank | L1 less+most | 3.44 | 1.75 | 1.36 | 0.0099 | 0.0099 | yes | yes |
| DILIrank | L2 most only | 1.79 | 2.29 | 2.21 | 0.0099 | 0.0099 | yes | **no** |
| DICTrank | L1 less+most | 2.00 | 1.42 | 1.20 | 0.0099 | 0.0198 | yes | yes |
| DICTrank | L2 most only | 1.35 | 1.26 | 1.23 | 0.0693 | 0.1089 | yes | yes |

**The phenomenon itself survives** - the ECE ratio exceeds 1 under all four conditions. But two things have to be stated alongside.

First, **the headline ratio is specific to the main label definition.** Taking the top grade alone as positive makes the prevalence gap almost vanish and brings the time-split ECE down sharply. This can be read as **§19's law reproduced in an experiment not designed for it** - the gap was reduced and the calibration error fell with it. Changing the label changes the task difficulty and the resolution as well, though, so it is not §19's clean test.

Second, **in DICTrank/L2 most only the ratio after control is not statistically significant** (R3 p >= 0.05). The scope of the claim has to be stated as being under the main label definition.
Also, **in DILIrank/L2 most only the prevalence ladder's monotone order (R1 > R2 > R3) does not hold.** It is because the gap is almost 0 and there is nothing to match, but as long as the ladder is used as core evidence it has to be written down as it is.

**L2 has few positive samples** (a few dozen held-out positives). So L1's and L2's ratios must not be subtracted from each other for comparison; each must be compared only against its own control.

---

## 25. Against a constant predictor - can those probabilities be used

To speak of the calibration collapse as "how bad" needs something to compare against. Brier scores were compared directly against three constant predictors that need no training at all. **C0** gives the training positive rate to every molecule (and is deployable). **C1** is 0.5. **C2** uses the held-out positive rate, so it is an oracle and an unattainable reference. BSS (Brier Skill Score) = 1 - Brier(model)/Brier(C0), and a positive value means better than C0.

**DILIrank 2.0 (hepatotoxicity)** - train 640 / held out 156, training positive rate 0.6547, held-out positive rate 0.3077

| Predictor | Time-split Brier | Time-split BSS | Time-split ECE | Random-split Brier | Random-split BSS |
|---|---|---|---|---|---|
| **model (XGBoost)** | **0.4271** | **-0.2809** | 0.4384 | 0.2302 | +0.0868 |
| C0. constant = training positive rate | 0.3334 | +0.0000 | 0.3470 | 0.2521 | +0.0000 |
| C1. constant = 0.5 | 0.2500 | +0.2502 | 0.1923 | 0.2500 | +0.0084 |
| C2. constant = held-out positive rate (oracle) | 0.2130 | +0.3611 | 0.0000 | 0.2485 | +0.0143 |

**DICTrank (cardiotoxicity)** - train 652 / held out 267, training positive rate 0.7699, held-out positive rate 0.6142

| Predictor | Time-split Brier | Time-split BSS | Time-split ECE | Random-split Brier | Random-split BSS |
|---|---|---|---|---|---|
| **model (XGBoost)** | **0.3050** | **-0.1676** | 0.2702 | 0.1811 | +0.0272 |
| C0. constant = training positive rate | 0.2612 | +0.0000 | 0.1557 | 0.1862 | +0.0000 |
| C1. constant = 0.5 | 0.2500 | +0.0429 | 0.1142 | 0.2500 | -0.3427 |
| C2. constant = held-out positive rate (oracle) | 0.2370 | +0.0928 | 0.0000 | 0.1842 | +0.0108 |

**On the time split the model's probabilities are worse than a constant.** Of the three constants, the number with a smaller Brier than the model is 3/3 for DILIrank and 3/3 for DICTrank. The BSS against C0, the only constant usable in a deployment situation, is **-0.2809 / -0.1676**, negative in both.

**Splitting the same data at random flips the sign.** The number of constants the model beats on Brier is 3/3 for DILIrank and 3/3 for DICTrank, and the BSS against C0 is **+0.0868 / +0.0272**, positive in both. The features, model, hyperparameters and seed are unchanged and the only thing that changed is the splitting axis. **The same pipeline is judged "better than a constant" on a random split and "worse than a constant" on the time split.**

**Discrimination did not collapse with it.** On the same time split the AUROC is 0.6476 / 0.6198, above 0.5 (§5's permutation test). A constant predictor gives every molecule the same value, so it has no ranking and no AUROC can be defined. That is, the model holds information a constant does not (resolution 0.0191 / 0.0125 > 0) and yet loses on Brier because the location of its probabilities is wrong (reliability 0.2327 / 0.0818). **Usable as a ranking and not usable as a probability** - this section puts that claim of the paper into one table.

### 25.1 Do recalibrated probabilities beat a constant - only on one side

§10's recalibration results were converted to the same C0 basis. C0's Brier is set by the held-out labels and the training positive rate alone, independent of the model (DILIrank 0.3334, DICTrank 0.2612), so it can also be compared with probabilities from other scripts.

| Dataset | Recalibration method | Brier | BSS against C0 | Beats C0 |
|---|---|---|---|---|
| DILIrank | A. none (fit on all training data) | 0.4229 | -0.2682 | no |
| DILIrank | A'. none (calibration set held out of the fit) | 0.4303 | -0.2905 | no |
| DILIrank | B. Platt (inside the training set) | 0.3745 | -0.1232 | no |
| DILIrank | C. isotonic (inside the training set) | 0.3879 | -0.1633 | no |
| DILIrank | D. prior-shift correction | 0.3079 | +0.0764 | yes |
| DILIrank | E. oracle Platt (upper bound) | 0.1987 | +0.4040 | yes |
| DICTrank | A. none (fit on all training data) | 0.3073 | -0.1765 | no |
| DICTrank | A'. none (calibration set held out of the fit) | 0.3166 | -0.2120 | no |
| DICTrank | B. Platt (inside the training set) | 0.2572 | +0.0153 | yes |
| DICTrank | C. isotonic (inside the training set) | 0.2569 | +0.0164 | yes |
| DICTrank | D. prior-shift correction | 0.2873 | -0.1001 | no |
| DICTrank | E. oracle Platt (upper bound) | 0.2305 | +0.1176 | yes |

**Platt recalibration inside the training set still does not beat C0 for DILIrank** (BSS -0.1232). For DICTrank it barely does (+0.0153). The prior-shift correction, which assumes the held-out positive rate is known, beats it for DILIrank (+0.0764) and does not for DICTrank (-0.1001). **That is, there is not one method of which "recalibration at least beats a constant" can be said for both datasets** - none among the deployable methods, and the method that works differs between the datasets. This reconfirms §10's "no single recommendation can be made" in Brier units.

**Four things to state when citing this section.**

1. **C2 is an oracle.** It is a constant built using the held-out labels, so it is not an "attainable constant". BSS is referenced to C0, and C0 is also the only constant usable in a deployment situation.
2. **Brier carries calibration and discrimination together.** The reason the model loses is exactly what §7's decomposition says - the reliability term. It is not a new fact but §7 rewritten in practical units.
3. **Row A of §25.1 differs numerically from the model row of §25's main table** (Brier 0.4229 against 0.4271). It is because the §10 script sorts the rows by approval year before fitting, and that spread is inside §9.3's seed range (see §10's note). So §25.1 is read only for **whether C0 is beaten** and the point estimates come from each section's own.
4. **The sign of BSS hangs on the definition of C0.** C0 is taken as "the training positive rate" because that is the value actually known at deployment time. Were C1 (0.5) used as the reference, DILIrank's time-split BSS would be -0.7083 - still negative.

§22's decision curve shows the same conclusion as net benefit by threshold probability. The two sections are the same fact in different units - Brier here, decision units there.

---

## 26. Confidence intervals for the ECE ratio - attaching uncertainty to the effect size

The ratios reported in §8 and §9 are point estimates. The numerator (the time-split ECE) comes from one held-out set and the denominator is the mean of 200 control repeats. Both sides have sampling error, so an interval was attached to the ratio - the numerator from 4,000 held-out bootstrap draws, and the denominator by redrawing the control repeats within the same resample. **This table is the interval of that effect size point 5 of §15.1 meant by "use the effect size instead of p".**

| Dataset | Control design | Control ECE | Ratio | Ratio 95% CI (numerator+denominator) | Ratio 95% CI (numerator only) | ECE difference 95% CI | Excludes 1 |
|---|---|---|---|---|---|---|---|
| DILIrank | R1. random (standard) | 0.1309 | **3.35** | [2.88, 4.01] | [2.88, 3.99] | [+0.2458, +0.3917] | yes |
| DILIrank | R2. random + held-out rate matched | 0.2495 | **1.76** | [1.51, 2.10] | [1.51, 2.09] | [+0.1271, +0.2731] | yes |
| DILIrank | R3. random + train and held-out rates matched | 0.3211 | **1.37** | [1.17, 1.63] | [1.17, 1.63] | [+0.0557, +0.2020] | yes |
| DICTrank | R1. random (standard) | 0.1299 | **2.08** | [1.75, 2.59] | [1.76, 2.59] | [+0.0979, +0.2070] | yes |
| DICTrank | R2. random + held-out rate matched | 0.1866 | **1.45** | [1.22, 1.81] | [1.22, 1.80] | [+0.0417, +0.1503] | yes |
| DICTrank | R3. random + train and held-out rates matched | 0.2226 | **1.21** | [1.02, 1.52] | [1.02, 1.51] | [+0.0054, +0.1143] | yes |

**In all six settings the ratio interval's lower bound exceeds 1.** The lowest lower bound is 1.02 (DICTrank, R3. random + train and held-out rates matched). So "even after controlling prevalence fully on both sides, the time split's calibration error is larger" can be said at the level of effect size without a p value. The ECE difference intervals all exclude 0 as well, with the lowest lower bound at +0.0054.

**That the margin is narrow has to be stated too.** DICTrank's R3. random + train and held-out rates matched lower bound of 1.024 sits almost on 1. This one cell corresponds to §8's most conservative control, so **the claim goes as far as "the ratio is above 1 even after control" and cannot be stretched to "the ratio is large".** The other five cells have lower bounds of 1.17 or above.

**The uncertainty comes almost entirely from the held-out size.** Including the denominator's (the control repeats') variability widens the interval by a factor of only 0.9998-1.0119 (a cell below 1 is resampling noise). With 200 control repeats the denominator is stable enough, and what widens the interval is the held-out n (156 / 267). **So the only way to narrow this interval is not to increase the control repeats but to increase the held-out molecules.**

> **Do not mix the ratio and the difference.** The ratio takes a different value with a different denominator (§8), while the difference is in ECE units as they are. When citing a ratio in the text, give the control design and this interval with it.

---

## 27. Calibration metrics that do not depend on binning - is the conclusion a product of ECE as a metric

Every number from §6 through §26 came from the single metric ECE. A referee who knows the calibration literature asks two questions. **Does it not change with the number of bins** (§9.4 answers that - the conclusions hold over equal-width and equal-mass binning x 5, 10, 15 and 20 bins). And **is ECE not an upwards-biased estimator** (there has been no answer until now). With held-out sets of only 156 and 267, even a perfectly calibrated model gives an ECE above 0 because each bin's observed rate differs by chance from its mean prediction.

So the same comparison was redone with **three metrics that use no bins**.

| Metric | Definition | Uses bins |
|---|---|---|
| ICI · E50 · E90 · Emax | a loess calibration curve f(p) is fitted on the held-out set and the mean, median, 90th percentile and maximum of abs(p - f(p)) taken (Austin & Steyerberg 2019) | no (a smoothing span frac is chosen) |
| Spiegelhalter z | sum(y-p)(1-2p) / sqrt(sum(1-2p)^2 p(1-p)). The null hypothesis is "the predicted probabilities are the true ones" | no (no arbitrary choice at all) |
| bias-removed ECE | the predictions are fixed and y\* ~ Bernoulli(p) generated repeatedly to build a null distribution of ECE, whose mean is subtracted from the observed ECE. That null sample is **perfectly calibrated by construction** | uses ECE but subtracts its bias |

**DILIrank 2.0 (hepatotoxicity)**

| Split | n | ECE | Bias-removed ECE | ICI | E50 | E90 | Emax | SH z | Large calibration error | AUROC |
|---|---|---|---|---|---|---|---|---|---|---|
| T. time split | 156 | 0.4384 | 0.3740 | 0.4351 | 0.5480 | 0.5529 | 0.5543 | 21.61 | +0.4244 | 0.6476 |
| R1. random (standard) | 156 | 0.1309 | 0.0553 | 0.1028 | 0.1030 | 0.1728 | 0.1949 | 4.31 | +0.0148 | 0.7376 |
| R2. random + held-out rate matched | 92 | 0.2495 | 0.1492 | 0.2308 | 0.2560 | 0.3891 | 0.4074 | 5.34 | +0.2258 | 0.7382 |
| R3. random + train and held-out rates matched | 92 | 0.3211 | 0.2254 | 0.3050 | 0.3582 | 0.4609 | 0.4736 | 8.34 | +0.3040 | 0.7257 |

**DICTrank (cardiotoxicity)**

| Split | n | ECE | Bias-removed ECE | ICI | E50 | E90 | Emax | SH z | Large calibration error | AUROC |
|---|---|---|---|---|---|---|---|---|---|---|
| T. time split | 267 | 0.2702 | 0.2271 | 0.2605 | 0.2792 | 0.3036 | 0.5238 | 19.49 | +0.2310 | 0.6198 |
| R1. random (standard) | 267 | 0.1299 | 0.0808 | 0.1157 | 0.1099 | 0.1867 | 0.3380 | 7.31 | +0.0439 | 0.7016 |
| R2. random + held-out rate matched | 189 | 0.1866 | 0.1266 | 0.1661 | 0.1822 | 0.2269 | 0.2644 | 9.14 | +0.1368 | 0.7023 |
| R3. random + train and held-out rates matched | 189 | 0.2226 | 0.1681 | 0.2041 | 0.2169 | 0.2789 | 0.3130 | 12.15 | +0.1887 | 0.6933 |

The control rows are the mean of 200 repeats. R2 and R3 subsample to match the positive rate, so their n is smaller (92 / 189) - **do not compare absolute values directly between splits; read only the ratio within the same pair.**

### 27.1 The ratio recomputed with four metrics

| Dataset | Control design | ECE ratio | Bias-removed ratio | ICI ratio | E90 ratio |
|---|---|---|---|---|---|
| DILIrank | R1. random (standard) | 3.35 | **6.76** | 4.23 | 3.20 |
| DILIrank | R2. random + held-out rate matched | 1.76 | **2.51** | 1.88 | 1.42 |
| DILIrank | R3. random + train and held-out rates matched | 1.37 | **1.66** | 1.43 | 1.20 |
| DICTrank | R1. random (standard) | 2.08 | **2.81** | 2.25 | 1.63 |
| DICTrank | R2. random + held-out rate matched | 1.45 | **1.79** | 1.57 | 1.34 |
| DICTrank | R3. random + train and held-out rates matched | 1.21 | **1.35** | 1.28 | 1.09 |

**All 24 cells exceed 1** (6 settings x 4 metrics). The ECE ratio agrees with §8 to six decimal places - because the same seed and the same control design were reproduced independently and only the metric laid on top. So **the conclusion "even after control the time split's calibration is worse" is not a product of ECE as a metric.**

**And removing the bias makes the ratio larger instead - in all 6 settings.** Under R1 it rises from 3.35 to 6.76 (DILIrank) and from 2.08 to 2.81 (DICTrank), and even under the most conservative R3 from 1.37 to 1.66 and 1.21 to 1.35. The reason is simple. The bias is set by n and the prediction distribution, so it enters the numerator and the denominator in a similar absolute amount (0.0645 against 0.0756), and since the denominator (the control ECE 0.1309) is far smaller than the numerator (0.4384), **subtracting the same amount cuts the denominator by proportionally more.** That is, **§8's ratio is not inflated by the bias but is in fact a conservative value.**

**The size of the bias itself is not small.** The share of the time-split ECE that the bias accounts for is 14.7% (DILIrank) / 15.9% (DICTrank). The observed value is above the null distribution's 97.5th percentile (0.0945 / 0.0664) in both datasets, so **the possibility that the calibration collapse is finite-sample noise is excluded.** But **this share has to be given when citing an absolute ECE** - of "the time-split ECE of 0.4384", 0.0645 is a value any model would give (for DICTrank it is 0.2702 of 0.0431).

### 27.2 Three things that must be stated alongside

**1. The random split is not calibrated either.** The Spiegelhalter test rejects the calibration hypothesis not only on the time split (z = 21.61 / 19.49) but **in the controls as well** (z = 4.31-12.15, with a significant share of 96.5%-100.0% of the repeats). So writing this paper's claim as "the random split is calibrated while the time split collapses" is **wrong.** Both are wrong, and the claim is that **they are wrong to different degrees**.
2. **The loess smoothing span (frac = 0.75) is an arbitrary choice.** ICI removes the bins and brings in the choice of a smoothing span instead. So ICI is not used as standalone evidence. Two things were checked instead - **the prevalence ladder (R1 > R2 > R3) holds in 8/8 of the four metrics x two datasets**, and the Spiegelhalter z, which involves no arbitrary choice at all, orders the controls the same way (R1 < R2 < R3: holds in both datasets). So the ordering is created by the design, not by the metric.
3. **The large calibration error is positive in every setting** (time split +0.4244 / +0.2310). It means the mean predicted probability is above the actual positive rate, the same direction as §7's "what collapsed is the intercept, not the variance". On the random split it is +0.0148 / +0.0439, almost 0 - direct evidence that the intercept shift is specific to the time split.

---

## 28. Hyperparameters - did a single fixed setting create the conclusions

Every number from §6 through §27 came from **one setting** of `_shared.make_model()` - `d6/n400/lr0.05/mcw1`. It was never tuned. §9.1's 32 combinations varied **the model type and the molecular representation**, with the hyperparameters fixed per model. So "is it not that an untuned model overfits and its probabilities go wrong" has never been answered.

Depth {3,6,9} x number of trees {200,400,800} x learning rate {0.02,0.05,0.10} x min_child_weight {1,5} = **54 combinations** were evaluated exhaustively. The fixed setting is inside this grid, and that combination's held-out predictions were first checked to be identical to `make_model()`'s, with **a largest difference of 0** (the script is set to stop on the spot otherwise).

### 28.1 The combination chosen from the training set alone (the best that can be done in practice)

The training set was split by year, fitted on the first 75% and the combination chosen on **the last 25%** (the recent window of the training era). The held-out set is not used in the selection at all.

| Dataset | Selection criterion | Chosen combination | Held-out ECE | Held-out AUROC | ECE against fixed |
|---|---|---|---|---|---|
| DILIrank | inner log loss | `d9/n200/lr0.02/mcw1` | 0.4103 | 0.6653 | **-0.0282** |
| DILIrank | inner ECE | `d9/n200/lr0.02/mcw5` | 0.3921 | 0.6601 | **-0.0464** |
| DILIrank | inner AUROC | `d9/n200/lr0.02/mcw1` | 0.4103 | 0.6653 | **-0.0282** |
| DILIrank | (fixed, the paper) | `d6/n400/lr0.05/mcw1` | 0.4384 | 0.6476 | — |
| DICTrank | inner log loss | `d9/n200/lr0.05/mcw5` | 0.2128 | 0.5747 | **-0.0574** |
| DICTrank | inner ECE | `d6/n200/lr0.02/mcw5` | 0.1716 | 0.5968 | **-0.0986** |
| DICTrank | inner AUROC | `d9/n200/lr0.05/mcw5` | 0.2128 | 0.5747 | **-0.0574** |
| DICTrank | (fixed, the paper) | `d6/n400/lr0.05/mcw1` | 0.2702 | 0.6198 | — |

**Self-reported - the paper's fixed setting is not a good setting.** Ordering by smallest held-out ECE puts it **54 of 39 (DILIrank) / 39 (DICTrank)**, both in the worse half. Choosing the combination on a calibration criterion from the training set alone brings the held-out ECE down to 0.3921 / 0.1716 (-0.0464 / -0.0986 respectively). So **an absolute value must not be written as if it were a property of the task, as in "this task's time-split calibration error is 0.4384"** - it moves within the grid over 0.3700-0.4753 / 0.1716-0.3215 depending on the setting.

### 28.2 And yet the ratio is unchanged

The same random-split controls as §8 were re-run with the tuned combination (50 repeats each).

| Dataset | Combination | Setting | Held-out ECE | R1 control | R1 ratio | R3 control | R3 ratio |
|---|---|---|---|---|---|---|---|
| DILIrank | fixed setting | `d6/n400/lr0.05/mcw1` | 0.4384 | 0.1294 | **3.39** | 0.3247 | **1.35** |
| DILIrank | chosen by internal log loss | `d9/n200/lr0.02/mcw1` | 0.4103 | 0.0837 | **4.90** | 0.3128 | **1.31** |
| DICTrank | fixed setting | `d6/n400/lr0.05/mcw1` | 0.2702 | 0.1272 | **2.12** | 0.2200 | **1.23** |
| DICTrank | chosen by internal log loss | `d9/n200/lr0.05/mcw5` | 0.2128 | 0.0888 | **2.40** | 0.1742 | **1.22** |

**Tuning does not close the gap.** The R3 ratio, with prevalence matched on both sides, goes from 1.35 to 1.31 (DILIrank) and from 1.23 to 1.22 (DICTrank), effectively unchanged. Under the standard control R1 it **grows** instead - from 3.39 to 4.90 and 2.12 to 2.40. The reason is in the table. Tuning brings down **the random-split control's ECE by more** than it brings down the time-split ECE (R1 control 0.1294 to 0.0837 / 0.1272 to 0.0888). The same change of setting works strongly on the random split and only slightly on the time split.

> The fixed setting's control value differing slightly from §8's is a difference in repeat count - 50 here and 200 in §8 (R1 0.1294 against 0.1309). The design and the seed are the same and the difference of 0.0015 is inside §9.3's fit-noise range.

**And there is no combination in the grid that brings the calibration back.** Even choosing **by looking at** the held-out set (an unattainable post-hoc selection), the combinations whose held-out ECE falls to or below the random-split control level number 54 / 0 of the 0. So §28.1's failure is not a problem with the selection method.

### 28.3 Which knob breaks the calibration

| Knob | Value | DILIrank mean held-out ECE | DICTrank mean held-out ECE |
|---|---|---|---|
| tree depth | 3 | 0.4038 | 0.2265 |
| tree depth | 6 | 0.4293 | 0.2510 |
| tree depth | 9 | 0.4396 | 0.2593 |
| number of trees | 200 | 0.4082 | 0.2186 |
| number of trees | 400 | 0.4243 | 0.2473 |
| number of trees | 800 | 0.4403 | 0.2709 |
| learning rate | 0.02 | 0.4081 | 0.2171 |
| learning rate | 0.05 | 0.4237 | 0.2471 |
| learning rate | 0.1 | 0.4410 | 0.2726 |
| min_child_weight | 1 | 0.4268 | 0.2578 |
| min_child_weight | 5 | 0.4218 | 0.2334 |

**All three capacity knobs go the same way - monotone in 6/6.** The deeper, the more trees and the larger the learning rate, the larger the time-split calibration error. It is the same in both datasets. It means **the time split's calibration collapse grows with model capacity**, which is of a piece with §7's "what collapsed is reliability" - with more capacity the model memorises the training era's prevalence more confidently.

### 28.4 An intervention that improved the calibration without using held-out information - in a static design this is the only one

Performance measured on the recent window of the training era **partly predicts** the calibration ordering on the future set - the rank correlation between the inner ECE and the held-out ECE is 0.744 / 0.784, and with the inner log loss 0.780 / 0.766. **The two criteria do not part on rank correlation** (for DILIrank the log loss is in fact slightly higher). What parts is the result of the combination actually chosen - the held-out ECE improvement of the combination chosen on the inner ECE is -0.0464 against -0.0282 (DILIrank) and -0.0986 against -0.0574 (DICTrank), larger in both datasets. **So the prescription is "choose on calibration", and the evidence is not the correlation coefficient but this improvement.**

§20's recency weighting and §21's applicability-domain filter showed no improvement even with power attached (§29; one DICTrank recency-weighting arm has its verdict withheld), and §23's class weighting works only if the held-out positive rate is assumed. **Within a design that trains the model once, choosing the combination on a calibration criterion from the recent window of the training era is the only intervention that improved the calibration without using held-out information.** The improvement falls far short of closing the gap, though (the ratio is unchanged, §28.2), and since the rank correlation is not 1 it is **a tendency, not a guarantee**. **Changing the design offers something stronger** - retraining as approvals accumulate and recalibrating each time on the most recent window of the training window gives an ECE change of -0.1655 / -0.1759 (§34). This section's intervention and §34 are not in conflict but at different layers - this is "which setting to choose when training once", and §34 is "how often to retrain".

**The relation to discrimination differs by dataset.** The rank correlation between the held-out AUROC and the held-out ECE is -0.788 (DILIrank) / -0.118 (DICTrank). For DILIrank a combination with good calibration also has good discrimination, while for DICTrank they are nearly unrelated. **Do not claim a trade-off of the form "getting calibration means giving up discrimination"** - there is no such relation in this grid. The held-out AUROC range is 0.6181-0.6794 / 0.5491-0.6295.

---

## 29. Attaching power to the claim that a remedy failed

A substantial part of the conclusions of §10, §20, §21 and §23 are **negative results** - recalibration brings back only part, and recency weighting, the applicability-domain filter and class weighting do not work. Claiming a negative result requires answering **"had there been an effect, could it have been seen with this sample"**. With held-out sets of only 156 and 267, a small improvement is undetectable to begin with. No number recording that limitation has been given until now.

Each remedy was bootstrapped **paired on the same held-out set as the uncorrected arm**. The predictions are fixed and only the held-out set is resampled, so the correlation between the two arms is preserved, and a paired design has a smaller variance than an independent comparison. So this table's power is close to the best obtainable at this n.

| Column | Meaning |
|---|---|
| ECE change | remedy ECE - uncorrected ECE. Negative is an improvement |
| change 95% interval | the paired bootstrap percentile |
| MDE80 | 2.80 x SE. The improvement at or above which it would have been caught as significant (two-sided alpha 0.05, power 0.80) |
| gap | uncorrected ECE - random-split control ECE (§8 R1). The distance the remedy has to close |
| MDE/gap | what percentage of the gap the smallest detectable improvement is |

**DILIrank 2.0 (hepatotoxicity)** - uncorrected ECE 0.4384, random control 0.1309, **gap to close 0.3076**

| Remedy | Deployable | ECE | ECE change | Change 95% interval | MDE80 | MDE/gap | Verdict |
|---|---|---|---|---|---|---|---|
| A'. none (calibration set held out of the fit) | reference | 0.4540 | +0.0156 | [-0.0266, +0.0431] | 0.0494 | 16.1% | **(b)** |
| B. Platt (inside the training set) | deployable | 0.4150 | -0.0234 | [-0.0694, +0.0035] | 0.0533 | 17.3% | **(b)** |
| C. isotonic (inside the training set) | deployable | 0.4378 | -0.0006 | [-0.0505, +0.0290] | 0.0567 | 18.4% | **(b)** |
| D. prior-shift correction | assumed held-out positive rate | 0.3043 | -0.1342 | [-0.1789, -0.1019] | 0.0559 | 18.2% | **(a)** |
| R. recency weighting tau*=30 (internally chosen) | deployable | 0.4424 | +0.0040 | [-0.0248, +0.0353] | 0.0427 | 13.9% | **(b)** |
| W1. class weight oracle (spw=0.2344) | assumed held-out positive rate | 0.3504 | -0.0880 | [-0.1275, -0.0513] | 0.0543 | 17.7% | **(a)** |

**DICTrank (cardiotoxicity)** - uncorrected ECE 0.2702, random control 0.1299, **gap to close 0.1403**

| Remedy | Deployable | ECE | ECE change | Change 95% interval | MDE80 | MDE/gap | Verdict |
|---|---|---|---|---|---|---|---|
| A'. none (calibration set held out of the fit) | reference | 0.2935 | +0.0233 | [-0.0166, +0.0452] | 0.0439 | 31.3% | **(b)** |
| B. Platt (inside the training set) | deployable | 0.1715 | -0.0987 | [-0.1373, -0.0737] | 0.0463 | 33.0% | **(a)** |
| C. isotonic (inside the training set) | deployable | 0.1804 | -0.0898 | [-0.1384, -0.0674] | 0.0511 | 36.4% | **(a)** |
| D. prior-shift correction | assumed held-out positive rate | 0.2428 | -0.0273 | [-0.0607, -0.0123] | 0.0346 | 24.7% | **(a)** |
| R. recency weighting tau*=3 (internally chosen) | deployable | 0.2258 | -0.0444 | [-0.0836, +0.0023] | 0.0614 | 43.8% | **(c)** |
| W1. class weight oracle (spw=0.4758) | assumed held-out positive rate | 0.2356 | -0.0345 | [-0.0586, -0.0013] | 0.0405 | 28.9% | **(a)** |

Verdict symbols - **(a)** the whole interval is below 0 (the improvement is significant). **(b)** even the largest improvement the interval allows falls short of 25% of the gap (no useful improvement was shown). **(c)** the interval cannot yet exclude a useful improvement (verdict withheld). The 25% threshold is fixed in the script as an a-priori constant.

### 29.1 This study did have power

The smallest detectable improvement is **13.9%-18.4%** of the gap (DILIrank) / **24.7%-43.8%** (DICTrank). **12 of the 7 arms had the power to catch an improvement of a quarter of the gap as significant** - of those, 3 had a significant improvement (D., W1) and 4 showed that there is no useful improvement. So a negative result cannot be dismissed as "it was not seen because the sample is small". Only 1 verdicts are withheld, and that one is precisely the arm with the largest MDE (43.8% of the gap) - the place where power is lacking and the place where the conclusion is withheld coincide exactly.

**The 1 withheld verdicts require the text to be corrected.**

- DICTrank R. recency weighting tau*=3 (internally chosen) - change -0.0444, interval [-0.0836, +0.0023]. The interval allows an improvement of **as much as 0.0836 (59.6% of the gap)**. So it cannot be written as "it does not work" but as "this sample cannot yet exclude it" (§20 corrected).

### 29.2 Which of the deployable remedies actually works

D (the prior-shift correction) and W1 (class weighting), which assume the held-out positive rate, **cannot be deployed**, as written in §10. The deployable arms are only B and C, which use a calibration set inside the training set, and recency weighting R (6 arms). Of those, the ones with a significant improvement are **2 - all DICTrank.**

- DICTrank B. Platt (inside the training set) - change -0.0987, interval [-0.1373, -0.0737]. **It closes 70.3% of the gap.**
- DICTrank C. isotonic (inside the training set) - change -0.0898, interval [-0.1384, -0.0674]. **It closes 64.0% of the gap.**

**For DILIrank every deployable remedy fails.** Even the best, Platt, has a change of -0.0234 with an interval containing 0 (-0.0694, +0.0035), and the largest improvement the interval allows is 22.6% of the gap. **So "recalibration is the remedy" cannot be written for both datasets** - §10's "no single recommendation can be made" and §25.1's "the method that beats a constant differs by dataset" are reconfirmed in power units.

### 29.3 The applicability-domain filter - the more is discarded, the more the power disappears

§21's filter reduces n, so the paired comparison was built differently. Within a resample, the similarity-ordered retention and the random discard are rebuilt **on the same resample** and the difference taken.

| Dataset | Discard fraction | Remaining n | Filter ECE | Random-discard ECE | Change | Change 95% interval | MDE80 |
|---|---|---|---|---|---|---|---|
| DILIrank | 0.10 | 140 | 0.4333 | 0.4403 | -0.0069 | [-0.0440, +0.0295] | 0.0526 |
| DILIrank | 0.20 | 125 | 0.4288 | 0.4470 | -0.0183 | [-0.0579, +0.0540] | 0.0807 |
| DILIrank | 0.30 | 109 | 0.4650 | 0.4445 | +0.0205 | [-0.0500, +0.0896] | 0.1006 |
| DILIrank | 0.40 | 94 | 0.4640 | 0.4474 | +0.0166 | [-0.0613, +0.1093] | 0.1229 |
| DILIrank | 0.50 | 78 | 0.4700 | 0.4514 | +0.0186 | [-0.0940, +0.1260] | 0.1571 |
| DICTrank | 0.10 | 240 | 0.2963 | 0.2717 | +0.0246 | [-0.0104, +0.0425] | 0.0379 |
| DICTrank | 0.20 | 214 | 0.2952 | 0.2745 | +0.0207 | [-0.0220, +0.0609] | 0.0592 |
| DICTrank | 0.30 | 187 | 0.2856 | 0.2771 | +0.0085 | [-0.0443, +0.0647] | 0.0776 |
| DICTrank | 0.40 | 160 | 0.2573 | 0.2816 | -0.0243 | [-0.0836, +0.0489] | 0.0935 |
| DICTrank | 0.50 | 134 | 0.2763 | 0.2806 | -0.0043 | [-0.0881, +0.0665] | 0.1111 |

**The interval contains 0 in all 10 settings.** And the larger the discard fraction, the wider MDE80 grows, from 0.0379 to 0.1571 - **the filter discards the power along with the molecules.** Discard a lot and 'the calibration is better on the remaining molecules' can neither be shown nor refuted. §21's conclusion (the filter is no prescription) has to be read on the small-discard side, the range where power remains.

### 29.4 Reproduction check

A paired comparison only means something on the same fit, so this section recomputed every arm on the **original row order**, as in §6 and §8 (§10 sorts by approval year in order to take the calibration set out - see §10's note). The script checks every time that the uncorrected ECE agrees with §8's, that the recency-weighting tau* arm agrees with §20's and that the class-weighting W1 arm agrees with §23's, and stops if any disagrees. W1 uses the same path as §23 (a sample_weight given to the positives only) - applying the same weight through `scale_pos_weight` gives the same objective but a different point of application inside XGBoost, which puts the ECE out by about 0.005 (confirmed and fixed 2026-10-19).

### 29.5 Removing the arbitrariness of the 25% threshold

In the verdicts above, the threshold for "a useful improvement" was set at 25% of the gap, and **that is an arbitrary choice** (limitation 23). So the threshold was swept over 5%-60% and where each verdict flips was counted. No model is refitted - only the stored change intervals and gaps are used.

**The point is that the flipping point is set by a single number per arm.**

    U* = (the largest improvement the interval allows) / (the gap to close) = (-change lower bound) / gap

A threshold above U* gives (b) and below it (c). So **writing U* down per arm removes the need to pick a single threshold** - the reader reads the verdict on their own threshold.

| Dataset | Remedy | Deployable | U* | Verdict at the 25% threshold |
|---|---|---|---|---|
| DILIrank | R. recency weighting tau*=30 (internally chosen) | deployable | 0.081 | (b) |
| DILIrank | A'. none (calibration set held out of the fit) | reference | 0.086 | (b) |
| DICTrank | A'. none (calibration set held out of the fit) | reference | 0.118 | (b) |
| DILIrank | C. isotonic (inside the training set) | deployable | 0.164 | (b) |
| DILIrank | B. Platt (inside the training set) | deployable | 0.226 | (b) |
| DICTrank | R. recency weighting tau*=3 (internally chosen) | deployable | 0.596 | (c) |
| DILIrank | W1. class weight oracle (spw=0.2344) | assumed held-out positive rate | threshold-independent | (a) |
| DICTrank | W1. class weight oracle (spw=0.4758) | assumed held-out positive rate | threshold-independent | (a) |
| DICTrank | D. prior-shift correction | assumed held-out positive rate | threshold-independent | (a) |
| DILIrank | D. prior-shift correction | assumed held-out positive rate | threshold-independent | (a) |
| DICTrank | B. Platt (inside the training set) | deployable | threshold-independent | (a) |
| DICTrank | C. isotonic (inside the training set) | deployable | threshold-independent | (a) |

**6/12 arms have their verdict settled regardless of the threshold.** Their intervals do not contain 0, so they are (a) or (a') at any threshold. The remaining 6 have U* scattered over 0.081-0.596.

| Threshold | (a) | (a') | (b) | (c) |
|---|---|---|---|---|
| 5% | 6 | 0 | 0 | 6 |
| 10% | 6 | 0 | 2 | 4 |
| 15% | 6 | 0 | 3 | 3 |
| 20% | 6 | 0 | 4 | 2 |
| 25% | 6 | 0 | 5 | 1 <- the text |
| 30% | 6 | 0 | 5 | 1 |
| 35% | 6 | 0 | 5 | 1 |
| 40% | 6 | 0 | 5 | 1 |
| 45% | 6 | 0 | 5 | 1 |
| 50% | 6 | 0 | 5 | 1 |
| 55% | 6 | 0 | 5 | 1 |
| 60% | 6 | 0 | 6 | 0 |

**The range over which the verdicts are exactly those of the text is 25%-55%** ((a) 6 · (b) 5 · (c) 1). Outside that range it changes as follows - raising the threshold to 60% moves R. recency weighting tau*=3 (internally chosen) from (c) to (b) (U* = 0.596), and lowering it to 20% moves B. Platt (inside the training set) from (b) to (c) (U* = 0.226). At 10%, 4 move to (c).

**So the negative results are the same wherever the threshold is placed in 25%-55%.** Lowering it further turns some into withheld verdicts, but lowering it means "let us call even a very small improvement useful", so more withheld verdicts is to be expected and is not a defect. **And the 6 (a) and (a') verdicts are invariant at any threshold** - their intervals do not contain 0, so there is no room for a threshold to intervene.

**The applicability-domain (AD) filter arms have to be measured on the same basis.** §21.2 showed that the AD filter is no remedy and §29 attached power to that negative result, but this subsection's U* was attached only to the main remedies and not to the AD arms. The computation was already done and the report was not reading it. Attached, it comes out as follows - U* is **the boundary above which a threshold makes it "no useful improvement"**, so the negative result holds in the rows whose U* is **below** the text's threshold of 25%. 10 of the 6 rows are such, and the remaining 4 have their verdict withheld.

| Dataset | Discard fraction | Remaining n | AD filter ECE | ECE discarding the same number at random | ECE change | Change 95% interval | MDE80 | U* | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| DILIrank | 10% | 140 | 0.4333 | 0.4403 | -0.0069 | [-0.0440, +0.0295] | 0.0526 | 0.143 | (b) |
| DILIrank | 20% | 125 | 0.4288 | 0.4470 | -0.0183 | [-0.0579, +0.0540] | 0.0807 | 0.188 | (b) |
| DILIrank | 30% | 109 | 0.4650 | 0.4445 | +0.0205 | [-0.0500, +0.0896] | 0.1006 | 0.163 | (b) |
| DILIrank | 40% | 94 | 0.4640 | 0.4474 | +0.0166 | [-0.0613, +0.1093] | 0.1229 | 0.199 | (b) |
| DILIrank | 50% | 78 | 0.4700 | 0.4514 | +0.0186 | [-0.0940, +0.1260] | 0.1571 | 0.306 | (c) |
| DICTrank | 10% | 240 | 0.2963 | 0.2717 | +0.0246 | [-0.0104, +0.0425] | 0.0379 | 0.074 | (b) |
| DICTrank | 20% | 214 | 0.2952 | 0.2745 | +0.0207 | [-0.0220, +0.0609] | 0.0592 | 0.157 | (b) |
| DICTrank | 30% | 187 | 0.2856 | 0.2771 | +0.0085 | [-0.0443, +0.0647] | 0.0776 | 0.316 | (c) |
| DICTrank | 40% | 160 | 0.2573 | 0.2816 | -0.0243 | [-0.0836, +0.0489] | 0.0935 | 0.596 | (c) |
| DICTrank | 50% | 134 | 0.2763 | 0.2806 | -0.0043 | [-0.0881, +0.0665] | 0.1111 | 0.628 | (c) |

The comparison is against **a control that discards the same number at random** (the same design as §21.2). A negative ECE change means the AD filter is better than a random discard, and in all 10 rows the interval contains 0 - **the intervention of "discarding the most unfamiliar molecules" is indistinguishable from "discarding any molecules, the same number of them".**

**Where the withheld verdicts are concentrated is the point.** The withheld ones are DICTrank 30% (remaining n 187), DICTrank 40% (remaining n 160), DICTrank 50% (remaining n 134), DILIrank 50% (remaining n 78). The boundary differs by dataset (from 50% for DILIrank and from 30% for DICTrank), and what they have in common is **the side where much was discarded and few molecules remain**. That is, in the range where there is a sample the negative result holds regardless of the threshold, and in the range where the sample has shrunk no verdict can be given. The same shape as §29's frame - what was not detected is not written as "there is no effect".

> **Limitation 23 is closed by this subsection.** The fact that the threshold is an arbitrary choice stands, but **the conclusions do not hang on that choice**, and this is shown numerically. When citing a negative result in the text, U* is given with it.

---

## 30. Correcting for covariate shift - does density-ratio weighting from a domain classifier work

This paper tried four remedies - post-hoc recalibration (§10), prior estimation (§10.2), recency weighting (§20) and class weighting at training time (§23). But **the first remedy the distribution-shift literature reaches for** was missing - **importance-weighted training** under covariate shift. More awkwardly still, the material for building those weights was already in §13.1. The era classifier hits the era from structure alone, so its probability is a density-ratio estimate.

    w(x) = p_post(x) / p_pre(x)  ∝  P(post|x) / (1 − P(post|x))

Each training molecule is given this weight and the model retrained. The weights are built from cross-validated out-of-fold probabilities so that no molecule's weight is set by looking at itself. The era classifier's OOF AUC is 0.6835 / 0.7917, the same as §13.1's (same seed, same split).

> **This remedy does not use the held-out labels.** All the era classifier uses is "which era is this molecule from", which is known once the molecules to be scored are in hand. So unlike §10's D (the prior-shift correction) or §23's W1, it is **a remedy that is deployable in principle.** But **the future molecules' structures have to be gathered in advance** (transductive). Where that condition cannot be met, this section's result cannot be used.

It is a different remedy from §20's recency weighting. That one weights along the single axis of **approval year** and this one along **the whole molecular structure** - at the same year, a structure on the future side gets a larger weight.

**DILIrank 2.0 (hepatotoxicity)** - era classifier OOF AUC 0.6835

| Arm | Density-ratio cap | Effective n | Max w | AUROC | ECE | Calibration slope | Resolution | Mean predicted probability |
|---|---|---|---|---|---|---|---|---|
| W0. no weighting (= §8) | — | 640.0 | 1.00 | 0.6476 | 0.4384 | 0.2700 | 0.0191 | 0.7321 |
| IW. density ratio (no clipping) | — | 24.6 | 72.55 | 0.6566 | 0.4755 | 0.2360 | 0.0278 | 0.7454 |
| IW. density ratio clipped at 20 | 20 | 26.4 | 61.27 | 0.6671 | 0.4557 | 0.2472 | 0.0156 | 0.7454 |
| IW. density ratio clipped at 10 | 10 | 42.0 | 36.13 | 0.6553 | 0.4689 | 0.2262 | 0.0184 | 0.7436 |
| IW. density ratio clipped at 5 | 5 | 61.4 | 21.25 | 0.6557 | 0.4670 | 0.2237 | 0.0180 | 0.7507 |
| IW. density ratio clipped at 2 | 2 | 102.8 | 11.31 | 0.6549 | 0.4617 | 0.2403 | 0.0144 | 0.7587 |

**DICTrank (cardiotoxicity)** - era classifier OOF AUC 0.7917

| Arm | Density-ratio cap | Effective n | Max w | AUROC | ECE | Calibration slope | Resolution | Mean predicted probability |
|---|---|---|---|---|---|---|---|---|
| W0. no weighting (= §8) | — | 652.0 | 1.00 | 0.6198 | 0.2702 | 0.2223 | 0.0125 | 0.8453 |
| IW. density ratio (no clipping) | — | 13.4 | 138.47 | 0.6225 | 0.2904 | 0.1919 | 0.0096 | 0.8564 |
| IW. density ratio clipped at 20 | 20 | 40.9 | 35.77 | 0.6304 | 0.3022 | 0.1978 | 0.0131 | 0.8569 |
| IW. density ratio clipped at 10 | 10 | 61.5 | 21.41 | 0.6374 | 0.2870 | 0.2210 | 0.0112 | 0.8530 |
| IW. density ratio clipped at 5 | 5 | 92.7 | 13.33 | 0.6296 | 0.2912 | 0.2205 | 0.0148 | 0.8601 |
| IW. density ratio clipped at 2 | 2 | 147.3 | 7.19 | 0.6285 | 0.2944 | 0.2162 | 0.0100 | 0.8655 |

**The ECE rises in all 10 arms** (10/10). However the cap is set, it is worse than no weighting. Even the best arm is 0.4557 (DILIrank, 0.4384 with no weighting) / 0.2870 (DICTrank, 0.2702). **Importance weighting is no remedy on this task.**

**The reason is the collapse of the effective sample.** A density ratio has a heavy tail - without truncation the largest weight rises to 72.55 / 138.47 and the effective sample collapses from 640 to 25 (96.2% lost) / 652 to 13 (97.9%). It is the same trap recency weighting met in §20 but **far worse** - recency weighting still left an effective sample of 112 even at tau=3 years.

### 30.1 Discrimination in fact improves slightly - reconfirming this paper's separation

**AUROC rises.** From 0.6476 with no weighting to 0.6671 at best (DILIrank), and 0.6198 to 0.6374 (DICTrank). The same intervention **improves the ranking slightly and worsens the probabilities.** The separation §25 showed in Brier and §22 in the decision curve appears once more on the remedy side - the knob that fixes discrimination and the knob that fixes calibration are not the same.

### 30.2 Honest selection and the control ratio

The cap was selected by the same **honest protocol** as §20 - the training set is split again at 2000, fitted on the earlier part and selected on the later part. The held-out set is not used in the selection.

| Dataset | Cap chosen by the inner selection | Inner ECE | That arm's held-out ECE | Post-hoc best cap |
|---|---|---|---|---|
| DILIrank | 2 | 0.1381 | 0.4617 | 20 |
| DICTrank | 2 | 0.1857 | 0.2944 | 10 |

**Both the arm the honest selection chose and the arm chosen post hoc by looking at the held-out set are worse than no weighting.** So this failure is not a problem with the selection method.

| Dataset | Control design | Control ECE | Ratio | Control era AUC |
|---|---|---|---|---|
| DILIrank | R1 | 0.1626 | **2.84** | 0.5036 |
| DILIrank | R3 | 0.3249 | **1.42** | 0.5319 |
| DICTrank | R1 | 0.1461 | **2.02** | 0.4965 |
| DICTrank | R3 | 0.2316 | **1.27** | 0.5117 |

**The same remedy was applied to the controls.** To see a remedy's effect fairly, the same procedure has to be run on the control side too. On a random split the era classifier has nothing to hit, so its AUC is 0.4965-0.5319, near 0.5, and the weights are therefore close to 1 and the remedy effectively does nothing - this value is the check that the design is wired up correctly.

**With the remedy applied on both sides the R3 ratio is 1.42 / 1.27.** It is in fact slightly above the 1.37 / 1.21 measured without weighting (§8). **Importance weighting does not narrow the split-design gap at all.**

### 30.3 Three limitations of this section

1. **There is only one density-ratio estimator.** Only the domain-classifier approach was used. Other estimators such as KMM and KLIEP were not tried, so it must not be widened to "the whole importance-weighting family fails". What can be said goes as far as **it fails with the most widely used estimator**.
2. **The era classifier's AUC of 0.6835 / 0.7917 is far from 1.** It means the density-ratio estimate is not accurate and noise enters the weights. With a more accurate estimator the result could differ.
3. **A transductive condition is attached.** Building the weights needs the future molecules' structures. It cannot be applied in a fully a-priori deployment situation where not even the structures are available.

---

## 31. The headline ratio across all 32 model x representation cells - with the most conservative control

The 32-cell grid of §9.5 (4 models x 4 representations) ran the controls **only as far as R1 and R2**. But the number this paper uses as its defence is **R3** - the 1.37 and 1.21 from a control with the training and held-out positive rates matched on both sides (§8, §26, row 6 of §1's table). So the state until now was this. The R1 and R2 ratios exceeded 1 in all 32 cells, but **the most conservative control had been confirmed in the single cell XGBoost + ECFP4+desc.** A referee asking "is that 1.37 not a property of that one model" could not be answered from the material.

The model and representation definitions come from one place, `_shared.grid_models()` / `grid_reps()`, and each cell's time-split ECE was first checked to agree with §9.5's (32 cells all agreeing, tolerance 1e-06). Only the R3 controls were newly run on top of that (15 repeats per cell).

**DILIrank 2.0 (hepatotoxicity)**

| Representation | Model | Time-split ECE | R3 control ECE | R3 ratio | reliability change | resolution change |
|---|---|---|---|---|---|---|
| ECFP4+desc | XGBoost | 0.4384 | 0.3194 | **1.37** | +0.0985 | -0.0228 |
| ECFP4+desc | RandomForest | 0.3584 | 0.3175 | **1.13** | +0.0228 | -0.0230 |
| ECFP4+desc | LogisticReg | 0.4265 | 0.3502 | **1.22** | +0.0681 | +0.0009 |
| ECFP4+desc | LightGBM | 0.5059 | 0.3592 | **1.41** | +0.1203 | -0.0180 |
| ECFP4 | XGBoost | 0.3977 | 0.3047 | **1.31** | +0.0763 | -0.0218 |
| ECFP4 | RandomForest | 0.3530 | 0.3182 | **1.11** | +0.0179 | -0.0254 |
| ECFP4 | LogisticReg | 0.4140 | 0.3501 | **1.18** | +0.0585 | -0.0087 |
| ECFP4 | LightGBM | 0.4641 | 0.3257 | **1.42** | +0.1131 | -0.0166 |
| MACCS | XGBoost | 0.4372 | 0.3229 | **1.35** | +0.0969 | -0.0256 |
| MACCS | RandomForest | 0.3704 | 0.2925 | **1.27** | +0.0548 | -0.0193 |
| MACCS | LogisticReg | 0.4016 | 0.3130 | **1.28** | +0.0683 | -0.0175 |
| MACCS | LightGBM | 0.4345 | 0.3283 | **1.32** | +0.0911 | -0.0326 |
| RDKit desc | XGBoost | 0.4557 | 0.3672 | **1.24** | +0.0689 | -0.0232 |
| RDKit desc | RandomForest | 0.3900 | 0.3168 | **1.23** | +0.0567 | -0.0099 |
| RDKit desc | LogisticReg | 0.3907 | 0.3304 | **1.18** | +0.0358 | -0.0014 |
| RDKit desc | LightGBM | 0.4644 | 0.3754 | **1.24** | +0.0724 | -0.0213 |

**DICTrank (cardiotoxicity)**

| Representation | Model | Time-split ECE | R3 control ECE | R3 ratio | reliability change | resolution change |
|---|---|---|---|---|---|---|
| ECFP4+desc | XGBoost | 0.2702 | 0.2246 | **1.20** | +0.0232 | -0.0186 |
| ECFP4+desc | RandomForest | 0.1884 | 0.1592 | **1.18** | +0.0093 | -0.0163 |
| ECFP4+desc | LogisticReg | 0.3253 | 0.2807 | **1.16** | +0.0243 | -0.0151 |
| ECFP4+desc | LightGBM | 0.3363 | 0.2756 | **1.22** | +0.0346 | -0.0165 |
| ECFP4 | XGBoost | 0.2585 | 0.2101 | **1.23** | +0.0174 | -0.0119 |
| ECFP4 | RandomForest | 0.1848 | 0.1577 | **1.17** | +0.0096 | -0.0114 |
| ECFP4 | LogisticReg | 0.3192 | 0.2817 | **1.13** | +0.0222 | -0.0184 |
| ECFP4 | LightGBM | 0.3110 | 0.2573 | **1.21** | +0.0312 | -0.0088 |
| MACCS | XGBoost | 0.2701 | 0.2294 | **1.18** | +0.0275 | -0.0147 |
| MACCS | RandomForest | 0.1718 | 0.1381 | **1.24** | +0.0069 | -0.0242 |
| MACCS | LogisticReg | 0.2567 | 0.2249 | **1.14** | +0.0176 | -0.0059 |
| MACCS | LightGBM | 0.3191 | 0.2573 | **1.24** | +0.0330 | -0.0141 |
| RDKit desc | XGBoost | 0.2667 | 0.2457 | **1.09** | +0.0135 | -0.0116 |
| RDKit desc | RandomForest | 0.1877 | 0.1565 | **1.20** | +0.0096 | -0.0197 |
| RDKit desc | LogisticReg | 0.2103 | 0.1595 | **1.32** | +0.0152 | -0.0072 |
| RDKit desc | LightGBM | 0.3105 | 0.2768 | **1.12** | +0.0263 | -0.0092 |

**The R3 ratio exceeds 1 in all 32 cells.** The range is 1.09-1.42 with a median of 1.22. **So the headline does not depend on the choice of model and representation** - not even under the most conservative control.

| Group | Median R3 ratio |
|---|---|
| model LightGBM | 1.24 |
| model LogisticReg | 1.18 |
| model RandomForest | 1.19 |
| model XGBoost | 1.24 |
| representation ECFP4 | 1.20 |
| representation ECFP4+desc | 1.21 |
| representation MACCS | 1.25 |
| representation RDKit desc | 1.22 |

**No model family is immune.** The medians by model gather in a narrow band of 1.18-1.24 and by representation 1.20-1.25. The cell corresponding to the setting in the text (XGBoost + ECFP4+desc) is 1.37 / 1.20, agreeing with §8's 1.37 / 1.21 within the difference in repeat count (15 against 200).

### 31.1 The calibration share cannot be used in this design - self-reported

**The R3 calibration share this script also computed (reliability change / (reliability change + resolution change)) came out as an uninterpretable value.** Of the 32 cells, the ones inside the 0-100% range number **only 1**, and the rest fly out as far as 10536.18%. The cause is the denominator - the absolute value of reliability change + resolution change is only 0.0039 in the lowest-10% cells, so it grazes 0, and the ratio then explodes or flips sign. The reason §7.1 gave "the choice of denominator" a section of its own is reproduced exactly at the grid level. **This column is not used for any claim in the text.**

**The same question is answered instead with statistics that involve no division.** A comparison of signs and magnitudes does not break down when the denominator grazes 0.

- cells with reliability change > 0: **32/32** - the calibration term got worse in every cell.
- cells with reliability change > resolution change: **32/32**
- cells with reliability change > abs(resolution change): **26/32** - cells where it exceeds even the magnitude of the change on the discrimination side.

**These three lines hold up §7's "what collapsed is mainly calibration" without a percentage, in all 32 cells.** To write it as a percentage the repeats would have to be raised to §8's level (200) to stabilise the denominator, and 32 grid cells x those repeats was judged not worth the cost - that judgement is recorded as a limitation.

---

## 32. Does it collapse further as the prediction horizon lengthens - the ratio by window

§13.4 split the held-out set into approval-year windows, plotted the ECE and wrote - "no per-window control can be defined, so no ratio was computed and only the absolute ECE trend is reported." That one line was the problem. Each window has a different n and positive rate (from 50 and 0.5200 to 57 and 0.1404 for DILIrank), and **a falling positive rate raises the ECE by §19's law alone.** So §13.4's rising trend could not be separated into horizon and positive rate.

This section builds **a control per window with the same n and positive rate as that window** and produces a ratio. R1 matches size only, R2 the held-out positive rate as well, and R3 the training positive rate as well. An interval is attached to the ratio by bootstrapping the window's held-out set (numerator only, the same way as §26).

**DILIrank 2.0 (hepatotoxicity)**

| Approval window | n | Positive rate | Gap against the training set | AUROC | ECE | R1 ratio | R2 ratio | R3 ratio | R3 ratio 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| 2010-2013 | 50 | 0.5200 | -0.1347 | 0.6699 | 0.3136 | 1.81 | 1.63 | **1.41** | [0.95, 2.05] |
| 2014-2017 | 49 | 0.2857 | -0.3690 | 0.6367 | 0.4385 | 2.52 | 1.47 | **1.24** | [0.96, 1.64] |
| 2018-2022 | 57 | 0.1404 | -0.5143 | 0.7041 | 0.6158 | 3.67 | 1.66 | **1.39** | [1.16, 1.62] |

**DICTrank (cardiotoxicity)**

| Approval window | n | Positive rate | Gap against the training set | AUROC | ECE | R1 ratio | R2 ratio | R3 ratio | R3 ratio 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| 2010-2013 | 65 | 0.7231 | -0.0469 | 0.6147 | 0.2078 | 1.32 | 1.31 | **1.20** | [0.69, 1.83] |
| 2014-2017 | 82 | 0.5732 | -0.1968 | 0.6182 | 0.3162 | 2.18 | 1.39 | **1.20** | [0.88, 1.65] |
| 2018-2025 | 120 | 0.5833 | -0.1866 | 0.6263 | 0.3074 | 2.27 | 1.43 | **1.24** | [0.97, 1.63] |

**The R3 ratio exceeds 1 in all 6 windows** (1.20-1.41). That is, **at every horizon window the calibration is worse even after matching prevalence on both sides.** That is this section's firm result.

Only 1/6 windows have an interval that excludes 1 - DILIrank 2018-2022. The rest have a window n of 49-120, so their intervals are wide. **So the per-window ratios must not be compared as point estimates; only the direction should be read.**

### 32.1 The horizon trend cannot be settled on this sample

| Dataset | Absolute ECE trend | Positive-rate trend | R1 ratio trend | R3 ratio trend | R3 change (first to last) | Mean half-width of the end windows |
|---|---|---|---|---|---|---|
| DILIrank | 0.3136 → 0.4385 → 0.6158 | 0.5200 → 0.2857 → 0.1404 | 1.81 → 2.52 → 3.67 | 1.41 → 1.24 → 1.39 | -0.0212 | 0.391 |
| DICTrank | 0.2078 → 0.3162 → 0.3074 | 0.7231 → 0.5732 → 0.5833 | 1.32 → 2.18 → 2.27 | 1.20 → 1.20 → 1.24 | +0.0348 | 0.450 |

**The absolute ECE rises in both datasets, and so does the R1 ratio, which does not control prevalence** (1.81 -> 3.67 / 1.32 -> 2.27). But **the change in the R3 ratio, matched on both sides, is -0.0212 / +0.0348, smaller than the confidence half-width of the end windows (0.391 / 0.450).** DILIrank's is not even monotone (1.41 → 1.24 → 1.39).

**So there are two conclusions.** First, **§13.4's rising trend must not be used as a horizon effect** - it disappears once prevalence is matched. It goes together with the positive rate falling from 0.5200 to 0.1404 in DILIrank, and the law §19 showed explains it. Second, **the claim that "it gets worse as the horizon lengthens" is not rejected either** - it cannot be settled on this sample. With window n of 49-120, the R3 ratio's interval half-width exceeds 0.391, while the change over 15 years is smaller than that.

> **Limitation 9 is closed by this section.** "No per-window control can be defined, so there is no ratio" becomes "a ratio was produced, it exceeds 1 in all six windows, and the horizon trend cannot be settled at this sample size". It is not that the control could not be built but that **once built, the intervals were wide enough to hide the trend** - that is the accurate statement.

---

## 33. Is the time split alone worse at the same amount of shift - a shift-matched non-temporal split

§13.5 built splits along axes other than time (molecular weight, logP, fingerprint cluster) and asked "does the calibration collapse further when the shift is larger". But those axes' shift AUC saturated at 0.9827-1.0000 while the time split's is 0.6704 / 0.7807. **The amounts of shift being compared did not match at all.** So §13.5 could say only "a larger shift does not make the collapse larger", and the question actually of interest, **"is the time split alone worse at the same amount of shift"**, went unanswered (limitation 18).

**Instead of hiding the axis, the amount of shift was tuned.** Looking for an axis absent from the model's input is a dead end - the fingerprint correlates with molecular size and polarity, so no physicochemical axis can be hidden completely from the input. So the opposite route is taken. Each molecule is given `alpha x (axis rank) + (1-alpha) x (random rank)` and the top ones taken as the held-out set, so that alpha = 0 is pure random (shift AUC about 0.5), alpha = 1 is the axis extreme (about 1.0), and **everything in between can be swept continuously.** The alpha* closest to the time split's shift AUC is chosen and the ECE compared there.

To prevent confounding, **the held-out size and positive rate and the training positive rate were all matched to the time split's** (the same both-sides control as R3). Then the only thing that differs from the time split is **the splitting axis**. The shift AUC was measured the same way as §13.1 - the same features, the same model, and a cross-validated out-of-fold AUC against the split label (3-fold here for cost, against §13.1's 5-fold. So the reference point itself is 0.6704 / 0.7807, slightly different from §13.1's 0.6835 / 0.7917).

### 33.1 Sweeping alpha to match the amount of shift

| Dataset | Axis | alpha 0.0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | Target (time split) |
|---|---|---|---|---|---|---|---|---|
| DILIrank | A1. molecular weight | 0.5248 | 0.5624 | 0.7519 | 0.8869 | 0.9731 | 0.9993 | 0.6704 |
| DILIrank | A2. logP | 0.5248 | 0.5690 | 0.7591 | 0.8783 | 0.9686 | 0.9990 | 0.6704 |
| DILIrank | A3. random direction | 0.5248 | 0.5690 | 0.7600 | 0.8856 | 0.9729 | 0.9983 | 0.6704 |
| DICTrank | A1. molecular weight | 0.5026 | 0.5385 | 0.7165 | 0.8840 | 0.9817 | 0.9991 | 0.7807 |
| DICTrank | A2. logP | 0.5026 | 0.5315 | 0.7029 | 0.8878 | 0.9792 | 0.9996 | 0.7807 |
| DICTrank | A3. random direction | 0.5026 | 0.5391 | 0.7176 | 0.8844 | 0.9776 | 0.9945 | 0.7807 |

The 0.2-step grid run first **failed to match in all six settings** - the target fell between two grid points and the difference exceeded the tolerance of 0.05. The between-repeat standard deviation of the shift AUC is 0.0007-0.0453 (median 0.0222), so the standard error of the mean is about 0.006, and on the view that a finer grid would match, the matching range (alpha 0.29·0.31·0.33·0.46·0.48·0.50) was run in addition. **6 of the 6 settings matched** (shift AUC difference 0.0011-0.0134).

### 33.2 The comparison at the matched point

| Dataset | Axis | alpha* | Shift AUC (target) | Matched ECE | Repeat SD | Time-split ECE | Difference | SE multiples | Ratio | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| DILIrank | A1. molecular weight | 0.29 | 0.6598 (0.6704) | 0.3295 | 0.0471 | 0.4384 | +0.1089 | 7.3 | **1.33** | the time split is worse |
| DILIrank | A2. logP | 0.33 | 0.6753 (0.6704) | 0.3845 | 0.0236 | 0.4384 | +0.0540 | 7.2 | **1.14** | the time split is worse |
| DILIrank | A3. random direction | 0.31 | 0.6734 (0.6704) | 0.2809 | 0.0432 | 0.4384 | +0.1575 | 11.5 | **1.56** | the time split is worse |
| DICTrank | A1. molecular weight | 0.46 | 0.7738 (0.7807) | 0.2189 | 0.0198 | 0.2702 | +0.0513 | 8.2 | **1.23** | the time split is worse |
| DICTrank | A2. logP | 0.46 | 0.7672 (0.7807) | 0.2801 | 0.0178 | 0.2702 | -0.0099 | -1.8 | **0.96** | tie |
| DICTrank | A3. random direction | 0.46 | 0.7795 (0.7807) | 0.2005 | 0.0191 | 0.2702 | +0.0697 | 11.5 | **1.35** | the time split is worse |

**In 5/6 the time-split ECE is larger, and that difference is 7.2-11.5 times the between-repeat standard error.** There are 1 ties (DICTrank A2. logP, difference -0.0099, -1.8 SE) and 0 in the opposite direction. The ratio runs 0.96-1.56 with a median of 1.28.

**This comparison is tilted against the conclusion - which makes it stronger.** The matched splits' held-out n is 82-219, smaller than the time split's (156 / 267). As §27 showed, a smaller n makes the ECE bias **larger** (0.0645 at n=156, 0.0957 at n=92). That is, the matched splits carry more bias and yet have a lower ECE. Removing the bias widens the gap further.

> **Limitation 18 is closed.** The time split's calibration error is larger even at the same amount of shift. So **the calibration collapse does not reduce to "the distribution shifted a lot" and there is a component specific to the time axis.** §13.3's "the size of the shift does not explain the size of the collapse" and §13.5's "enlarging the shift does not enlarge the collapse" come together here - the issue is not the **amount** of shift but the **kind** of shift.

### 33.3 What to state when citing this section

1. **Do not hide the one tie.** At DICTrank A2. logP the difference of -0.0099 (-1.8 SE) is indistinguishable from 0. Write "in five settings, with one tie" rather than "in all six settings".
2. **The shift AUC measures only the shift the model can see.** The classifier is trained on the same features, so a shift that does not enter the features is 0 on this metric. "The amount of shift was matched" means **matched in this feature space**.
3. **The alpha-mixed split is not a natural design.** It is an interpolation between the axis rank and a random rank, and data does not get split that way in reality. The purpose is not to imitate a real-world split but **to compare while controlling the single variable of shift amount**.
4. **It is the mean of 10 repeats.** The matched ECE's between-repeat SD is 0.0178-0.0471, so do not cite the point estimates to the fourth decimal place.

---

## 34. Does retraining every year bring it back - a deployment simulation

This paper tested seven remedies - post-hoc recalibration (§10, §10.5), prior estimation (§10.2, §10.3), recency weighting (§20), the applicability-domain filter (§21), class weighting (§23), covariate-shift weighting (§30) and hyperparameter selection (§28). But **the first thing done in the field** was missing. When a new drug is approved and labelled, it goes into the training set and the model is rebuilt. The question "so is it not enough to retrain every year" had no answer.

So a prospective sequential (prequential) evaluation was run. For each held-out year T, the model is trained on every molecule with an approval year < T, the molecules approved that year are predicted, and all the years' predictions are **pooled and evaluated once**. They are pooled because each year holds only a dozen or so molecules and a per-year ECE cannot be used. The pooled evaluation set is **the same set** as §4-§10's held-out set (156 / 267), so it can be compared molecule by molecule with the fixed model. The years number 13 for DILIrank and 14 for DICTrank.

There are seven arms. **P0** the fixed model (trained once on pre-2010 only - this paper's existing setting), **P1** retrained every year, **P2** retrained every year + Platt recalibration each year on the most recent 25% of the training window (§10's B applied on a moving window), and four exchangeable baselines running the same procedure with the years shuffled at random. There is a reason for four baselines - having both prevalence-matched (C2, C2r) and unmatched (C1, C1r), and both recalibrated (C1r, C2r) and not (C1, C2), is what allows **a baseline matched to the arm's conditions** to be chosen. At first only the non-recalibrated baselines were there and P2 was compared against them, which does not separate whether P2's advantage comes from the recalibration or from the time axis.

| Dataset | Arm | n | ECE | ECE standard deviation | AUROC | Calibration slope | Mean predicted probability | Actual positive rate |
|---|---|---|---|---|---|---|---|---|
| DILIrank | P0. fixed model | 156 | 0.4384 | — | 0.6476 | 0.2700 | 0.7321 | 0.3077 |
| DILIrank | P1. refit each year | 156 | 0.3751 | — | 0.6842 | 0.3709 | 0.6677 | 0.3077 |
| DILIrank | P2. refit and recalibrate | 156 | 0.2836 | — | 0.7218 | 0.8705 | 0.5708 | 0.3077 |
| DILIrank | C1. year randomised | 156 | 0.1170 | 0.0216 (10 repeats) | 0.7370 | 0.5186 | 0.5921 | 0.5705 |
| DILIrank | C2. year randomised + positive rate matched | 96 | 0.2383 | 0.0231 (10 repeats) | 0.7299 | 0.4682 | 0.5218 | 0.3085 |
| DILIrank | C1r. year randomised + recalibrated | 156 | 0.0847 | 0.0247 (10 repeats) | 0.7167 | 0.9110 | 0.5813 | 0.5705 |
| DILIrank | C2r. year randomised + positive rate matched + recalibrated | 96 | 0.2335 | 0.0233 (10 repeats) | 0.6999 | 0.7996 | 0.5363 | 0.3085 |
| DICTrank | P0. fixed model | 267 | 0.2702 | — | 0.6198 | 0.2223 | 0.8453 | 0.6142 |
| DICTrank | P1. refit each year | 267 | 0.2583 | — | 0.6227 | 0.2527 | 0.8157 | 0.6142 |
| DICTrank | P2. refit and recalibrate | 267 | 0.0960 | — | 0.5943 | 0.6973 | 0.6985 | 0.6142 |
| DICTrank | C1. year randomised | 267 | 0.1330 | 0.0221 (10 repeats) | 0.6879 | 0.3915 | 0.7672 | 0.7228 |
| DICTrank | C2. year randomised + positive rate matched | 191 | 0.1868 | 0.0192 (10 repeats) | 0.6916 | 0.4045 | 0.7507 | 0.6144 |
| DICTrank | C1r. year randomised + recalibrated | 267 | 0.0538 | 0.0121 (10 repeats) | 0.6750 | 0.9103 | 0.7283 | 0.7228 |
| DICTrank | C2r. year randomised + positive rate matched + recalibrated | 191 | 0.1158 | 0.0196 (10 repeats) | 0.6696 | 0.9089 | 0.7177 | 0.6144 |

The paired comparison is a bootstrap of 2000 resamples over the same molecules. The ECE change is the new arm minus the fixed model, so negative is an improvement. The **condition-matched baseline** column is the control that matches that arm in recalibration and prevalence matching.

| Dataset | Comparison | Paired ECE change | 95% CI | Verdict | Condition-matched baseline |
|---|---|---|---|---|---|
| DILIrank | refit each year against P0 | -0.0681 | [-0.1052, -0.0327] | **the improvement is significant** | C2 0.2383 |
| DILIrank | refit and recalibrate against P0 | -0.1655 | [-0.2109, -0.1224] | **the improvement is significant** | C2r 0.2335 |
| DICTrank | refit each year against P0 | -0.0200 | [-0.0487, +0.0085] | no improvement detected | C2 0.1868 |
| DICTrank | refit and recalibrate against P0 | -0.1759 | [-0.2085, -0.1418] | **the improvement is significant** | C2r 0.1158 |

Four things to read.

1. **What does the work is the recalibration.** P1's (retraining alone) ECE change is -0.0681 / -0.0200, and P2's (retraining + recalibration) is -0.1655 / -0.1759, about three times the effect. In **DICTrank** in particular, **P1 alone has an interval containing 0** (-0.0200 [-0.0487, +0.0085]) - retraining alone does not detect an improvement.

2. **Recalibrating on a moving window brings back far more than §10's one-off recalibration.** §10's B (Platt on a fixed calibration set) had a DILIrank recovery of 8.0%. P2 brings the ECE from 0.4384 to 0.2836, which converts to a recovery of 0.3985% against §10's gap (A-E = 38.9). **Using the same calibrator and only moving the calibration set to the most recent window** is the whole of the difference.

3. **It still does not come down to the exchangeable baseline - but the distance has shrunk a lot.** Against the condition-matched baseline (C2r) it is DILIrank has P2 at 0.2836 against the baseline's 0.2335 (2.2 times the standard deviation, higher), DICTrank has P2 at 0.0960 against the baseline's 0.1158 (1.0 times the standard deviation, lower). Compared with the existing design's strictest control ratio of 1.37 / 1.21 (§8's R3), it has come down to 1.21 / 0.83.

4. **This result is optimistic - it has to be read that way.** P1 and P2 assume that the hepatotoxicity and cardiotoxicity labels are already settled at the time of approval. In reality the labels take time to accumulate (§12's label maturity - there are molecules in the held-out set whose label evidence came late). So **P2's numbers are an upper bound on what periodic retraining can give**, and the real recovery is smaller. A simulation with label delay needs external data on how many years after approval a label appears, and cannot be done with this data.

> **This section changes the paper's prescription.** §10 through §30 said "nothing works". This section shows **one thing that does** - retraining as approvals accumulate and, each time, recalibrating on the most recent window of the training window. But (a) the effect comes from the recalibration and retraining alone works in only one dataset, (b) it does not reach the exchangeable level, and (c) it is an upper bound resting on the assumption that labels appear immediately. Without all three stated together it overstates. **How long the interval should be is answered by §34.1** - the large step is whether there is an interval at all, and the gain from shortening it to one year is detected in only one dataset.

### 34.1 How often is needed - the dose-response of the retraining interval

§34 answered with the interval fixed at one year. Two things follow immediately - is that improvement **a coincidence of one particular schedule**, and in practice **how often is needed**. Both are answered by the same experiment. The retraining interval is laid out as 1, 2, 3 and 5 years and "never" (the fixed model) and the movement of the calibration error observed.

**Lengthening the interval leaves the evaluation set unchanged.** A two-year interval means the model predicts while up to one year stale, and what is evaluated is the whole held-out set (156 / 267), the same. So every interval is compared paired on the same molecules and no power is lost. The explanatory variable is not the interval but **how many years stale the model is**, so its mean is given alongside - the mean staleness at a five-year interval is not five years but 1.9 / 1.9 years (because the molecules are spread through the interval).

The one-year interval is **the same procedure** as §34's P1 (no recalibration) and P2 (with recalibration), and the fixed one as P0. All six cells reproduce with a difference of 0.00e+00 - a confirmation that the two scripts are not computing the same thing differently.

| Dataset | Recalibration | Interval | Retrainings | Mean staleness | ECE | AUROC | ECE change against one year | 95% CI | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| DILIrank | yes | every 1 years | 13 | 0.00 | 0.2836 | 0.7218 | reference | — | — |
| DILIrank | yes | every 2 years | 7 | 0.53 | 0.3029 | 0.7141 | +0.0186 | [+0.0046, +0.0270] | **significantly worse than one year** |
| DILIrank | yes | every 3 years | 5 | 0.99 | 0.3054 | 0.7307 | +0.0232 | [+0.0098, +0.0347] | **significantly worse than one year** |
| DILIrank | yes | every 5 years | 3 | 1.89 | 0.3292 | 0.7247 | +0.0449 | [+0.0311, +0.0565] | **significantly worse than one year** |
| DILIrank | yes | never (fixed) | 1 | 5.71 | 0.4224 | 0.6632 | +0.1387 | [+0.1148, +0.1622] | **significantly worse than one year** |
| DILIrank | no | every 1 years | 13 | 0.00 | 0.3751 | 0.6842 | reference | — | — |
| DILIrank | no | every 2 years | 7 | 0.53 | 0.3662 | 0.6823 | -0.0041 | [-0.0243, +0.0158] | not distinguishable from one year |
| DILIrank | no | every 3 years | 5 | 0.99 | 0.3779 | 0.6736 | +0.0053 | [-0.0198, +0.0268] | not distinguishable from one year |
| DILIrank | no | every 5 years | 3 | 1.89 | 0.3858 | 0.6867 | +0.0126 | [-0.0167, +0.0385] | not distinguishable from one year |
| DILIrank | no | never (fixed) | 1 | 5.71 | 0.4384 | 0.6476 | +0.0681 | [+0.0327, +0.1052] | **significantly worse than one year** |
| DICTrank | yes | every 1 years | 14 | 0.00 | 0.0960 | 0.5943 | reference | — | — |
| DICTrank | yes | every 2 years | 7 | 0.55 | 0.1032 | 0.6064 | +0.0038 | [-0.0161, +0.0201] | not distinguishable from one year |
| DICTrank | yes | every 3 years | 6 | 1.16 | 0.1062 | 0.5809 | +0.0066 | [-0.0226, +0.0342] | not distinguishable from one year |
| DICTrank | yes | every 5 years | 4 | 1.86 | 0.1199 | 0.5948 | +0.0185 | [-0.0080, +0.0385] | not distinguishable from one year |
| DICTrank | yes | never (fixed) | 1 | 6.43 | 0.1716 | 0.6259 | +0.0726 | [+0.0391, +0.0960] | **significantly worse than one year** |
| DICTrank | no | every 1 years | 14 | 0.00 | 0.2583 | 0.6227 | reference | — | — |
| DICTrank | no | every 2 years | 7 | 0.55 | 0.2574 | 0.6218 | -0.0006 | [-0.0191, +0.0193] | not distinguishable from one year |
| DICTrank | no | every 3 years | 6 | 1.16 | 0.2532 | 0.6284 | +0.0008 | [-0.0230, +0.0264] | not distinguishable from one year |
| DICTrank | no | every 5 years | 4 | 1.86 | 0.2538 | 0.6241 | -0.0016 | [-0.0265, +0.0218] | not distinguishable from one year |
| DICTrank | no | never (fixed) | 1 | 6.43 | 0.2702 | 0.6198 | +0.0200 | [-0.0085, +0.0487] | not distinguishable from one year |

Four things to read.

1. **The large step is "whether there is an interval", not "how long the interval is".** With recalibration included, the fixed model is +0.1387 / +0.0726 worse than the one-year interval and significant in both datasets. By contrast, lengthening the interval to five years keeps the difference at +0.0449 / +0.0185 - 3.1 and 3.9 times smaller than against the fixed model. **The practical recommendation is not "every year" but "have an interval" first.**

2. **A slope with staleness is detected in one dataset only.** DILIrank (with recalibration) is significantly worse than one year at **all** of 2, 3 and 5 years and is monotone in staleness (0.2836 → 0.3029 → 0.3054 → 0.3292). DICTrank's point estimates go the same way (0.0960 → 0.1032 → 0.1062 → 0.1199) but **no interval up to five years is distinguishable from one year**. That is, "more often is better" can be said for DILIrank only.

3. **With retraining alone and no recalibration, no slope shows at all.** On the no-recalibration side, the intervals significantly different from one year are only DILIrank's fixed model. For DICTrank even the fixed model is indistinguishable from one year (+0.0200 [-0.0085, +0.0487]). **What §34 said - "what does the work is the recalibration" - comes out in the same shape along the interval axis.**

4. **Do not overstate it as "every five years is fine either".** Even a five-year interval retrains 3 and 4 times in this window, with a mean staleness of 1.9 / 1.9 years. The stalest molecule is 4 / 4 years. The fixed model's mean staleness is 5.7 / 6.4 years (at most 12 / 15) and that side is significantly worse. So what this section showed is **DILIrank, even over the 0-4 year range: staleness is distinguishable; DICTrank, even over the 0-4 year range: staleness is indistinguishable**, and it does not mean that either one may be left stale arbitrarily long.

---

### 34.2 When the labels come late - delay sensitivity (limitation 25)

§34's P2 takes the hepatotoxicity and cardiotoxicity labels as **already settled in the approval year** and puts them in the training window. In reality the labels take time to accumulate (§12), so that recovery is an upper bound. Limitation 25 recorded that fact while also writing that "putting in a label delay needs external data and cannot be done with this data", and **half of that was wrong.** Knowing how many years the actual delay is does need external data, but **sweeping the delay as an assumption** can be done with this data. At year T, changing the training window from `approval_year < T` to `approval_year <= T - 1 - d` lets in only the molecules whose label has matured d years after approval.

**The evaluated molecules were held the same at every delay.** With a larger delay the training window can fall below 100 and a year be skipped, and compared as it stands the ECE change does not separate the delay effect from the evaluation-set effect. The evaluable years of each delay were taken and restricted to their intersection - in this data the intersection equals the whole, so DILIrank's 13 years and 156 molecules and DICTrank's 14 years and 267 molecules are identical at every delay. So the paired bootstrap is valid.

**The implementation check first.** Delay 0 is the same procedure as §34, so the ECE has to agree. All six values differ by 0.00e+00 (`results/prequential_delay_check.csv`).

| Dataset | Delay | P0 ECE | P1 ECE | P2 ECE | P1-P0 ECE change [95% CI] | P2−P0 ΔECE [95% CI] |
|---|---|---|---|---|---|---|
| DILIrank | 0 years | 0.4384 | 0.3751 | 0.2836 | -0.0681 [-0.1052, -0.0327] | -0.1655 [-0.2109, -0.1224] |
| DILIrank | 1 years | 0.4384 | 0.3873 | 0.3125 | -0.0565 [-0.0915, -0.0241] | -0.1357 [-0.1785, -0.0934] |
| DILIrank | 2 years | 0.4384 | 0.3910 | 0.3310 | -0.0509 [-0.0863, -0.0191] | -0.1185 [-0.1613, -0.0792] |
| DILIrank | 3 years | 0.4384 | 0.4047 | 0.3564 | -0.0359 [-0.0723, -0.0028] | -0.0928 [-0.1348, -0.0532] |
| DILIrank | 5 years | 0.4384 | 0.4196 | 0.3832 | -0.0211 [-0.0533, +0.0061] (contains 0) | -0.0589 [-0.1012, -0.0232] |
| DICTrank | 0 years | 0.2702 | 0.2583 | 0.0960 | -0.0200 [-0.0487, +0.0085] (contains 0) | -0.1759 [-0.2085, -0.1418] |
| DICTrank | 1 years | 0.2702 | 0.2498 | 0.0989 | -0.0209 [-0.0473, +0.0068] (contains 0) | -0.1747 [-0.2085, -0.1452] |
| DICTrank | 2 years | 0.2702 | 0.2504 | 0.1151 | -0.0250 [-0.0548, +0.0045] (contains 0) | -0.1616 [-0.1951, -0.1316] |
| DICTrank | 3 years | 0.2702 | 0.2503 | 0.1443 | -0.0229 [-0.0514, +0.0045] (contains 0) | -0.1367 [-0.1698, -0.1082] |
| DICTrank | 5 years | 0.2702 | 0.2740 | 0.1543 | -0.0025 [-0.0296, +0.0241] (contains 0) | -0.1240 [-0.1584, -0.0937] |

**The remedy survives the delay.** P2's ECE change is negative at every delay in both datasets and its interval excludes 0 - even at a delay of 5 years it is -0.0589 for DILIrank and -0.1240 for DICTrank. The delay does cut the recovery. Taking delay 0's recovery as 100%, at a delay of 5 years 35.6% remains for DILIrank and 70.5% for DICTrank. **The two datasets decay at different rates** - DILIrank is significantly worse than delay 0 at a delay of just one year (+0.0298 [+0.0153, +0.0404]) while DICTrank only becomes significant at a delay of three years (+0.0391 [+0.0070, +0.0607]).

**Retraining alone (P1) weakens further under a delay.** For DILIrank it is significant up to a delay of three years and its interval contains 0 at 5 years. For DICTrank it is already not significant at delay 0 (limitation 26). That is, §34's conclusion - **retraining alone is not enough and it has to be recalibrated** - holds under a delay as well, and comes out more sharply.

**Three limitations remain.** (1) This is **a sweep of the delay, not an estimate of it**. How many years the actual delay is still needs external data. (2) The delay was applied to the training window only and not to P0 - P0 is a fixed model trained once on all of pre-2010, and strictly its labels had not all matured by 2010 either. It was left as it is for a one-to-one correspondence with §34. Applying the delay to P0 as well would make the fixed model worse and increase P2's gain, so the present design **does not overstate** P2. (3) No control was included - the comparison against an exchangeable baseline was made by §34 at delay 0, and this section's question is the slope with delay.

## 35. Specification of the statistical methods

| Item | Content |
|---|---|
| discrimination | AUROC. The confidence interval is the 2.5-97.5 percentile of 2,000 held-out bootstrap draws |
| calibration error | ECE = sum (n_b/N) x abs(obar_b - pbar_b), 10 equal-width bins. Binning sensitivity is in §9.4 |
| largest calibration error | MCE = max_b abs(obar_b - pbar_b). Set by a single bin, so a supporting number |
| calibration slope and intercept | the slope and intercept of the logit recalibration regression. 1 and 0 are ideal |
| Brier decomposition | Murphy: BS = reliability - resolution + uncertainty (10 equal-width bins) |
| calibration share | reliability change / (reliability change + resolution change). The uncertainty change is left out of the denominator (§7.1) |
| permutation test (discrimination) | 1,000 random splits of the same size. One-sided |
| permutation test (prevalence control) | 200 control repeats. One-sided |
| permutation test (era classifier) | 2,000 randomisations of the era label. One-sided |
| p estimator | Phipson & Smyth (1+r)/(1+N). The bound is 1/(N+1) |
| two-sample comparison | stratified bootstrap, 2,000 draws |
| correlation | Spearman rho |
| Brier Skill Score | 1 - Brier(model)/Brier(C0). C0 = the training-positive-rate constant (§25) |
| ratio confidence interval | held-out bootstrap for the numerator, with the denominator's control redrawn within the same resample (§26) |
| ICI, E50, E90, Emax | summary statistics of abs(p - f(p)) from a loess calibration curve (frac 0.75) (§27) |
| Spiegelhalter z | sum(y-p)(1-2p)/sqrt(sum(1-2p)^2 p(1-p)). Two-sided normal approximation (§27) |
| bias-removed ECE | predictions fixed, the mean of 1,000 y\* ~ Bernoulli(p) null samples subtracted (§27) |
| paired ECE change | predictions fixed, only the held-out set resampled 4,000 times. The two arms subtracted within the same resample (§29) |
| MDE80 | 2.80 x SE(ECE change). Two-sided alpha 0.05, power 0.80 (§29) |
| density-ratio weighting | the odds of the era classifier's OOF probability. Normalised to mean 1 and truncated at a cap (§30) |
| multiple comparisons | Benjamini-Hochberg FDR, alpha = 0.05, three families (§15) |
| conformal | split conformal, nonconformity = 1 - the true class's probability, calibration set inside the training set |

**p-value notation rule** - do not write `p < 0.001` or `p = 0`. A permutation p's bound is set by the number of repeats: 2,000 gives `1/2001 = 0.0005`, 1,000 gives `1/1001 = 0.0010`, 200 gives `1/201 = 0.0050`. With 0 exceeding the observed value, p is that bound and the actual p is smaller.

**Ratio notation rule** - state the ECE ratio's denominator (the control design) every time. The ratios of the DILIrank time-split ECE of 0.4384 that appear in this document part by denominator as follows.

| Denominator | Value | Source |
|---|---|---|
| random 5-fold CV (§4) | 3.23 (denominator 0.1358) | — |
| scaffold 5-fold CV (§4) | 3.38 (denominator 0.1299) | — |
| size-matched random, 200 repeats, R1 (§8) | 3.35 (denominator 0.1309) | — |
| held-out rate matched R2 (§8) | 1.76 (denominator 0.2495) | — |
| both rates matched R3 (§8) | 1.37 (denominator 0.3211) | — |
| year-sensitivity random, 20 repeats (§16.1) | 3.37 (denominator 0.1300) | — |
| grid main combination R1 (§9.5) | 3.67 (denominator 0.1196) | — |
| prevalence-matched control (§12.1 · §16.3) | 1.75 (denominator 0.2500) | — |

The numerator is the same everywhere. **State the denominator every time a ratio is used in the paper.**

**AUROC-change reference notation rule** - "the random-split AUROC" is also a different value by design. The values this document uses for DILIrank are as follows.

| Reference | Value | Design |
|---|---|---|
| §4 random 5-fold CV | 0.7284 | the mean of 5 folds |
| §5 permutation null mean | 0.7351 | 1,000 random splits of the same size |
| §6 random (size matched) | 0.7419 | a single run with the held-out size matched to the time split |
| §8 R1 control | 0.7376 | the mean of 200 size-matched random repeats |
| §9.2 cutoff-2010 run | 0.7449 | the cutoff-year sensitivity script's own control |

The spread is 0.0165 (0.7284-0.7449). The time-split AUROC of 0.6476 is the same everywhere, so **state which reference is meant every time an AUROC change is cited** - §5's AUROC change of 0.0876 is against the permutation null mean while §12's "gap against random" of 0.0944 is against §6, so they are not the same quantity.

---

## 36. Limitations

**Design limitations**

1. **Two datasets cannot verify a causal chain.** The era classifier (§13.1) measures the existence and size of the distribution shift but does not show that the shift caused the calibration collapse. The ECE by similarity band does not follow similarity (§13.3).
2. **The two datasets share 74.7% / 64.7% of their compounds** (§17.1). "Reproduced in two datasets" is not two independent samples but a confirmation in the same chemical space with the endpoint changed. In the non-overlapping subset recomputation (§17.2) DICTrank gave an answer while DILIrank cannot, its exclusive held-out set having only 21 compounds.
3. **The three-family multiple-comparison classification was decided post hoc** (§15). Grouped as a single family, the two exploratory findings become significant and §8's DICTrank R3 significance parts on which p is used.
4. **It centres on ECFP4-family representations and graph neural networks were not evaluated.** The judgement is that held-out sets of 156 / 267 cannot distinguish architectures reliably, and that judgement is itself a limitation.
5. **The per-class guarantee was attached by §11.1, and its result parts between the two datasets.** §11's marginal split conformal guarantees the overall coverage only, so that section's per-class numbers are descriptive statistics. Attaching a per-class guarantee with label-conditional (Mondrian) conformal (§11.1), DICTrank is not below nominal in either class, while DILIrank is still below it in the negative class. The label-conditional procedure is valid under arbitrary label shift, so that shortfall does not reduce to a change in positive rate. **The remaining limitation is power** - with only 108 / 103 negative held-out compounds the z of -1.99, -1.78 sits at the boundary, and folded into §15.2's family with the FDR correction, none of Mondrian's eight cells is significant. So this section's claim is made on the size of the shortfall and not used as a significance claim.

**Sample-size limitations**

6. **DICTrank's loss of discrimination is unstable** - in 26.9% of the bootstrap draws the discrimination in fact improves (§7). The loss of discrimination cannot be made a standalone claim on this dataset.
7. **The DICTrank label-maturity condition has a held-out n of 65** (§12.1). Whether maturity contributes to DICTrank's calibration collapse cannot be settled on this sample.
8. **ATC classes with n <= 15 carry no information** (§14.1). DILIrank B, DICTrank B, DILIrank C, DICTrank C, DILIrank J, DILIrank V are such.
9. **The per-window ratio was produced on both axes.** The year axis was done by §32 - all six windows exceed 1 but the horizon trend cannot be settled (window n 49-120). The similarity axis was already done by §21 on Tanimoto thirds - 5 of the six strata have an interval lower bound above 1 (only DILIrank's top third contains 1, at [0.87, 1.58]). **What has no ratio is only §13.3's finer bands (0.0-0.3 / 0.3-0.4 / 0.4-0.6)**, and those bands exist to show the AUROC trend and so overlap with §21's third-based ratios. So §13.3 is read only on the absolute ECE and the AUROC trend, and the ratio comes from §21.

**Limitations about reporting choices**

10. **DICTrank's calibration share after controlling prevalence on both sides is 53.6%** (62.7% with the matched-n correction). On the grid too, 4 of the 32 cells are below 50% against R2 and all of them are DICTrank (§9.5). The phrase "calibration dominates" cannot be used of DICTrank and is safe only for DILIrank.
11. **§7.2's matched-sample-size correction moves in the direction that is never unfavourable to the conclusions on all three metrics** (share up, ratio up, p the same or down - p actually fell in only one of the six and the rest sit at the bound). So the text carries the conservative existing value with the correction alongside. The numbers in the text are not provisional but **deliberately conservative values**.
12. **The point estimates of §10 and §11 are a single realisation - the values with the arbitrariness removed are given in §10.4.** Randomising the tie assignment at the internal calibration-set boundary, the fit-set row order and the row order of the model trained on all the data at once and averaging over 50 repeats is §10.4. In 24 of the 22 compared, the current value is inside the 50-repeat range, and the three conclusions (coverage short of nominal, only partial recovery from recalibration inside the training set, and the two datasets' recommendations differing) hold in all 50 repeats. **The remaining limitation is not the mean but the repeat count** - the mean itself moves by the standard error of 50 repeats (recovery 0.34-0.45%p). The main text's §10 and §11 tables keep the single realisation so as to correspond one-to-one with the reproduction steps.
13. **DICTrank's calibration share is sensitive to curation choices as well** - separating the stereoisomers moves it from 62.3% to 77.3% (§16.3).

**Permutation-bound limitations**

14. **The p of §8's five prevalence-control tests sits at the bound of 200 permutations (0.0050) and was not raised.** It is significant at q <= 0.0137 under every family composition (§15), the effect size is large at z = 10.80 / 5.87 / 3.72 / 5.93 / 3.34 (§8.1), and raising 200 to 2,000 would multiply the model fits tenfold, which was judged not worth the cost. That judgement is itself recorded as a limitation.
15. **The two p values of §13.1's era classifier are also bounds** (2,000 repeats, 0.0005). The actual p is smaller.

**Limitations from the three additional experiments (2026-10-02)**

16. **The prior-shift correction cannot be deployed, and almost every more refined estimator fails as well** (§10.2, §10.3). Nine estimators from the quantification literature were attached and §10.2's conjecture verified. **For DILIrank all ten arms get the prevalence wrong upwards, every recovery is negative and not one interval covers the true value.** The published prescription (EM after Platt calibration, Alexandari et al. 2020) failed on both datasets as well (recovery -21.3% / -45.4%). **But it cannot be written as "every estimator hits the same wall"** - 3 of them gave a positive recovery for DICTrank (largest 26.6%). Those 3 all got the prevalence wrong downwards and are explained by the underestimation effect §23 showed, but the pi intervals carry effectively no information, so even that reading cannot be asserted. So §10.2's conjecture is **verified for DILIrank and the calibrated-EM path, and cannot be generalised to estimators as a whole.**
17. **The reverse time split's evidence is weaker than the forward one's** (§12.2). Under the strictest control (R3) DICTrank is not significant (p = 0.1294) and DILIrank has only 40 valid repeats, so its p sits at that bound. The conclusion is clear only under R1 and R2.
18. **The shift-matched comparison was done by §33.** §13.5's non-temporal splits had a shift AUC saturating at 0.9827-1.0000 and so did not match the time split's (0.6704 / 0.7807) in amount of shift. §33 matched the amount of shift with an alpha mix (difference 0.0011-0.0134), and **in five of the six settings the time-split ECE is larger** (7.2-11.5 times the between-repeat standard error). One setting (DICTrank A2. logP) is a tie. So §13.5's "enlarging the shift does not enlarge the collapse" is strengthened to "the time split is worse even at the same amount of shift". But the shift AUC measures **only the shift visible in the model's feature space**, and the alpha-mixed split is not a natural design (§33.3).
19. **The 57 tests that were outside a family were all folded in by §15.2.** Previously the p's of §12.2, §13.5 and others were recorded as "not put in any family, so used only in support", and that was an evasion. Folded in and BH re-run, 18 are significant, and even in the most conservative composition merging the existing 20 into one family, only 8 of the 1 previously significant lose significance (that one is §8's DICTrank R3, which point 5 of §15.1 already recorded, and its conclusion hangs on the ratio and not on p). **The remaining limitation is on §11.1's side** - the coverage shortfall after attaching a per-class guarantee is not significant after correction and is used as an effect size only.
20. **The absolute ECE depends on the hyperparameters.** The text's 0.4384 / 0.2702 come from an untuned fixed setting, and that setting ranks 54 and 39 of 39, in the worse half (§28.1). Within the grid it moves over 0.3700-0.4753 / 0.1716-0.3215. **So no absolute value is presented as a property of the task, and only the ratio against a control run at the same setting is used as a claim** - the ratio holds after tuning as well (R3 1.35 -> 1.31 / 1.23 -> 1.22, §28.2).
21. **§28's grid is for the single model XGBoost.** The hyperparameters of the other model families were not tuned (§9.1 varies the model type and the representation only). And the grid is four capacity knobs x finitely many values, so it says not "no setting can bring it back" but only "there is none in this grid".
22. **The random split is not calibrated either** (§27.2). The Spiegelhalter test rejects the calibration hypothesis in the controls as well. This paper's claim is not 'calibrated against collapsed' but 'a difference in how wrong they are'.
23. **The negative results reach as far as 13.9% / 24.7% of the gap** (§29.1). A smaller improvement could not be detected on this sample, so the claim is not "there is no effect at all" but only "there is no improvement of a useful size". **The threshold for a useful size (25% of the gap) is an arbitrary choice, but the conclusions do not hang on that choice** (§29.5) - the verdicts are the same over the threshold range 25%-55% and the 6 (a) and (a') verdicts are invariant at any threshold. The flipping point U* is reported per arm.
24. **§31's grid calibration-share percentages cannot be used.** The denominator (reliability change + resolution change) grazes 0, so only 1 of the 32 cells fall in the 0-100% range (§31.1). So grid-level calibration dominance is claimed only on signs and magnitudes, not percentages (reliability change > 0 in 32/32, exceeding even abs(resolution change) in 26/32). To write it as a percentage the repeats would have to be raised to 200 in all 32 grid cells, which was judged not worth the cost.

**Limitations from the deployment simulation (2026-10-20)**

25. **The effect of periodic retraining is an upper bound resting on the assumption that labels appear immediately** (§34). P2 takes the hepatotoxicity and cardiotoxicity labels as already settled in the approval year and puts them in the training window. In reality the labels take time to accumulate (§12), so the real recovery is smaller than the ECE change of -0.1655 / -0.1759. **How much smaller was swept by §34.2** (2026-10-22) - with a delay of up to 5 years, P2's ECE change is negative in both datasets with an interval excluding 0, and against delay 0's recovery 35.6% / 70.5% remains. **The remaining limitation is the actual delay in years** - how many years after approval a label appears needs external data, and §34.2 is a sweep of assumptions rather than an estimate.
26. **The effect of retraining alone is detected in one dataset only** (§34). For DICTrank, P1's ECE change of -0.0200 [-0.0487, +0.0085] has an interval containing 0. So the accurate statement is not "retraining works" but **"it has to be retrained and recalibrated"**.

---

## Appendix. Two review decisions

The decisions and reasons for the two items among those needing a human check before submission where the judgement was contested.

| # | Item | Decision | Reason | Effect on the numbers |
|---|---|---|---|---|
| 1 | Riboflavin 5'-phosphate approval year 2016 -> 1947 | **rejected (2016 kept)** | the 1947 record (NDA 006071 BEROCCA PN) is a multivitamin combination containing the ingredient and not the first approval of a single-ingredient product. The other 6 are clear as the first NDA of a branded new drug | none - the text is S0 (no correction), and the conclusions hold under S1, which includes this correction (§16.1) |
| 2 | Celecoxib's assignment to ATC class L | **kept** | the WHO ATC index does list L01XX33 = celecoxib (the familial adenomatous polyposis indication). Its primary use is as an NSAID (M01AH01), though, so the class name is written exactly as "antineoplastic and immunomodulating agents" | none - it is approved in 1998 in both datasets, so it is in the training set and does not enter §14.1's held-out statistics |

The three compounds whose top-level ATC disagrees between the datasets (Orphenadrine, Ketoconazole-Levoketoconazole, Diphenhydramine-Dimenhydrinate) are **not mapping errors.** The salt drops out at the SMILES standardisation stage and the 14-character key does not distinguish enantiomers or stereoisomers. Those two stages together merged into one molecule what the WHO lists as separate substances (checked directly in the WHO ATC index). Not one of the three is an L code, so §14.1 is unaffected.

---

*This document was generated by `src/make_report.py` from the result files in `results/`. To change a number, re-run the analysis in question and then re-run this script.*
