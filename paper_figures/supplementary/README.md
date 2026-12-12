# Supplementary data

Every supplementary figure, table and supplementary-text number, in one folder. Everything is computed from the
**released (repro) models**; nothing is retrained. `MANIFEST.csv` lists each output with its source file, the row
filter applied, the analysis that produced it (bootstrap size, p-value convention), the source's git commit and a
sha256.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/build.py               # collect (~10 s)
    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/build.py --regenerate  # rerun fig3/fig4 generators first (~20 s)

The build ends with cross-source consistency checks: cohort sizes, the full model's ROC-AUC, PR-AUC, Brier score and
top-10% rate, and the E2 primary result. It exits non-zero if any check fails. The E1–E4 validation runs are never
rerun here; their committed results are read.

**Formats.** Figures are SVG plus PNG (300 dpi). Numbers are CSV. Each copied CSV keeps every original column
unchanged and adds `source` and `analysis` columns. Rates and probabilities are on the 0–1 scale unless a column
says otherwise.

## Two sources for Tables S2–S4 (suffix `__main` vs `__validation_e2`)
- **`__main`:** the numbers behind the main-text figures, so the supplement agrees with them.
  - Fig 3 selection: drug-cluster bootstrap with B = 1,000. The resolution floor is p = 0.002.
  - Brier comparison: B = 100,000, unadjusted p, with `p_holm` in the file.
- **`__validation_e2`:** the validation harness (`validation/harness.py`).
  - B = 2,000. Holm p is given for the prespecified family (`holm_family`, `p_holm`).
  - Adds the combined historical rate, L2 logistic regression and single-group XGBoost comparators.
- **Agreement:** point estimates agree where both sources report the same quantity (the build checks this). CIs
  differ slightly because B differs.
- **Zero p:** a p of 0 in a validation file means no resample crossed zero, i.e. p < 1/2,000.

## Figures
| Item | File | Source | Notes |
|---|---|---|---|
| **S1** Brier comparison | `figures/figS1_brier.{svg,png}` | `fig3_program_prioritization/old_fig3b.*`, copied unchanged | Made by `fig3_program_prioritization/plot.py:fig3b()`. That script still writes it as `fig3b.*`, not `old_fig3b.*`. Data: `tables/tableS4_brier__main.csv`, cohort `all`, window `2020-2021`. Four methods: full, M+D, historical drug rate, historical disease rate. The combined rate is in the Table S4 CSVs. |
| **S2** Calibration before and after Platt scaling | `figures/figS2_calibration.{svg,png}` | `extract/figS2_calibration.py` | **Full model** on the mature 2020–21 cohort (1,486 programs). Shows the raw XGBoost score and the Platt-calibrated probability from `validation/e2/predictions/scores_test.parquet`. The x-axis is "Model score / calibrated probability" because the two curves sit on different scales. The calibrated values reproduce E2 exactly (asserted). Bins, Brier, slope, ECE (95% CIs) and the paired Brier difference are in `tables/figS2_*.csv`. |
| **S3** Score distributions | `figures/figS3_score_distributions.{svg,png}` | `extract/figS3_score_distributions.py` | Full-model raw score (x-axis "Model score") for approved and not-approved test programs. Panels: all test programs (2,637), programs of seen drugs (2,270) and programs of unseen drugs (367). Seen/unseen is E4's drug-ID definition (`validation/e4/results/program_strata.csv`). Scores are checked against the staged full model. Uses the same plot style as S2. Counts and medians are in `tables/figS3_score_distributions_counts.csv`. The original `figures_v3/make_figure_s3.py` is left unchanged and not used. |

### Draft captions
**Figure S2. Calibration of the full model before and after Platt scaling.**
- **Cohort:** the 1,486 mature test programs that started in 2020–2021 (14.1% approved).
- **Top panel:** observed approval rate against the mean prediction in 10 equal-frequency bins, for the raw model score
  (grey) and the Platt-calibrated probability (blue). The dashed line marks perfect calibration.
- **Calibrator:** fit on 5-fold out-of-fold predictions over training-period programs only.
- **Bottom panel:** number of programs at each predicted value.
- **Effect of calibration:**
  - Brier score from 0.115 [0.103, 0.128] to 0.101 [0.088, 0.114] (difference −0.014 [−0.021, −0.007], p < 0.001);
  - ECE from 0.088 to 0.023;
  - calibration slope from 0.80 to 1.00;
  - mean prediction from 23.0% to 13.0%, against an observed 14.1%.
- **Intervals:** 95% drug-cluster bootstrap CIs (2,000 resamples). The two-sided paired bootstrap p is below the
  1/2,000 resolution.

**Figure S3. Distributions of full-model scores for approved and not-approved programs.**
- **Data:** raw (uncalibrated) model scores of the 2,637 test programs (start ≥ 2020), shown as density histograms.
- **Panels:**
  - all test programs;
  - programs whose drug appears in a training-period program (seen drugs; 2,270 programs, 846 drugs);
  - programs whose drug does not (unseen drugs; 367 programs, 291 drugs).
- **Median score, approved vs not approved:**
  - all programs: 0.40 vs 0.12;
  - seen drugs: 0.41 vs 0.12;
  - unseen drugs: 0.35 vs 0.14.

## Tables
| # | Files | Contents |
|---|---|---|
| **S1** Attrition and composition | `tableS1_attrition.csv`, `tableS1_outcomes.csv`, `tableS1_composition.csv`, `tableS1_mapping_coverage.csv` | Attrition stages (recomputed with the release's label policy and row filter), outcome counts, composition of five cohorts and annotation coverage. Composition columns: programs, drugs, indication strings, ICD sets, codes and 3-character categories, approval rate, failures by phase, start years. Cohorts: all, training period, early-stopping slice, test and mature. |
| **S2** Feature ablations and discrimination | `tableS2_ablations__repro.csv`, `tableS2_ablation_cis__cluster_ci.csv`, `tableS2_discrimination__main.csv` (+ `_all_variants`), `tableS2_discrimination{,_differences}__validation_e2.csv` | **Ablations:** ROC-AUC, PR-AUC and F1 for all 11 feature configurations (all, seen and unseen strata). Drug-cluster CIs exist for the molecule-only, M+D and full models, plus HINT and ChemAP. **Discrimination with CIs:** for the models and the historical drug, disease and combined rates (M = 1), and the E2 comparators with paired differences. |
| **S3** Program prioritization | `tableS3_prioritization{,_comparisons}__main.csv`, `tableS3_improvement_at_10__main.csv`, `tableS3_selection_curves__main.csv`, `tableS3_prioritization{,_differences}__validation_e2.csv`, `tableS3_selection_curves__validation_e2.csv` | Top 5/10/20/50% approval rates and paired gaps (absolute and relative, with p), for the full test set and the mature 2020–21 cohort (re-ranked). Full 1–100% curves are in the `selection_curves` files. |
| **S4** Probability estimation and calibration | `tableS4_brier{,_comparisons,_raw_vs_platt}__main.csv`, `tableS4_calibration{,_differences}__validation_e2.csv`, `tableS4_reliability__validation_e2.csv`, `tableS4_logreg_cv__validation_e2.csv` | Brier before and after Platt scaling, baselines including the combined rate, paired differences, p and Holm p. Also calibration slope, ECE and reliability bins. The `logreg_cv` file holds the logistic-regression C selection. |
| **S5** Temporal training restrictions | `tableS5_{attrition,levels,differences,subsample_band}__validation_e1.csv` | E1: T = 2, 3, 5-year buffers, R_T training sets, the 20 size-matched subsamples per T, and the combined rate refit on R_T. Holm p only for the prespecified family. |
| **S6** Unresolved-program sensitivity | `tableS6_{cohorts,levels,differences,top10_composition,curves}__validation_e3.csv` | E3: the 2020–21 cohort with and without the 1,173 unresolved programs. |
| **S7** Generalization and subgroups | `tableS7_{subgroups,levels,differences,did,composition,program_strata}__validation_e4.csv` | E4: seen/unseen molecule and drug ID, and initial phase. Holm across the 9 prespecified subgroups. Also the exploratory difference-in-differences and the program-level stratum assignments. |

## Supplementary-text numbers (`text_numbers/`)
| Topic | Files | Source |
|---|---|---|
| Feature dimensionality and missingness | `features_dimensionality.csv`, `features_encoders.csv`, `features_missingness_by_{group,column}.csv` | `extract/features.py`: the fitted pipeline in `repro/models/full.pkl` (raw dimension 11,177 → 250 model inputs, reducer, variance explained) and missingness from `repro/data` |
| Disease-prioritization cohort and TxGNN coverage | `disease_cohort_attrition.csv`, `disease_cohort_mapping.csv`, `disease_cohort_list_lengths.csv` | `extract/disease_cohort.py`. Path from 14,134 programs to 12,201 pairs, 8,344 TxGNN-covered pairs, 8,313 without conflicts, and the 512-drug / 5,013-pair Fig 4 cohort. Also the ICD → TxGNN mapping tiers and the other within-drug cohorts. |
| Duplicate-pair and seen/unseen-drug sensitivity | `disease_sensitivity_dedup_seeds{,_summary}.csv`, `disease_sensitivity_seen_unseen_drugs.csv`, `disease_sensitivity_failures_before_approval.csv` | `analysis/disease_base_rate_selection` (repro models; duplicates removed: 103 programs, 198 drugs; seeds 0–9; seen ID / unseen ID / purely unseen) and `analysis/failures_before_approval` (temporal / duplicates removed / start ≤ 2021 / CV) |
| Exact top-k disease prioritization | `disease_topk_results.csv`, `disease_topk_comparisons.csv` | `fig4_topk_approval_rate/{results,comparisons}.csv`, k = 1–20 |
| Within-drug ROC-AUC, MAP, MRR | `disease_within_drug_ranking_{metrics,comparisons}.csv` | `fig4_topk_approval_rate/ranking_{metrics,comparisons}.csv` |

## Caveats
- **Table S1 upstream stages:** the counts from AACT retrieval through the SMILES filter (196,291 … 55,350) come
  from the external drug-success-report `pipeline.log` and cannot be recomputed here (`recomputed = False`). The
  55,350 is checked against the released source table. The old supplement reported "17,843 removed by the ICD-10
  filter"; this splits it into 6 programs without a fingerprint and 17,837 without an ICD-10 code.
- **Ablation CIs:** drug-cluster CIs exist only for the molecule-only, M+D and full configurations. The other
  8 ablation configurations have point estimates only.
- **Multiple testing:** the main-text Fig 3, Fig 4 and disease-prioritization p-values are unadjusted. Holm-adjusted
  values exist only where a file has a `p_holm` column (validation E1–E4 and the Brier comparison).
- **Not used here:** `figures/supplementary/` is an older supplement built from the superseded `runs_final` models.
