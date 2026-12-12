# Supplementary data

This folder holds exactly what the manuscript's supplement reports:
- 3 figures;
- Tables S2–S8, one CSV per sub-table;
- one file of numbers quoted in the supplementary prose.

Everything comes from the **released (repro) models** and their saved scores. Nothing is retrained or re-predicted.
`MANIFEST.csv` lists each output with its row count, sources, analysis, the git commits of the source folders and a
sha256.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/build.py                 # full build (~1 min)
    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/build.py --skip-extract  # reuse _work/ and figures/
    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/build.py --regenerate    # rerun fig3/fig4 generators first

The build runs the extractors in `extract/`. Their numeric outputs go to `_work/`, which is internal, git-ignored
and never exported. The build then runs about 30 identity checks and stops before writing anything if one fails.
Every CSV carries `source` and `analysis` columns. Rates are fractions (0–1) unless a column name ends in `_pp`
(percentage points) or `_pct`.

## Statistical methods
**Confidence intervals and p-values.**
- **Bootstrap:** every CI and p-value is a **drug-cluster bootstrap with B = 1,000 resamples, seed 0**. Drugs are
  resampled with replacement, and each drug's programs enter with that drug's count.
- **CIs:** 95% percentile intervals.
- **p-values:** two-sided, p = 2·min(P(Δ ≤ 0), P(Δ ≥ 0)), with no +1 correction. A reported p of 0 means no
  resample crossed zero, i.e. **p < 0.002**.

**Identical draws.** The resamples are those of the primary analysis:
- the generator is `numpy.default_rng(0)`, with counts = `bincount(integers(0, n_drugs, n_drugs))` and drugs coded in
  the row order of `validation/e2/predictions/scores_test.parquet`;
- this sequence is shared by `fig3 run_selection.py`, `analysis/baseline_incremental_value/core.py` and
  `validation/harness.py`;
- within an evaluation cohort, every method and every analysis therefore sees the same resamples, so all differences
  are paired;
- the cohorts are the test set (2,637 programs), the mature 2020–21 cohort (1,486), the expanded cohort with
  unresolved programs (2,659), and each E4 subgroup;
- the disease-prioritization numbers (prose sections 04–06) are a separate cohort: 512 drugs, drug-level bootstrap
  with B = 1,000 (`analysis/common.py`).

**Reuse and recomputation.**
- **Primary results are reused** where they exist: Fig 3 selection (`fig3 .../data/*.csv`), the
  baseline-incremental-value discrimination (`results_temporal.csv`) and Fig 4.
- **Everything else is re-bootstrapped at B = 1,000** on saved scores by `extract/bootstrap_b1000.py`. This covers
  the learned comparators, the feature ablations, Brier and calibration, and E1, E3 and E4. The committed 2,000-
  and 100,000-resample results are superseded and not exported.
- **Identity checks:** wherever the two overlap, `build.py` asserts they are equal to 1e-12. The checked overlaps
  are:
  - the Fig 3 curves and comparisons, in both cohorts;
  - all baseline-incremental-value levels and deltas;
  - the E1 unrestricted rows, against the primary 67.0% [58.6, 74.4] and 65.9% [58.8, 73.7];
  - the E3 resolved cohort, against the mature cohort;
  - E4 seen/unseen drug ID, against the historical-record sensitivity rows;
  - Fig S2, against Table S5.

  A separate scan confirms that every value exported in more than one file is bitwise identical.

**Multiple testing.** Holm step-down correction is applied within each prespecified family, recomputed on the
B = 1,000 p-values. All comparisons in a family are computed and corrected even where only some are exported.

| Family | Comparisons | Table |
|---|---|---|
| Program prioritization | Full − each of 7 comparators, top 10%, test set | S4b |
| Probability estimation | Full and M+D − drug, disease and combined rates, Brier, mature cohort | S5b |
| Training-outcome timing | Per model: R_T − refit combined rate, top 10%, T = 2, 3, 5 | S6b |
| Unresolved programs | Expanded cohort, top 10%: full − combined, full − M+D | S7c |
| Generalization | Full − combined, top 10%, the 9 non-exploratory subgroups | S8c |

All other p-values are unadjusted. Rows outside a family have an empty `p_holm`.

**Calibration.** Probabilities are the saved Platt-calibrated values: the calibrator is fit on 5-fold out-of-fold
training predictions. Brier, slope and ECE (10 equal-frequency bins) use the mature cohort only, because the test
set includes programs whose outcomes are not yet mature.

## Figures (`figures/`, SVG + 300-dpi PNG)
| Item | Generator | Notes |
|---|---|---|
| **S1** Brier scores | `extract/figS1_brier.py` | Fig 3B's drawing code (`fig3 plot.py:fig3b`, unchanged), fed the B = 1,000 Brier block. Bracket p-values are floored at 2/1,001, like Fig 3A, so they show `**` where B = 100,000 gave `***`. Numbers are in Table S5. |
| **S2** Calibration before and after Platt scaling | `extract/figS2_calibration.py` | Full model, mature cohort; the image is unchanged from before. Numbers are in prose section 11 and Table S5. |
| **S3** Score distributions | `extract/figS3_score_distributions.py` | Raw full-model score, approved vs not approved, for all, seen-drug and unseen-drug test programs. The image is unchanged. Numbers are in prose section 12. |

### Draft captions
**Figure S1. Brier scores of the calibrated models and historical rates.**
- **Cohort:** the 1,486 programs that started in 2020–2021.
- **Brier scores (lower is better):**
  - full model 0.101 [0.088, 0.115];
  - molecule + disease 0.099 [0.087, 0.112];
  - historical drug rate 0.117 [0.105, 0.131];
  - historical disease rate 0.117 [0.103, 0.132];
  - the dashed line is a constant prediction at the training approval rate (0.122).
- **Brackets:** full model vs drug rate −0.016 [−0.023, −0.008] and vs disease rate −0.016 [−0.022, −0.009], both
  p < 0.002 (two-sided paired bootstrap).
- **Intervals:** 95% drug-cluster bootstrap CIs, 1,000 resamples.

**Figure S2. Calibration of the full model before and after Platt scaling.**
- **Cohort:** the 1,486 mature test programs that started in 2020–2021 (14.1% approved).
- **Top panel:** observed approval rate against the mean prediction in 10 equal-frequency bins, for the raw model
  score (grey) and the Platt-calibrated probability (blue). The dashed line marks perfect calibration.
- **Calibrator:** fit on 5-fold out-of-fold training predictions only.
- **Bottom panel:** distribution of each score.
- **Effect of calibration:**
  - Brier score from 0.115 [0.103, 0.127] to 0.101 [0.088, 0.115] (difference −0.014 [−0.021, −0.006],
    p < 0.002);
  - ECE from 0.088 [0.071, 0.109] to 0.023 [0.020, 0.046];
  - calibration slope from 0.80 [0.67, 0.93] to 1.00 [0.85, 1.16];
  - mean prediction from 23.0% to 13.0%, against an observed 14.1%.
- **Intervals:** 95% drug-cluster bootstrap CIs, 1,000 resamples.

**Figure S3. Distributions of full-model scores for approved and not-approved programs.**
- **Data:** raw (uncalibrated) scores of the 2,637 test programs (start ≥ 2020), shown as density histograms.
- **Panels:**
  - all programs;
  - programs of drugs seen in training (2,270 programs, 846 drugs);
  - programs of unseen drugs (367 programs, 291 drugs).
- **Median score, approved vs not approved:**
  - all programs: 0.40 vs 0.12;
  - seen drugs: 0.41 vs 0.12;
  - unseen drugs: 0.35 vs 0.14.

## Tables (`tables/`)
| Table | Files | Contents |
|---|---|---|
| **S2** Dataset | `tableS2a_attrition`, `tableS2b_composition`, `tableS2c_mapping_coverage` | **a:** filtering stages with retained and removed counts. Stages up to the SMILES filter come from the upstream pipeline log (`recomputed = False`); later stages are recomputed with the release's label policy. **b:** programs, drugs, indication strings, ICD-10 code sets and approvals for all, training, test and mature cohorts. **c:** drug name → SMILES and condition → ICD-10 mapping coverage. |
| **S3** Discrimination | `tableS3a_discrimination` | Test set ROC-AUC and AP (average precision) with CIs. Rows: full and M+D models, the drug, disease and combined historical rates (M = 1), L2 logistic regression, all 11 released feature configurations, and HINT and ChemAP. The E2 "molecule-only" and "disease-only XGBoost" comparators are the released molecule and disease configurations (identical scores), so they are listed once. |
| **S4** Program prioritization | `tableS4a_selection_budgets`, `tableS4b_full_vs_comparators_top10`, `tableS4c_vs_combined_by_budget` | **a:** approval rate among the top 5/10/20/50%, for both cohorts (the mature cohort is re-ranked within itself). **b:** full model − each of the 7 comparators at top 10%, both cohorts; Holm on the test-set family. **c:** full and M+D − combined rate at the four budgets, both cohorts (pp and relative gaps). |
| **S5** Probability estimation | `tableS5a_brier`, `tableS5b_calibrated_vs_historical`, `tableS5c_calibrated_vs_raw` | Mature cohort. **a:** Brier scores with CIs and mean predictions, for the calibrated models and rates, the raw scores and the constant reference. **b:** calibrated models − historical rates, with Holm. **c:** calibrated − raw. |
| **S6** Training-outcome timing | `tableS6a_training_conditions`, `tableS6b_restricted_vs_refit_combined` | Test set only. **a:** for unrestricted and 2-, 3- and 5-year outcome buffers: training programs and approvals, top-10% rate, the refit combined rate's top-10% rate, and the 20 size-matched controls' mean and 2.5–97.5% range (point estimates, no bootstrap). **b:** restricted model − refit combined rate, with Holm. The unrestricted rows are the primary values. |
| **S7** Unresolved programs | `tableS7a_cohorts`, `tableS7b_levels`, `tableS7c_comparisons` | Resolved (1,486) and expanded (2,659, including 1,173 unresolved programs counted as failures) 2020–21 cohorts. **b:** top-10% rate and ROC-AUC for full, M+D and combined. **c:** full − combined, M+D − combined and full − M+D, for both metrics and both cohorts, with Holm on the prespecified pair. |
| **S8** Generalization | `tableS8a_subgroups`, `tableS8b_levels`, `tableS8c_full_vs_combined` | The 10 subgroups: seen/unseen molecule, seen/unseen drug ID, 5 initial phases, and the exploratory "new drug ID, known molecule". **b:** top-10% rate and ROC-AUC for full, M+D and combined. **c:** full − combined for both metrics, with Holm over the 9 non-exploratory subgroups at top 10%. |

## Prose numbers (`text_numbers/supplementary_text_numbers.csv`)
One long file. Columns: `section, quantity, method, comparison, metric, k_or_budget, estimate, lo, hi, p, p_holm,
n, unit, source, analysis`.

| Section | Contents |
|---|---|
| 01 | Feature dimensionality: raw and reduced dimensions, reducer and variance explained per group (11,177 → 250 inputs). Encoder dimensions, vocabulary sizes and top-k caps. |
| 02 | Target and pathway missingness (overall, training, test); molecule, ICD-10 and ADMET completeness (0% missing). |
| 03 | Disease cohort: filtering from 14,134 programs to the 5,013-pair / 512-drug evaluation cohort. TxGNN mapping tiers **of the evaluation cohort itself** (exact 3,241, sub5 1,159, cat3 613 pairs) and of all pairs. Conflicting duplicate labels (43 overall, 31 TxGNN-covered). Candidates per drug (median 6, minimum 2, maximum 92). |
| 04–06 | Disease prioritization: top-k approval rate for 5 methods at k = 1–5 and 10. Full and M+D − TxGNN at those k, and full − base rate at k = 1, 2, 3, 5 (the Fig 4a brackets). Within-drug ROC-AUC, MAP and MRR for all methods, and their 15 paired comparisons. |
| 07 | Temporal discrimination: full − M+D, full − combined and M+D − combined, ROC-AUC and AP, test and mature cohorts. |
| 08 | Duplicate-pair sensitivity: full − combined, top 10%, +6.3 pp [−1.7, 12.9]. The source stores no p. |
| 09 | Historical-record sensitivity (drugs with prior training records): full − combined, top 10%, +4.8 pp [−1.4, 12.4], p = 0.128. This is the same row as S8c, seen drug ID. |
| 10 | Combined-rate top-10% approval rate at smoothing M = 0, 1, 5, 10. |
| 11–12 | Supporting numbers for Fig S2 and Fig S3. |

## Discrepancies and changes to note
- **Brier comparisons changed with the move from 100,000 to 1,000 resamples.**
  - Full model − combined rate (mature cohort) is now −0.0055 [−0.0102, +0.0007], p = 0.068, Holm p = 0.068.
    The previous 100,000-resample run gave [−0.0107, −0.0004], p = 0.035, which excluded zero. The point estimate
    is unchanged.
  - The other Brier conclusions are unchanged.
  - Any main-text Brier CI or p taken from the 100,000-resample run will not match Table S5.
- **The Holm p for full − combined at top 10% (S4b) is now 0.068.** The unadjusted primary p is 0.034. The 2,000-resample
  run gave 0.052.
- **Historical-record sensitivity is +4.8 pp, not +4.9.** The estimate is 0.04846, which rounds to 4.8; the CI
  [−1.4, 12.4] matches.
- **`analysis/cluster_ci/figure_cis.csv` holds single-feature ablation CIs from the older `runs/` models.** For
  example, M+D ROC-AUC is 0.7506 there against 0.7734 in the release. It is not used. S3a recomputes all 11
  released configurations instead.
- **Superseded files outside this folder, left unchanged:**
  - `validation/e*/results/` and `validation/REPORT.md` and `CLAIMS.md` (2,000 resamples);
  - `analysis/brier_comparison/` (100,000 resamples);
  - `analysis/cluster_ci/results.csv`, whose CIs use different draws;
  - the fig3 README's "p = 0.01", where the value is 0.014.
- **The E4 exploratory subgroup** ("new drug ID, known molecule", n = 122) is reported but is outside the Holm family,
  as prespecified.
- **The previous 58-file export** is archived in `archive/pre_pruning_2026-12-12/` with its `build.py`, extractors
  and the earlier `tables.zip` and `text_numbers.zip`.
