# Supplementary data

Every supplementary figure, table and supplementary-text number, in one folder. Everything is computed from the
**released (repro) models**; nothing is retrained. `MANIFEST.csv` lists each output with its source file, the row
filter applied, the analysis that produced it (bootstrap size, p-value convention), the source's git commit and a
sha256.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/build.py               # collect (~10 s)
    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/build.py --regenerate  # rerun fig3/fig4 generators first (~20 s)
    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/build.py --skip-extract  # recollect tables only; figures untouched

The build ends with cross-source consistency checks: cohort sizes, the full model's ROC-AUC, PR-AUC, Brier score and
top-10% rate. It also checks the authoritative primary values (top-10% CIs, the full − drug-rate gap and the
mature-cohort p-values; see below) and the E2 robustness Holm family. It exits non-zero if any check fails. The E1–E4
validation runs are never rerun here; their committed results are read.

**Formats.** Figures are SVG plus PNG (300 dpi). Numbers are CSV. Each copied CSV keeps every original column
unchanged and adds `source` and `analysis` columns. Rates and probabilities are on the 0–1 scale unless a column
says otherwise.

## Statistical methods
Every confidence interval is a 95% percentile interval from a cluster bootstrap that resamples **drugs** with
replacement. Each drug's programs (or candidate diseases) enter with the drug's resample count. Within one analysis,
every method is evaluated on the same resamples, so differences between methods are paired. Two-sided bootstrap
p-values are p = 2·min(P(Δ ≤ 0), P(Δ ≥ 0)) over the resamples, unless stated otherwise. The analyses differ in the
number of resamples B, so each file's `analysis` column (and `MANIFEST.csv`) names the run it comes from.

**Primary analyses.** These are the numbers to quote in the main text and the primary supplementary tables (file
suffix `__primary`).

| Analysis | Files | Resampling | p-value | Multiplicity |
|---|---|---|---|---|
| Program prioritization (top-X% approval rates, gaps) | `tableS3_*__primary.csv`; Fig 3 | Drugs, **B = 1,000**, seed 0 (`fig3_program_prioritization/run_selection.py`; draws identical to `analysis/baseline_incremental_value/core.py`) | No +1 correction. A reported p of 0 means no resample crossed zero, i.e. p < 0.002 (shown as p = 0.002, i.e. 2/1,001, in Fig 3). | Unadjusted |
| Program discrimination (ROC-AUC, PR-AUC; historical rates incl. combined) | `tableS2_discrimination*__primary.csv` | Drugs, **B = 1,000**, seed 0 (`core.py`, `N_BOOT = 1000`) | As above | Unadjusted |
| Brier comparison (Platt-calibrated models vs historical rates) | `tableS4_brier*__primary.csv`; Fig S1 | Drugs, **B = 100,000**, seed 0 (`analysis/brier_comparison/run.py`) | +1 correction: p = 2·(1 + count)/(B + 1) | Holm within this run (`p_holm`, same resamples as `p`) |
| Disease prioritization (top-k, within-drug ROC-AUC/MAP/MRR) | `text_numbers/disease_topk_*`, `disease_within_drug_*` | Drugs, **B = 1,000**, seed 0 (`analysis/common.py`) | No +1 correction; p of 0 means p < 0.002 | Unadjusted |
| Disease sensitivity (duplicates removed, seeds, seen/unseen drugs) | `text_numbers/disease_sensitivity_*` | Drugs, **B = 1,000** (`analysis/common.py`) | As above | Unadjusted |
| Feature-ablation CIs | `tableS2_ablation_cis__cluster_ci.csv` | Drugs, **B = 1,000**, seed 0 (`analysis/common.py:cluster_bootstrap_rows`) | — | — |

**Robustness analyses (validation harness, `validation/harness.py`).** These are distinct analyses, reported
separately from the primary results (file suffix `__robustness_e2_B2000`, and Tables S5–S7).
- **Resampling:** drugs, **B = 2,000**, seed 0 (numpy `default_rng(0)`).
- **p-values:** same formula as above; a reported 0 means p < 0.001.
- **Multiplicity:** Holm within each experiment's prespecified family, computed from that run's own unadjusted
  p-values:
  - E1: restricted model − combined rate refit on R_T, top 10%, per model across T;
  - E2: full − each method, top 10%, test set; reported on its own in `tableS3_multiplicity__robustness_e2_B2000.csv`;
  - E3: full − combined and full − M+D, top 10%, expanded cohort;
  - E4: full − combined, top 10%, across the 9 subgroups.
- **Scope:** E2 also covers the learned comparators (L2 logistic regression, molecule-only and disease-only XGBoost)
  and calibration slope and ECE. Fig S2 and its `figS2_*.csv` metrics are computed with this harness (B = 2,000).
- **Agreement with primary:** point estimates equal the primary analysis wherever both report the same quantity (the
  build checks this). CIs and p-values differ slightly because the resamples differ.

**Rules used in this supplement.**
- A comparison is reported with its estimate, CI and p from one run.
- Holm-adjusted p-values are quoted only next to the unadjusted p of the same run.
- No adjusted p from the 2,000-resample run is attached to a 1,000-resample estimate, or vice versa.

**Authoritative primary values** (B = 1,000; asserted by `build.py` against `tableS3_*__primary.csv`):

| Quantity (test set, start ≥ 2020, unless noted) | Value |
|---|---|
| Top-10% approval rate, full model | 67.0% [58.6, 74.4] |
| Top-10% approval rate, molecule + disease | 65.9% [58.8, 73.7] |
| Top-10% approval rate, historical drug rate | 51.2% [43.1, 59.6] |
| Top-10% approval rate, historical disease rate | 43.4% [37.2, 49.7] |
| Full model − historical drug rate, top 10% | +15.8 pp [8.5, 22.0], p < 0.002 |
| Mature cohort (2020–21), top 10%: full model vs historical drug rate | p = 0.014 |
| Mature cohort (2020–21), top 10%: full model vs historical disease rate | p = 0.002 |

The corresponding 2,000-resample (robustness) values are 58.5–74.5, 58.4–73.7, 42.8–59.5, 37.2–50.0, gap 8.8–22.4 pp,
and mature p = 0.010 and 0.001. They appear only in the `__robustness_e2_B2000` files.

## Figures
| Item | File | Source | Notes |
|---|---|---|---|
| **S1** Brier comparison | `figures/figS1_brier.{svg,png}` | `fig3_program_prioritization/old_fig3b.*`, copied unchanged | Made by `fig3_program_prioritization/plot.py:fig3b()`. That script still writes it as `fig3b.*`, not `old_fig3b.*`. Data: `tables/tableS4_brier__primary.csv` (B = 100,000), cohort `all`, window `2020-2021`. Four methods: full, M+D, historical drug rate, historical disease rate. The combined rate is in the Table S4 CSVs. |
| **S2** Calibration before and after Platt scaling | `figures/figS2_calibration.{svg,png}` | `extract/figS2_calibration.py` | **Full model** on the mature 2020–21 cohort (1,486 programs). Shows the raw XGBoost score and the Platt-calibrated probability from `validation/e2/predictions/scores_test.parquet`. The x-axis is "Model score / calibrated probability" because the two curves sit on different scales. The calibrated values reproduce E2 exactly (asserted). Bins, Brier, slope, ECE and the paired Brier difference are in `tables/figS2_*.csv`; their 95% CIs and p come from the robustness harness (B = 2,000). |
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
- **Intervals:** 95% drug-cluster bootstrap CIs and the two-sided paired bootstrap p come from one validation-harness
  run (2,000 resamples); p is below that run's resolution (p < 0.001).
- **Primary Brier CI:** the primary Brier analysis (Table S4, 100,000 resamples) gives 0.101 [0.089, 0.115] for the
  calibrated full model and 0.115 [0.103, 0.127] for the raw score. The difference from the CIs above reflects only the
  bootstrap resamples; the point estimates are identical.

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
| **S2** Feature ablations and discrimination | `tableS2_ablations__repro.csv`, `tableS2_ablation_cis__cluster_ci.csv`, `tableS2_discrimination__primary.csv` (+ `_all_variants`), `tableS2_discrimination{,_differences}__robustness_e2_B2000.csv` | **Ablations:** ROC-AUC, PR-AUC and F1 for all 11 feature configurations (all, seen and unseen strata). Drug-cluster CIs exist for the molecule-only, M+D and full models, plus HINT and ChemAP. **Discrimination with CIs:** for the models and the historical drug, disease and combined rates (M = 1), (primary, B = 1,000), and the E2 comparators with paired differences (robustness, B = 2,000). |
| **S3** Program prioritization | **Primary (B = 1,000):** `tableS3_prioritization{,_comparisons}__primary.csv`, `tableS3_improvement_at_10__primary.csv`, `tableS3_selection_curves__primary.csv`. **Robustness (B = 2,000):** `tableS3_prioritization{,_differences}__robustness_e2_B2000.csv`, `tableS3_selection_curves__robustness_e2_B2000.csv`, `tableS3_multiplicity__robustness_e2_B2000.csv` | Top 5/10/20/50% approval rates and paired gaps (absolute and relative, with p), for the full test set and the mature 2020–21 cohort (re-ranked). Full 1–100% curves are in the `selection_curves` files. Primary p-values are unadjusted. The Holm family exists only in the robustness run and is reported on its own in `tableS3_multiplicity` (difference, CI, unadjusted p and Holm p from the same run). |
| **S4** Probability estimation and calibration | **Primary (B = 100,000):** `tableS4_brier{,_comparisons,_raw_vs_platt}__primary.csv`. **Robustness (B = 2,000):** `tableS4_calibration{,_differences}__robustness_e2_B2000.csv`, `tableS4_reliability__robustness_e2_B2000.csv`, `tableS4_logreg_cv__robustness_e2_B2000.csv` | Brier before and after Platt scaling, baselines including the combined rate, paired differences, p and Holm p (Holm within the Brier run). Also, from the robustness run, calibration slope, ECE and reliability bins. The `logreg_cv` file holds the logistic-regression C selection. |
| **S5** Temporal training restrictions | `tableS5_{attrition,levels,differences,subsample_band}__validation_e1.csv` | Robustness analysis (B = 2,000). E1: T = 2, 3, 5-year buffers, R_T training sets, the 20 size-matched subsamples per T, and the combined rate refit on R_T. Holm p only for the prespecified family. |
| **S6** Unresolved-program sensitivity | `tableS6_{cohorts,levels,differences,top10_composition,curves}__validation_e3.csv` | Robustness analysis (B = 2,000). E3: the 2020–21 cohort with and without the 1,173 unresolved programs. |
| **S7** Generalization and subgroups | `tableS7_{subgroups,levels,differences,did,composition,program_strata}__validation_e4.csv` | Robustness analysis (B = 2,000). E4: seen/unseen molecule and drug ID, and initial phase. Holm across the 9 prespecified subgroups. Also the exploratory difference-in-differences and the program-level stratum assignments. |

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
- **Multiple testing:** the primary program-prioritization, discrimination and disease-prioritization p-values are
  unadjusted. Holm-adjusted values exist only in the Brier run (100,000 resamples) and the robustness runs E1–E4
  (2,000 resamples), each next to the unadjusted p of the same run.
- **Not used here:** `figures/supplementary/` is an older supplement built from the superseded `runs_final` models.

## Discrepancies not resolvable from existing outputs
- **No multiplicity correction for the primary (1,000-resample) comparisons.** The only Holm family for program
  prioritization comes from the 2,000-resample robustness run. For full model − combined rate at top 10% on the test
  set, that run gives +7.6 pp [0.8, 14.4], p = 0.026, Holm p = 0.052. The primary run gives +7.6 pp [0.5, 14.1],
  p = 0.034 (unadjusted). Applying Holm to the primary p-values would be a new analysis, so it is not done here; the
  two runs are reported separately.
- **The primary Brier analysis used 100,000 resamples, not 1,000.** No 1,000-resample Brier output exists. Table S4
  and Fig S1 are therefore described as B = 100,000.
- **Resolution-limited primary p-values.** Primary comparisons with no resample crossing zero are recorded as p = 0
  and can only be reported as p < 0.002 (B = 1,000); exact values are not recoverable without rerunning with more
  resamples.
- **Outside this folder, not changed** (they are not supplementary files):
  - `validation/REPORT.md` and `validation/CLAIMS.md` quote the 2,000-resample E2 CIs, e.g. top-10% 67.0
    [58.5, 74.5] and full − drug rate +15.8 [8.8, 22.4]. They are correct for E2, but differ from the primary values.
  - `paper_figures/fig3_program_prioritization/README.md` gives the mature-cohort full vs drug-rate top-10% p as
    "p = 0.01" (rounded); the unrounded primary value is 0.014.
