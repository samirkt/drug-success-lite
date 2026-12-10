# Selection curve: FDA approval rate vs. share of programs selected

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/selection_curve/run.py    # curves*.csv, improvement_at_10*.csv (~20 s)
    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/selection_curve/plot.py   # selection_curve{,_2020_2021}.{png,pdf,svg}
                                                                                    # + selection_bars{,_2020_2021}.{png,pdf,svg}

No training. Scores and baselines come from `analysis/baseline_incremental_value/` (`run.load`, `core.baselines`,
`core.prep`):

- **Cohort:** 2,637 temporally held-out programs (start ≥ 2020), 1,137 drugs, 624 approved (23.7%).
- **2020–2021 group:** the 1,486 of these programs that started in 2020 or 2021 (798 drugs, 210 approved, 14.1%).
  See the section below.
- **Models:** released repro full and molecule + disease models.
- **Historical baselines:** training programs only (start ≤ 2019), pseudocount M = 1.
  - Disease rate: keyed on the program's set of 3-character ICD codes.
  - Drug rate: the drug's other training programs.
  - Combined rate: logistic regression on both, fitted on out-of-fold training rates.
- **Random:** the overall approval rate.

**Method.** Rank programs by each score and take the top X%, for X = 1..100. Programs tied at the cutoff count
fractionally. CIs are 95% percentile intervals from a 1,000-replicate drug-cluster bootstrap (seed 0). Every method
uses the same resamples, so model − baseline gaps are paired.

`run.py` stops with an error unless:
- either group has unexpected counts (2,637 programs, 1,137 drugs, 624 approvals; or 1,486, 798, 210)
- levels and CIs at 10/20/50%, and the percentage-point gaps at 10%, match `results_temporal.csv` (2020–2021:
  a separate `core.bootstrap` run on the same programs)
- every curve equals its overall approval rate at 100% (23.7%, or 14.1% for 2020–2021)

`improvement_at_10.csv` picks the strongest drawn baseline at 10% from the data (the combined rate). The relative
improvement is model rate / baseline rate − 1, and its CI comes from the same bootstrap draws.

## Results at 10% selected

| Method | Approval rate | vs. combined |
|---|---|---|
| Full model | 67.0% | +12.8% relative [+0.9%, +25.7%]; +7.6 pp [+0.5, +14.1], p = 0.03 |
| Molecule + disease | 65.9% | +10.8% relative [+1.8%, +24.3%]; +6.5 pp [+1.1, +13.4], p = 0.02 |
| Combined historical rate | 59.4% | |
| Drug historical rate | 51.2% | |
| Disease historical rate | 43.4% | |
| Random | 23.7% | |

The relative improvement is 12.8%, not the 13.6% in the original figure spec. 13.6% does not come out of the
primary setting.

## 2020–2021 programs only

**Why:** newer programs mostly appear in the data only if they were approved. The approval rate rises from 12% for
2020 starts to 55% for 2024 and 100% for 2026. Programs from 2020–2021 have had the most time to finish.

**How:** programs are ranked again within this group, so the top 10% is about 149 programs. Scores and historical
rates are unchanged. Files end in `_2020_2021`. `improvement_at_10_2020_2021.csv` compares each model with all three
historical rates and marks the strongest.

| Method | Approval rate in top 10%, all programs | 2020–2021 [95% CI] |
|---|---|---|
| Full model | 67.0% | 49.1% [37.1, 59.2] |
| Molecule + disease | 65.9% | 51.8% [40.1, 62.0] |
| Combined historical rate | 59.4% | 42.5% [34.2, 53.3] |
| Drug historical rate | 51.2% | 35.3% [25.8, 47.3] |
| Disease historical rate | 43.4% | 31.6% [23.5, 41.4] |
| Random | 23.7% | 14.1% [12.0, 16.4] |

Model minus historical rate, 2020–2021 (percentage points):

| Compared with | Full model | Molecule + disease |
|---|---|---|
| Combined (strongest) | +6.6 [−4.1, +14.1], p = 0.30 | +9.3 [−1.3, +16.3], p = 0.10 |
| Drug | +13.9 [+3.3, +21.5], p = 0.01 | +16.6 [+5.0, +24.0], p = 0.004 |
| Disease | +17.5 [+7.3, +26.1], p = 0.002 | +20.2 [+9.7, +28.8], p < 0.002 |

Both models clearly beat the drug rate and the disease rate. Their lead over the combined rate is about as large as
before, but with fewer programs it is no longer statistically clear.

**Draft caption.** Approval rate among the top-ranked programs on the 1,486 held-out programs that started in 2020 or
2021, ranked within this group. Bands are 95% confidence intervals from a drug-cluster bootstrap (1,000 resamples).
At 10% selected, the full model's approval rate is 49.1%, against 42.5% for the strongest historical baseline
(combined rate): a difference of 6.6 points (95% CI −4.1 to 14.1). All curves meet at 14.1%.

## Draft caption (all programs)

Approval rate among the top-ranked programs on 2,637 temporally held-out drug–disease programs. Programs are ranked
by each method's score, and the y-axis gives the share of selected programs that achieved FDA approval. Bands are
95% confidence intervals from a drug-cluster bootstrap (1,000 resamples). Historical rates use only programs that
started in 2019 or earlier. At 10% selected, the full model's approval rate is 67.0%, against 59.4%
for the strongest historical baseline (combined drug and disease rates): a relative improvement of 12.8% (95% CI
0.9–25.7%). All curves converge to the overall approval rate of 23.7% at 100% selection. Estimates at small
selection budgets rest on few programs (1% ≈ 26 programs) and are correspondingly noisy.

## Bar charts at 5 / 10 / 20 / 50% (`selection_bars*.{png,pdf,svg}`), with TxGNN

The bars compare our two models with TxGNN and the historical drug and disease rates. The combined rate is left out
of the bars for now; it is still in the CSVs.

- **Programs:** TxGNN can score only some programs, so every method is ranked again within the programs it covers.
  All methods therefore select from the same programs.
  - All start years: 1,564 programs, 723 drugs, 374 approved (23.9%).
  - 2020–2021: 878 programs, 512 drugs, 126 approved (14.4%).
- **TxGNN scores:** the weak mask (the pair's own graph edges removed), Platt-calibrated, from
  `analysis/brier_comparison/scores.parquet`. Run `analysis/brier_comparison/run.py` first. Calibration does not
  change the ranking.
- **Files:** `run.py` writes `curves_txgnn{,_2020_2021}.csv` and `comparisons_txgnn{,_2020_2021}.csv` for these
  groups. The full-cohort files above are unchanged.
- **Comparisons:** each CSV has every model × baseline pair (combined, drug, disease, TxGNN) at 5/10/20/50%. Each row
  has the percentage-point gap, the relative improvement, the CIs and an unadjusted two-sided paired bootstrap `p`.
- **Brackets:** only the full model vs. TxGNN, the drug rate and the disease rate. The molecule + disease
  ablation's comparisons are in the CSVs but not drawn.
- **Stars:** drawn from that p, with no multiple-comparison adjustment. A bootstrap p of 0 is floored at
  2 / 1,001 ≈ 0.002, the smallest value 1,000 resamples can resolve, so the strongest marker is `**`.
- **Checks:** on the covered programs, `run.py` checks the levels and gaps for every method except TxGNN against a
  separate `core.bootstrap` run. TxGNN is not in that reference calculation.

Approval rate in the top 10% of covered programs [95% CI]:

| Method | All start years | 2020–2021 |
|---|---|---|
| Full model | 63.9% [55.5, 78.4] | 49.9% [35.5, 61.8] |
| Molecule + disease | 65.9% [55.2, 75.3] | 53.3% [40.4, 65.6] |
| TxGNN | 50.8% [41.1, 61.5] | 43.3% [30.3, 52.5] |
| Historical drug rate | 51.0% [40.7, 63.9] | 33.0% [22.0, 47.9] |
| Historical disease rate | 44.5% [35.8, 54.7] | 32.3% [20.3, 44.0] |
| Random | 23.9% | 14.4% |

Model minus TxGNN, percentage points [95% CI], p:

| Selected | Full, all | Molecule + disease, all | Full, 2020–2021 | Molecule + disease, 2020–2021 |
|---|---|---|---|---|
| 5% | +25.6 [+13.5, +41.9], p < 0.002 | +17.9 [+2.5, +36.6], p = 0.03 | +22.6 [−2.2, +39.3], p = 0.08 | +22.6 [−1.6, +39.0], p = 0.09 |
| 10% | +13.2 [+4.6, +25.3], p = 0.004 | +15.1 [+4.0, +24.6], p = 0.006 | +6.6 [−6.7, +20.7], p = 0.31 | +10.0 [−1.2, +24.8], p = 0.10 |
| 20% | +15.7 [+7.9, +22.6], p < 0.002 | +16.3 [+9.0, +24.1], p < 0.002 | +10.3 [+1.7, +19.5], p = 0.02 | +13.7 [+4.4, +22.7], p = 0.004 |
| 50% | +9.7 [+6.6, +13.1], p < 0.002 | +10.1 [+6.7, +13.1], p < 0.002 | +6.8 [+3.7, +10.4], p < 0.002 | +7.3 [+4.0, +10.9], p < 0.002 |
