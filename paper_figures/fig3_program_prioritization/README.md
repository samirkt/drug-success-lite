# Figure 3: Improved program prioritization

**Claim 1.** Approval-focused prediction selects development programs that achieve FDA approval more effectively than
historical success rates.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/fig3_program_prioritization/plot.py           # figures (seconds)
    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/fig3_program_prioritization/run_selection.py  # only to rebuild data/ (~20 s)

| File | What |
|---|---|
| `fig3a.{pdf,png,svg}` | **Final Figure 3A**: program prioritization |
| `fig3a_2020_2021.{pdf,png,svg}` | **Alternative 3A** on the same 2020–2021 cohort as 3B (1,486 programs, re-ranked within the group). Same layout as 3A |
| `fig3b.{pdf,png,svg}` | **Calibration figure** (Brier score, mature 2020–2021 cohort). Reported separately from 3A, so it stands alone with its own full legend |

**Layout.** Each figure has a short cohort title ("Programs starting … (n = …; …% approved)"), a legend, and a
footnote with the error-bar definition and significance key. There are no panel letters.
- `fig3a` and `fig3a_2020_2021` are 7.0 × 5.0 in.
- `fig3b` is 4.4 × 5.4 in and stands alone: it is reported separately from 3A, so the two are not meant to be placed
  side by side. The text should say that calibration is evaluated on the mature 2020–2021 cohort only, because later
  start years have inflated approval rates (see "Why use it" below).

## Panels
- **A. Program prioritization.**
  - Cohort: all 2,637 temporally held-out programs (start ≥ 2020; 1,137 drugs, 624 approved, 23.7%).
  - Bars: FDA approval rate among the top 5/10/20/50% of programs ranked by each method.
  - Methods: Full model, Molecule + disease, historical drug rate and historical disease rate.
  - Dashed line: random selection (the overall rate).
  - Inputs: `data/curves.csv` and `data/comparisons.csv`.
- **B. Probability estimation accuracy.**
  - Cohort: the 1,486 mature programs that started in 2020–2021 (798 drugs, 210 approved, 14.1%).
  - Bars: Brier scores of the Platt-calibrated models and the historical rates. Lower is better.
  - Dashed line: a constant prediction equal to the training approval rate.
  - Inputs: `analysis/brier_comparison/{results,comparisons}.csv`, with `window == "2020-2021"` and `cohort == "all"`. See that folder's README for the calibration method.
- TxGNN and the combined historical rate are not in Fig 3.
  - The combined rate is in the supplementary figures.
  - TxGNN comparisons remain in the CSVs and in `../archive/`.

## Statistics
- **Error bars:** 95% percentile intervals from a drug-cluster bootstrap. Panel A uses 1,000 resamples (seed 0). Panel B uses 100,000 resamples (seed 0). Every method uses the same resamples, so the comparisons are paired.
- **Brackets:** in Fig 3, the full model vs the drug rate and vs the disease rate (2 per group in A, 2 in B). The molecule + disease comparisons are not drawn; they are in the CSVs and in the supplementary figures, which bracket both models. Each uses a two-sided paired bootstrap p, **unadjusted** for multiple comparisons.
  - Panel A: a p of 0 cannot be resolved by 1,000 resamples, so p is floored at 2/1,001 ≈ 0.002. The strongest marker in A is therefore `**`.
  - Panel B: p uses the +1 correction, 2 × (1 + count) / (resamples + 1).
- Markers: * p < 0.05, ** p < 0.01, *** p < 0.001, n.s. not significant.

## Key numbers
Panel A, approval rate [95% CI]:

| Method | Top 5% | Top 10% | Top 20% | Top 50% |
|---|---|---|---|---|
| Full model | 80.3% [71.4, 88.1] | 67.0% [58.6, 74.4] | 53.9% [48.9, 59.4] | 37.4% [34.0, 40.9] |
| Molecule + disease | 73.5% [63.8, 84.8] | 65.9% [58.8, 73.7] | 55.3% [49.7, 60.2] | 37.3% [33.7, 40.9] |
| Historical drug rate | 57.8% [48.4, 67.2] | 51.2% [43.1, 59.6] | 45.4% [39.7, 50.9] | 35.8% [32.0, 39.2] |
| Historical disease rate | 45.8% [36.1, 52.9] | 43.4% [37.2, 49.7] | 41.1% [36.0, 46.0] | 32.2% [28.7, 35.5] |
| (supp.) Historical combined rate | 65.9% [56.2, 74.7] | 59.4% [51.8, 66.2] | 50.7% [45.9, 56.5] | 36.7% [33.2, 40.5] |
| Random selection | 23.7% | 23.7% | 23.7% | 23.7% |

- At 10%, the full model is ahead of the drug rate by +15.8 pp [+8.5, +22.0] (+30.9% relative) and of the disease rate by +23.6 pp [+15.6, +30.2] (+54.5% relative). Both p < 0.002.
- Every full-model comparison at 5, 10 and 20% is significant (M+D too, though it is not drawn).
- At 50%, the full model is significant vs the disease rate but not vs the drug rate (p = 0.05; M+D p = 0.07).

Panel B, Brier score (2020–2021):

| Method | Brier [95% CI] |
|---|---|
| Full model | 0.101 [0.089, 0.115] |
| Molecule + disease | 0.099 [0.087, 0.112] |
| Historical drug rate | 0.117 [0.104, 0.131] |
| Historical disease rate | 0.117 [0.103, 0.132] |
| Constant probability | 0.122 |

- Full − drug rate: −0.0161 [−0.0234, −0.0090].
- Full − disease rate: −0.0158 [−0.0227, −0.0090].
- M+D − drug rate: −0.0183. M+D − disease rate: −0.0179.
- All four have p < 0.001. Only the full-model comparisons are drawn in Fig 3.

## Draft captions
**Figure 3. Improved program prioritization.** FDA approval rate among the top 5, 10, 20 and 50% of 2,637 temporally
held-out development programs (start ≥ 2020), ranked by each method. Historical drug and disease approval rates use
only programs that started in 2019 or earlier (pseudocount M = 1). The dashed line marks random selection (23.7%).
Error bars are 95% drug-cluster bootstrap confidence intervals (1,000 resamples). Brackets compare the full model with
each historical rate using a two-sided paired bootstrap test, unadjusted (* p < 0.05, ** p < 0.01, *** p < 0.001;
n.s., not significant).

**Calibration figure (`fig3b`; number to be assigned).** Brier scores of the calibrated models and the historical
rates on the 1,486 mature programs that started in 2020–2021; lower is better. Calibration is evaluated on this mature
cohort only, because programs from later start years mostly enter the data once approved, which inflates their
approval rate. The dashed line marks a constant prediction for every program, equal to the training approval rate
(16.0%). Error bars are 95% drug-cluster bootstrap confidence intervals (100,000 resamples). Brackets compare the full
model with each historical rate using a two-sided paired bootstrap test, unadjusted (*** p < 0.001).

**Supplementary caption, selection with combined rate.** As in Fig 3A, with the historical combined rate added. The combined rate is a logistic regression on the drug and disease rates, fitted on out-of-fold training rates.
- Both models beat it at 10% selected: full model +7.6 pp (p = 0.03), M+D +6.5 pp (p = 0.02).
- The full model also beats it at 5% (p = 0.004).
- At 20% and 50% neither model differs significantly from it.

**Supplementary caption, Brier with combined rate.** Brier scores including the combined rate.
- (a) Mature 2020–2021 cohort: both models beat the combined rate (full p = 0.035, M+D p = 0.001).
- (b) All 2,637 held-out programs: both models beat the drug and disease rates (p < 0.001), but not the combined rate (full p = 0.31, M+D p = 0.13).
- Later start years have inflated approval rates because unresolved programs are excluded. The full-holdout Brier is therefore shown only as a supplement.

## Selection analysis details (`run_selection.py`)
- **Inputs, with no training:** scores and baselines from `analysis/baseline_incremental_value/` (`run.load`, `core.baselines`, `core.prep`). The models are the released repro full and molecule + disease models.
- **Historical rates:** training programs only (start ≤ 2019), pseudocount M = 1.
  - Disease rate: keyed on the program's set of 3-character ICD codes.
  - Drug rate: the drug's other training programs.
  - Combined rate: a logistic regression on both.
- **Method:** rank programs by each score and take the top X% for X = 1..100. Programs tied at the cutoff count fractionally.
- **Checks `run_selection.py` makes:**
  - The cohort sizes are as expected.
  - Levels, CIs and gaps at 10/20/50% match `results_temporal.csv` or a separate `core.bootstrap` run.
  - Every curve meets the overall rate at 100%.
- **Outputs in `data/`:**
  - `curves.csv` and `comparisons.csv`: all programs.
  - `*_2020_2021`: programs re-ranked within the 2020–2021 starts.
  - `*_txgnn*`: programs TxGNN can score, with TxGNN as an extra baseline. Not used in the final figures.
  - `improvement_at_10*.csv`: relative improvement over the strongest baseline at 10%.
- **History:** the earlier selection-curve and TxGNN bar drafts, and their full README, are in `../archive/selection_curve/`.

## Alternative 3A: 2020–2021 cohort (`fig3a_2020_2021`)
The same figure as 3A, on the 1,486 programs that started in 2020–2021 (798 drugs, 210 approved, 14.1%). This is
the Panel B cohort. Programs are ranked again within this group, so Top 10% is about 149 programs. The inputs are
`data/curves_2020_2021.csv` and `data/comparisons_2020_2021.csv`, and the bracket rules are the same as in 3A.

| Top | Full model | Historical drug rate | Historical disease rate | Full vs drug | Full vs disease |
|---|---|---|---|---|---|
| 5% | 61.0% | 45.3% | 28.1% | p = 0.06 (n.s.) | p < 0.002 |
| 10% | 49.1% | 35.3% | 31.6% | p = 0.01 | p = 0.002 |
| 20% | 36.4% | 28.4% | 28.8% | p = 0.01 | p = 0.004 |
| 50% | 24.2% | 21.5% | 20.8% | p = 0.008 | p = 0.008 |

Random selection is 14.1%. The figure shows p values floored at 2/1,001 ≈ 0.002, the same rule as 3A.

**Why use it:** in this version, A and B describe the same programs. It also avoids the inflated approval rates of
later start years: newer programs are mostly in the data only if approved.
**Cost:** the sample is smaller and the CIs are wider. Full vs drug rate at Top 5% is not significant here.

## Figure 3b/3c: ROC and precision–recall (`plot_roc_pr.py`)

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/fig3_program_prioritization/plot_roc_pr.py   # ~20 s

- Files: `fig3b_roc.{svg,png}` and `fig3c_pr.{svg,png}` (PNG 300 dpi, 3.6 × 3.6 in axes, legend below). They are named
  `_roc` / `_pr` so they do not overwrite the existing `fig3b` calibration figure.
- Cohort and scores: the Panel A cohort (2,637 programs), loaded with `run_selection.load_scores()`. Nothing is retrained.
- Curves are pooled over all programs (sklearn `roc_curve`, `precision_recall_curve`). Tied scores give diagonal ROC
  segments and one PR step per tied group, so row order has no effect.
- Dashed lines: the diagonal (ROC) and the approval prevalence, 23.7% (PR).
- The full-model AUC and AP match `analysis/baseline_incremental_value/results_temporal.csv` exactly.

| Method | ROC AUC | Average precision |
|---|---|---|
| Full model | 0.771 | 0.559 |
| Molecule + disease | 0.773 | 0.550 |
| Historical drug rate | 0.721 | 0.427 |
| Historical disease rate | 0.659 | 0.364 |
| Random | 0.500 | 0.237 |
