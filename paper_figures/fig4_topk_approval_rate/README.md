# Approval rate among the top k diseases selected per drug

**Figure 4 = `topk_approval_rate_bars.{pdf,png}`** (bar chart, k = 1, 2, 3, 5). `plot.py` also writes the
line-plot variant `topk_approval_rate.{png,pdf}`, which is not the final figure. The archived copy is in
`../archive/topk_approval_rate/`.

If each method picks its k best-scored diseases for every drug, what share of the selected drug–disease pairs reached
FDA approval?

    uv run python paper_figures/fig4_topk_approval_rate/run.py    # results.csv, comparisons.csv (~1 min)
    uv run python paper_figures/fig4_topk_approval_rate/plot.py   # topk_approval_rate{,_bars}.png / .pdf

Inputs (no retraining): `analysis/txgnn_cv/oof_full.parquet` and `cache/`, and
`analysis/failures_before_approval/cv_full_scores.parquet` (from that folder's `cv_full.py`).

## Design
- **Cohort:** the "CV, drug held out" setting of `analysis/failures_before_approval/`. It uses `txgnn_cv` folds,
  design "drug": 10 folds × 5 repeats, with whole drugs held out from our models. The cohort is 512 drugs and 5,013
  drug–disease pairs (24.1% approved): every drug has at least one approved and one failed candidate, and every pair
  is one TxGNN can score. Candidate sets are identical for every method and every k.
- **Methods:**
  - **Our models:** molecule + disease, and the full model (which adds target, pathway and ADMET data).
  - **TxGNN:** the released checkpoint, weak mask (the scored pair's own graph edges are removed).
  - **Historical disease approval rate:** the training-fold approval rate of the same set of 3-character ICD codes,
    smoothed with M = 1 and refit within each fold (`cv_base_rate`).
  - **Random selection:** the exact expected value, not a simulation.
- **Rate(k)** = approvals among the selected pairs ÷ number of selected pairs, pooled over all 512 drugs. A drug with
  fewer than k candidates contributes all of them. Ties in a score are resolved by the expected value over tie orders,
  so row order cannot change a result. Each drug's hits are averaged over the 5 repeats.
- **CIs:** 95% drug-level bootstrap with 1,000 resamples (`analysis/common.py`). One resample serves every method, so
  differences and relative gains are paired. Each difference also gets a two-sided bootstrap p, unadjusted.
- **Checks in `run.py`:**
  - Each repeat has 512 drugs and 5,013 pairs.
  - The k = 1 rates reproduce the top-1 rates in `failures_before_approval/results.csv`.
  - At the longest list length, every method gives the overall approval rate.
  - Constant scores give the random result, and results don't depend on row order.

## Results (%; 95% CIs in `results.csv`)

| k | pairs | molecule + disease | full | TxGNN | historical rate | random |
|---|---|---|---|---|---|---|
| 1 | 512 | 50.9 | 50.9 | 45.0 | 46.6 | 31.8 |
| 2 | 1,024 | 44.5 | 46.2 | 42.0 | 42.3 | 31.8 |
| 3 | 1,490 | 40.6 | 41.2 | 39.2 | 39.1 | 31.3 |
| 4 | 1,893 | 37.2 | 37.7 | 36.4 | 36.2 | 30.5 |
| 5 | 2,236 | 34.6 | 35.2 | 34.7 | 34.5 | 29.8 |
| 10 | 3,346 | 29.6 | 29.9 | 29.9 | 29.9 | 27.6 |

**Relative improvement over TxGNN (`comparisons.csv`):**

| k | molecule + disease | p | full | p |
|---|---|---|---|---|
| 1 | **+13.1% [+1.9, +24.9]** | 0.02 | +13.0% [+2.3, +24.8] | 0.02 |
| 2 | +5.9% [−1.0, +13.5] | 0.10 | **+9.9% [+3.1, +17.2]** | 0.002 |
| 3 | +3.7% [−1.2, +8.7] | 0.16 | **+5.1% [+0.3, +10.3]** | 0.03 |
| 4 | +2.2% [−2.0, +6.2] | 0.28 | +3.8% [−0.3, +7.8] | 0.07 |
| 5 | −0.1% | 0.93 | +1.6% | 0.42 |
| 10 | −1.1% | 0.36 | 0.0% | 0.96 |

At k = 1 the absolute gain is +5.9 percentage points for both models: [+0.9, +10.3] for molecule + disease and [+1.1, +10.4] for the full model.

## Reading and caveats
- **Our models' lead is at small k.** It is significant at k = 1 for both models and up to k = 3 for the full model.
  From k = 5 on, every method is within about 1 point of the others, with TxGNN slightly ahead for k = 11–20.
- **The curves converge as k grows** because drugs run out of candidates (median 6 per drug; 166 of 512 have at
  least 10). Once a drug's list is exhausted, every method has selected the same diseases.
- **The comparison favors TxGNN:** our models never saw the held-out drug, while TxGNN keeps the drug in its graph
  and loses only the scored pair's own edges.
- **These rates are not general approval odds.** They apply only to drugs with both an approved and a failed
  candidate, and to diseases TxGNN can score.
- The figure shows k = 1–10; `results.csv` and `comparisons.csv` go to k = 20. Comparisons against the historical
  rate and random selection are also in `comparisons.csv`.

## Bar chart at k = 1, 2, 3, 5 (`topk_approval_rate_bars.{png,pdf}`)

Grouped bars with 95% CIs from `results.csv`. Random selection changes with k, so it is a dashed segment across each
group.

- **Brackets:** only the full model vs. TxGNN and vs. the historical rate. The molecule + disease ablation's
  comparisons are still in `comparisons.csv` and the table above, but are not drawn.
- **Stars:** from the unadjusted p in `comparisons.csv`. A bootstrap p of 0 is floored at 2 / 1,001 ≈ 0.002, the
  smallest value 1,000 resamples can resolve, so the strongest marker is `**`.
- **Footnote:** the figure carries only the star key. The methods are in the caption below.

**Draft caption (bar chart).** For each of 512 drugs, every method ranks the drug's candidate diseases and selects
the best 1, 2, 3 or 5. Bars show the share of selected drug–disease pairs that reached FDA approval, pooled over
drugs; the pair counts under each group are the number of pairs selected. Drugs are held out of our models' training
by drug-disjoint cross-validation (10 folds × 5 repeats, scores averaged over repeats). TxGNN uses its released
checkpoint with the scored pair's own graph edges removed (weak mask). The historical disease approval rate is each
disease's approval rate in the training folds (pseudocount M = 1). Dashed lines show the expected rate under random
selection. The cohort is drugs with at least one approved and one failed candidate among the 5,013 pairs TxGNN can
score, so rates exceed general approval odds. Error bars are 95% confidence intervals from a drug-level bootstrap
(1,000 resamples). Brackets compare the full model with TxGNN and with the historical rate using a two-sided paired
bootstrap test on the same resamples, unadjusted for multiple comparisons. When selecting one disease per drug, the
full model's approval rate is 13.0% higher than TxGNN's (relative; 95% CI 2.3–24.8%).

## Figure 4b: overall ranking performance (`run_ranking.py`, `plot_ranking.py`)

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/fig4_topk_approval_rate/run_ranking.py    # ranking_metrics.csv, ranking_comparisons.csv
    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/fig4_topk_approval_rate/plot_ranking.py   # fig4b_ranking_metrics.{svg,png}

- **Cohort, scores and methods:** the same as 4a, loaded with `run.load()`. That is 512 drugs and 5,013 pairs per
  repeat, over 5 repeats. Nothing is retrained.
- **Metrics:** each is computed within one drug's candidate list.
  - **ROC-AUC:** the share of (approved, failed) pairs ranked correctly.
  - **AP:** the mean precision at each approved candidate's rank.
  - **RR:** 1 / the rank of the first approved candidate.
- **Ties:** every metric is the exact expected value over random orderings of tied scores (closed forms are in the
  `run_ranking.py` docstring). Brute-force enumeration of all tie orders checks them.
- **Averaging:** per-drug values are averaged over the 5 repeats, then over the 512 drugs. MAP is the mean AP and
  MRR the mean RR.
- **Random ranking:** the expected value of each metric under a uniformly random order of the drug's candidates.
  Random AP is not the approval prevalence (0.318) on such short lists.
- **CIs:** 95% drug-cluster bootstrap with 1,000 resamples (`analysis/common.py`), shared by all methods. Paired
  differences with two-sided p, unadjusted, are in `ranking_comparisons.csv`. They are not drawn.
- **Check:** the mean AUC reproduces the macro within-drug AUC computed earlier.

| Method | ROC-AUC | MAP | MRR |
|---|---|---|---|
| Full model | 0.664 [0.642, 0.686] | 0.627 [0.602, 0.649] | 0.682 [0.657, 0.708] |
| Molecule + disease | 0.650 [0.627, 0.672] | 0.620 [0.598, 0.642] | 0.677 [0.652, 0.700] |
| TxGNN | 0.628 [0.597, 0.655] | 0.599 [0.572, 0.626] | 0.639 [0.608, 0.670] |
| Historical disease rate | 0.637 [0.610, 0.662] | 0.601 [0.574, 0.626] | 0.649 [0.620, 0.675] |
| Random ranking | 0.500 | 0.502 | 0.540 |

Full model compared with each baseline, as differences (p):

| Metric | vs TxGNN | vs historical disease rate |
|---|---|---|
| ROC-AUC | +0.037 (p = 0.02) | +0.028 (p = 0.06) |
| MAP | +0.027 (p = 0.04) | +0.025 (p = 0.03) |
| MRR | +0.043 (p = 0.004) | +0.033 (p = 0.008) |

These are averages over drugs. The pair-weighted within-drug AUROC in `analysis/failures_before_approval/` ranks
TxGNN first (0.677 vs 0.656). TxGNN does relatively better on drugs with many candidates.

**Draft caption (4b).** Within-drug ranking performance on the same 512 drugs as in (a). For each drug, each method
ranks the drug's candidate diseases. ROC-AUC, average precision and reciprocal rank of the first approved disease
are computed over that drug's candidates and averaged across cross-validation repeats and drugs. Tied scores are
resolved by the expected value over tie orders. Dashed lines mark the expected value under random ranking. Error
bars are 95% confidence intervals from a drug-level bootstrap (1,000 resamples).
