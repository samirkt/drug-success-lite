# Seen vs unseen drugs across architectures (XGBoost, random forest, logistic regression)

    uv run python analysis/architecture_gap/run.py            # 10 repeats x 5 folds, ~25 min on a laptop
    uv run python analysis/architecture_gap/run.py --smoke    # 1 repeat
    uv run python analysis/architecture_gap/plot.py           # figures + results_table_full.md

## Why
`analysis/unseen_drug_cv/` found that XGBoost does better at within-drug disease selection for seen drugs than for
unseen drugs. It also found that, for unseen drugs, XGBoost does not beat the disease approval-rate prior. This
analysis asks whether that holds for the other two architectures already registered in the repo. They are run on the
same features, folds and comparisons, with no tuning.

## Design (`run.py`)
* **Pool, folds, prior, eligibility:** exactly those of `unseen_drug_cv/run.py`, imported from it. That means:
  * 14,134 rows, 3,238 drugs, 711 mixed-outcome drugs;
  * `StratifiedGroupKFold(5)` by drug (unseen) and `StratifiedKFold(5)` by row (seen), seeds 0–9;
  * the smoothed ICD-set approval-rate prior (pseudocount 10), fit on the training fold only.
* **Reproduction:** per repeat, the XGBoost columns, the prior and the fold ids reproduce `unseen_drug_cv/oof_full.parquet`
  exactly (max abs diff 0, asserted).
* **Architectures:**
  * `xgb` is `repro/src/model.py`, the served recipe with early stopping on the carved validation slice.
  * `rf` and `logreg` are the registered wrappers in `dsm/model.py`, at their defaults. That is RF with 500 trees,
    `min_samples_leaf` 2 and `sqrt` features, and L2 logistic regression with C = 1 on standardised inputs.
  * All three get the same `FeaturePipeline` matrix (PCA-50 per group, fit on the inner training rows), the same
    training rows and the same `scale_pos_weight`. Only xgb uses the validation slice.
* **Feature sets:** md (molecule + disease) and full (+ target, pathway, ADMET). Each architecture also gets a
  disease-only model, and the disease prior is included as a model-free control.
* **Seen designs:**
  * **714 pool rows share their drug *and* exact ICD set with another row**, under a different disease name; 44 of
    those groups have mixed labels.
  * In the row-fold seen design, about 140 such twins per fold sit in training while their partner is held out. The
    model then trains on the held-out pair's exact feature vector.
  * So there are two seen conditions on the same folds:
    * `seen` is the original, kept for reproduction.
    * `seenp` (**primary**) drops from each training fold every row whose (drug, ICD set) appears among the held-out
      rows (125–161 rows per fold).
  * Unseen folds are unaffected, because twins share a drug.
  * Leakage asserts in every fold:
    * no drug crosses unseen folds;
    * no held-out row is in training;
    * no held-out (drug, ICD set) is in `seenp` training.
* **Metrics:**
  * within-drug AUROC, pooled (pair-weighted) and drug-macro;
  * paired drug-cluster bootstrap (`analysis/common.py`, 1,000 draws, one resample for all models);
  * per repeat (`results_full.csv`), then median, range and "CI excludes 0 in k/10" (`summary_full.csv`).
  * Score ties are ≤ 0.3% of comparisons for every model, except the prior at 1.9%.
* **Bases:** these are the same as in `unseen_drug_cv`.
  * `all`: every within-drug comparison (711 drugs, 28,705 comparisons). Unseen models and the prior only.
  * `paired`: comparisons whose two rows share a seen fold, about 496 drugs and 5,769 comparisons per repeat. Every
    model, seen and unseen, is scored on identical comparisons.
* **History:**
  * `n_hist` is the drug's rows in the `seenp` training fold. It is constant within drug × seen fold.
  * Paired-basis comparisons are binned at 0–2, 3–4, 5–9, 10–19 and 20+. The planned separate 0 bin had only 21
    drugs, so it was merged into 0–2.
  * A drug can fall in different bins in different seen folds, so the bin drug counts sum to more than 496. Bin
    comparison counts sum to the paired total (checked).
  * Also reported: a pair-weighted least-squares slope of the per-group gap on log(1 + n_hist), with a
    drug-cluster bootstrap CI (`strata_full.csv`). This is descriptive only.
* **Subset `mature`:** rows started ≤ 2021, with eligibility re-applied.

## Results (median over 10 repeats; brackets = median per-repeat 95% CI; k/10 = repeats whose CI excludes 0)

Full table with drug-macro columns: `results_table_full.md`. Figures: `fig_seen_unseen_full.png`, `fig_gap_full.png`,
`fig_history_full.png`.

**Seen (purged) vs unseen, paired comparisons (about 496 drugs / 5,769 comparisons)**

| | seen pooled | unseen pooled | gap pooled | gap drug-macro |
|---|---|---|---|---|
| XGBoost, md | 0.667 | 0.623 | **+0.043** [+0.006, +0.082]; > 0 in 7/10 | +0.015 [−0.019, +0.047]; 0/10 |
| Random forest, md | 0.676 | 0.637 | **+0.041** [−0.001, +0.088]; 4/10 | +0.018 [−0.014, +0.049]; 1/10 |
| Logistic regression, md | 0.578 | 0.572 | +0.005 [−0.013, +0.023]; 1/10 | +0.011 [−0.012, +0.035]; 2/10 |
| XGBoost, full | 0.685 | 0.640 | **+0.048** [+0.008, +0.087]; 8/10 | +0.017 [−0.014, +0.050]; 0/10 |
| Random forest, full | 0.670 | 0.631 | **+0.039** [−0.007, +0.093]; 4/10 | +0.007 [−0.027, +0.041]; 0/10 |
| Logistic regression, full | 0.592 | 0.584 | +0.008 [−0.010, +0.029]; 2/10 | +0.008 [−0.013, +0.030]; 1/10 |

The disease prior on these comparisons is 0.652.

**Effect of purging twins (original `seen` − `seenp`, pooled):**

| model | seen − seenp | original seen − unseen gap |
|---|---|---|
| XGBoost md | +0.030 (> 0 in 7/10) | +0.073, 10/10, as in `unseen_drug_cv` |
| XGBoost full | +0.023 | +0.070 |
| RF md | +0.017 | +0.059 |
| RF full | +0.021 | +0.062 |
| logreg md / full | ≈ 0 | — |

**Unseen drugs vs the disease prior, all comparisons (711 drugs / 28,705 comparisons). The prior is 0.651 pooled and
0.651 macro.**

| | unseen pooled | − prior, pooled | − prior, macro | − own disease-only, pooled |
|---|---|---|---|---|
| XGBoost, md | 0.622 | −0.027 [−0.058, +0.005]; < 0 in 2/10 | −0.007; 1/10 | −0.023; 1/10 |
| Random forest, md | 0.637 | −0.013 [−0.041, +0.013]; < 0 in 2/10 | −0.004; 0/10 | −0.006; 1/10 |
| Logistic regression, md | 0.574 | −0.078 [−0.115, −0.041]; < 0 in 10/10 | −0.081; 10/10 | +0.011; > 0 in 4/10 |
| XGBoost, full | 0.637 | −0.011 [−0.056, +0.030]; 0/10 | +0.004; 0/10 | −0.007; 0/10 |
| Random forest, full | 0.633 | −0.021 [−0.064, +0.024]; 0/10 | +0.006; 0/10 | −0.014; 0/10 |
| Logistic regression, full | 0.587 | −0.068 [−0.099, −0.037]; < 0 in 10/10 | −0.059; 10/10 | +0.023; > 0 in 2/10 |
| disease-only: XGBoost / RF / logreg | 0.644 / 0.647 / 0.561 | −0.007 / −0.003 / −0.086 (logreg < 0 in 10/10) | | |

No architecture or feature set has a CI above the prior in any repeat, pooled or macro.

**Mature rows (≤ 2021):**
* Unseen − prior:
  * xgb md −0.019;
  * xgb full 0.000;
  * rf md −0.006;
  * rf full −0.014;
  * logreg −0.070 / −0.055, < 0 in 10/10.
* Seenp − unseen:
  * xgb +0.034 / +0.035;
  * rf +0.035 / +0.032;
  * logreg +0.005 / +0.006.

**History (`fig_history_full.png`, `strata_full.csv`): seenp − unseen pooled gap by n_hist bin**

| n_hist (drugs / comparisons) | 0–2 (108 / 153) | 3–4 (87 / 175) | 5–9 (158 / 611) | 10–19 (129 / 1,119) | 20+ (77 / 3,691) |
|---|---|---|---|---|---|
| XGBoost md | +0.020 | −0.016 | +0.014 | +0.030 | **+0.054** [0.000, +0.117]; > 0 in 5/10 |
| RF md | −0.008 | +0.006 | −0.002 | +0.039 | +0.050; 2/10 |
| logreg md | +0.002 | +0.013 | +0.019 | −0.003 | +0.005 |
| XGBoost full | −0.003 | +0.013 | +0.023 | +0.029 | **+0.058** [+0.004, +0.113]; 5/10 |
| RF full | −0.014 | −0.015 | +0.001 | +0.003 | +0.068; 4/10 |
| logreg full | −0.005 | +0.000 | +0.006 | +0.015 | +0.007 |

Below 20 other indications, no bin's CI excludes 0 in more than 4/10 repeats. Per-bin CIs are about ±0.05–0.09.

Slope of gap on log(1 + n_hist):

| | slope | CI | CI > 0 |
|---|---|---|---|
| XGBoost md | +0.015 | [−0.023, +0.056] | 0/10 |
| XGBoost full | +0.015 | | 2/10 |
| RF md | +0.010 | | 1/10 |
| RF full | +0.028 | | 0/10 |
| logreg | ≈ 0 | | |

## Reading
* **The seen–unseen gap is not specific to XGBoost, but it is not universal either.**
  * Random forest shows a pooled gap of the same size (+0.04, md and full).
  * Logistic regression on the same features shows almost none (+0.005 / +0.008).
  * So among these architectures, the gap appears in the two tree ensembles and not in the linear model.
* **On unseen drugs, no architecture adds measurable value over the disease prior.**
  * XGBoost and RF sit at or slightly below the prior (−0.01 to −0.03 pooled, about 0 macro). Their CIs span 0 in most
    repeats and are never above it.
  * Logistic regression is clearly below the prior (−0.07 to −0.08, 10/10). Its own disease-only model is just as far
    below, so the deficit is in how it ranks diseases from the disease block, not in the molecule features. The
    molecule features add at most +0.01–0.02 over its own disease-only model.
  * The hypothesis's second half, limited value beyond disease priors for unseen drugs, holds for all three.
* **The size of the seen-drug advantage depends on twin rows.**
  * Without purging, XGBoost md's gap is +0.073, as reported in `unseen_drug_cv`. After removing the same-drug,
    same-ICD-set twins of held-out rows from training it is +0.043.
  * About 40% of the original gap therefore came from training rows that duplicate a held-out row's features. After
    purging, the gap is still positive in 7/10 repeats for XGBoost md and 8/10 for XGBoost full, and in 4/10 for RF.
  * The original seen-drug numbers in `unseen_drug_cv`, including the 0.697 that matched the temporal 0.713, include
    this overlap.
* **Pooled vs macro:** the drug-macro gap is about +0.01–0.02 for every model and never excludes 0 in more than 2/10
  repeats.
* **Drug history:**
  * For xgb and RF, the gap is concentrated in drugs with 20 or more other indications in training (+0.05 to +0.07).
    Those drugs carry about 64% of paired comparisons.
  * In the bins below that, the gap is within ±0.04 of 0 with wide CIs.
  * The log-linear slope is positive for every tree model but its CI includes 0 in most repeats.
  * This shows *where* the gap is, not why. It does not show that the models use drug history: drugs with many
    indications may differ from others in ways not measured here. Their many comparisons also make pooled estimates
    lean on them.

## Caveats
* Drug-disjoint cross-validation, not a prospective evaluation. CV mixes time periods: a held-out drug can be scored by
  a model trained on later programmes.
* The seen and unseen training folds differ in size and composition. Purging changes `seenp` training rows by about 1%
  per fold.
* About 10 drugs carry about a third of comparisons, so pooled numbers lean on them. Read pooled and macro together.
* The 10 repeats reuse the same data, so "k/10" counts are not independent evidence.
* RF and logistic regression use their registered defaults with no tuning, by design. A tuned or differently
  regularised linear model might behave differently; that is outside this study.
* `n_hist` bins are coarse, and per-bin CIs are wide. The history analysis is descriptive and not causal.

## Files
* `run.py`, `plot.py`: analysis and figures.
* `results_full.csv`: per repeat × subset × basis × metric, with CI, n_drugs and n_pairs.
* `summary_full.csv`: median and range across repeats, and k/10 counts for deltas.
* `strata_results_full.csv` and `strata_full.csv`: history bins and slope, per repeat and summarised.
* `results_table_full.md`; `fig_seen_unseen_full.png`, `fig_gap_full.png`, `fig_history_full.png`; `run_full.log`.
* `oof_full.parquet`: per-row OOF scores, git-ignored and regenerable.
