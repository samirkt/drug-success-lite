# Within-drug disease selection on unseen drugs (drug-grouped CV)

    uv run python analysis/unseen_drug_cv/run.py            # 10 repeats x 5 folds, ~10 min on a laptop
    uv run python analysis/unseen_drug_cv/run.py --smoke    # 1 repeat

## Why
The headline within-drug AUROC (0.713, 208 drugs, temporal test set) is in effect a **seen-drug** number:
* 201 of the 208 eligible drugs also have indications in training.
* Of the 244 test drugs that never appear in training, only 7 have both an approved and a failed indication
  (13 comparisons).
* Our model scores 0.615 on those 7, with a 95% CI of [0.125, 0.913], which is uninformative.

Most unseen test drugs (205 of 244) have a single indication. This analysis asks the same question with enough
drugs to answer it.

## Design (`run.py`)
* **Pool:** all 14,134 rows (`repro/data` train + validation + test), 3,238 drugs. 711 of them have both
  outcomes (8,083 rows).
* **Models:** the served molecule+disease recipe, and the full model (molecule, disease, target, pathway, ADMET).
  Both are trained with `repro/src/train.fit_model`.
  * Fitting each on the repro train/validation split reproduces `repro/models/molecule_disease.pkl` and
    `repro/models/full.pkl` exactly; this is asserted on every run.
  * Inside each training fold, early-stopping validation rows are carved as in production
    (`data.carve_validation`).
  * Scores are raw; calibration is monotone, so it can't change a within-drug ranking.
* **Unseen (primary):** 5-fold `StratifiedGroupKFold` by drug, so every row of a drug is held out together. Folds
  are stratified on whether the drug has mixed outcomes. There are 10 repeats, with seeds 0–9.
* **Seen control:** the same recipe with 5-fold `StratifiedKFold` over rows, so a drug's other indications are
  usually in training, as in the temporal test.
* **Baselines,** refit on each training fold:
  * disease-only model (same recipe, `('disease',)`);
  * disease prior: the smoothed approval rate of the ICD set, pseudocount 10, as in `txgnn_comparison`.
  * Molecule-only is 0.5 by construction.
* **Metric:** within-drug AUROC over drugs with ≥ 1 approved and ≥ 1 failed row. Paired drug-cluster bootstrap
  (`common.py`, n_boot = 1000). Reported per repeat (`results_full.csv`) and summarized across repeats
  (`summary_full.csv`).
  * **pooled** = pair-weighted.
  * **macro** = each drug weighted equally. Ten drugs carry 33% of all comparisons, so pooled numbers lean on
    them.
* **Two comparison bases:**
  * `all`: every within-drug comparison (711 drugs, 28,705 comparisons). Unseen models and prior only.
  * `paired`: only comparisons whose two rows were held out in the same seen fold, so each comparison is scored
    by a single fitted model in both designs. This gives a paired seen-vs-unseen contrast on identical
    comparisons (about 490 drugs and 5,700 comparisons per repeat). Without this restriction, the seen control
    mixes score scales across fold models (drug-macro 0.548, an artifact).
* **Subset `mature`:** rows that started ≤ 2021 (`repro` `MATURITY_CUT_YEAR`), with eligibility re-applied.

## Results (`summary_full.csv`; median over 10 repeats, with the range in brackets)

**Unseen drugs, all comparisons (711 drugs / 28,705 comparisons)**

| | pooled AUROC | drug-macro AUROC |
|---|---|---|
| ours (molecule+disease), unseen | **0.622** [0.607, 0.641] | 0.642 [0.620, 0.664] |
| disease-only model | 0.644 [0.637, 0.655] | 0.640 [0.634, 0.648] |
| disease prior | 0.651 [0.643, 0.660] | 0.651 [0.644, 0.656] |
| ours − disease-only | −0.023 [−0.034, −0.005]; CI < 0 in 1/10 | +0.001 [−0.020, +0.016]; 0/10 |
| ours − prior | −0.027 [−0.044, −0.016]; CI < 0 in 2/10 | −0.007 [−0.031, +0.014]; CI < 0 in 1/10 |

Typical per-repeat 95% CI for ours: ±0.03.

**Seen vs unseen, paired comparisons (about 490 drugs / 5,700 comparisons per repeat)**

| | pooled AUROC | drug-macro AUROC |
|---|---|---|
| ours, seen drugs | **0.697** [0.688, 0.704] | 0.677 [0.670, 0.693] |
| ours, unseen drugs | 0.623 [0.613, 0.638] | 0.645 [0.619, 0.662] |
| seen − unseen | **+0.073** [+0.058, +0.086]; CI > 0 in **10/10** | +0.030 [+0.018, +0.060]; CI > 0 in 3/10 |

Restricting to mature rows (≤ 2021) changes little:
* unseen 0.620 vs prior 0.644;
* seen − unseen +0.063, CI > 0 in 10/10.

## Full model (molecule + disease + target + pathway + ADMET)

Same folds and comparisons as above (median over 10 repeats, with the range in brackets):

| | pooled AUROC | drug-macro AUROC |
|---|---|---|
| full, unseen (all comparisons, 711 drugs) | **0.637** [0.628, 0.657] | 0.653 [0.643, 0.668] |
| full − prior, unseen | −0.011 [−0.023, +0.004]; CI excludes 0 in 0/10 | +0.004 [−0.011, +0.019]; 0/10 |
| full − disease-only, unseen | −0.007 [−0.018, +0.008]; 0/10 | +0.012 [+0.007, +0.021]; 0/10 |
| full − molecule+disease, unseen | +0.018 [−0.005, +0.028]; CI > 0 in 2/10 | +0.010 [−0.002, +0.035]; 1/10 |
| full, seen (paired comparisons) | **0.708** [0.698, 0.726] | 0.701 [0.668, 0.712] |
| full, seen − unseen (paired) | **+0.070** [+0.050, +0.087]; CI > 0 in **10/10** | +0.036 [+0.015, +0.058]; 6/10 |
| full − molecule+disease, seen (paired) | +0.010 [+0.004, +0.022]; CI > 0 in 3/10 | +0.016 [−0.008, +0.031]; 2/10 |

The typical per-repeat 95% CI for full, unseen is [0.603, 0.672]. Restricting to mature rows (≤ 2021): full,
unseen 0.639 vs prior 0.644; seen − unseen +0.061, CI > 0 in 8/10.

* The full model moves unseen-drug selection up to the prior (0.637 vs 0.651 pooled, 0.653 vs 0.651 macro), but
  not above it. Target, pathway and ADMET features recover the small deficit of molecule+disease (+0.018), and
  that gain is not significant in most repeats.
* Its seen-vs-unseen gap is the same as molecule+disease (+0.070). Adding drug biology does not close it.

## Reading
* **On unseen drugs, neither model's disease selection beats the disease prior.** The full model reaches it; the
  numbers below are for molecule+disease.
  * Pooled, it is slightly *below* the prior (−0.027) and below the disease-only model (−0.023), though most
    per-repeat CIs span 0.
  * Drug-macro, all three are about 0.64–0.65.
  * The molecule features add no detectable within-drug signal for a drug the model has not seen.
* **The seen-drug number does reproduce in CV:** 0.697 here vs 0.713 in the temporal test.
  * The paired seen − unseen gap is +0.07 pooled, with a CI excluding 0 in every repeat.
  * So the headline within-drug AUROC depends on the drug having other indications in training. The likely
    mechanism is that the model learns a drug's history (which areas it succeeded or failed in). This analysis
    does not test that mechanism directly.
* Drug-macro, the gap shrinks (+0.030, CI excluding 0 in 3/10). Much of the pooled gap comes from drugs with
  many indications, where seen-drug history is most informative.
* **Caveats:**
  * CV mixes time periods: a held-out drug can be scored by a model trained on later programs. This is not the
    temporal split of the paper.
  * The seen control's training folds are a different size and composition from the temporal training set.
  * Drugs with mixed outcomes and many indications are not representative of all drugs.
