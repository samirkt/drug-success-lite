# Do the repro models beat the historical disease approval rate? (Claim 2 check)

    PYTHONDONTWRITEBYTECODE=1 uv run python analysis/disease_base_rate_selection/repro_claim.py     # ~1 min
    DSM_RUNS=runs_repro uv run python analysis/disease_base_rate_selection/run.py                    # also buckets/unseen*.py

Repro models only (`repro/src`, released recipe). Temporal test: train+validation (<= 2019) -> 2,637 programs (>= 2020), 212 eligible
drugs. Base rate (BR) = smoothed approval rate of training programs with the same sorted set of 3-character ICD categories
(pseudocount M). Top-1 = tie-averaged hit rate; within-drug AUROC pooled, ties 1/2. CIs: paired drug-cluster bootstrap (1,000).
Seed-0 refits reproduce the released predictions exactly (max |diff| 0). Raw output: `repro_claim_all.csv` (per seed/variant),
`repro_claim_summary.csv` (across seeds).

## Temporal test, released models (seed 0), all 212 drugs

| | full | molecule+disease | BR (M=1) | random |
|---|---|---|---|---|
| top-1 | 0.611 [0.545, 0.675] | 0.597 [0.528, 0.660] | 0.564 [0.503, 0.634] | 0.407 |
| within-drug AUROC | 0.709 [0.656, 0.754] | 0.711 [0.658, 0.766] | 0.662 [0.622, 0.708] | 0.5 |

Paired improvement over BR (M = 0 / 1 / 5 / 10):

| | full − BR | molecule+disease − BR |
|---|---|---|
| top-1 | +0.034 [−0.041, +0.102] / **+0.046 [−0.028, +0.114]** / +0.046 / +0.051 | +0.020 [−0.061, +0.090] / **+0.032 [−0.051, +0.108]** / +0.032 / +0.037 |
| within-drug AUROC | +0.049 [−0.011, +0.103] / **+0.047 [−0.015, +0.103]** / +0.057 / +0.066 [−0.001, +0.128] | +0.051 [−0.008, +0.107] / **+0.049 [−0.008, +0.106]** / +0.059 [+0.001, +0.116] / +0.069 [+0.006, +0.129] |

Full − molecule+disease: top-1 +0.014 [−0.042, +0.071], AUROC −0.003 [−0.034, +0.028].
Every CI for the top-1 improvement includes 0; the AUROC CIs exclude 0 only for molecule+disease at M = 5, 10.

## Variability across training seeds (both models refit with seeds 0-9)

| | mean ± SD [min, max] over 10 seeds | seeds with paired CI > 0 |
|---|---|---|
| top-1 full | 0.606 ± 0.014 [0.583, 0.625] | |
| top-1 molecule+disease | 0.603 ± 0.014 [0.585, 0.627] | |
| full − BR (M=1), top-1 | +0.042 ± 0.014 [+0.018, +0.061]; mean CI [−0.033, +0.112] | 0/10 |
| molecule+disease − BR (M=1), top-1 | +0.038 ± 0.014 [+0.020, +0.063]; mean CI [−0.040, +0.111] | 0/10 |
| full − BR (M=1), AUROC | +0.047 ± 0.016 [+0.019, +0.073]; mean CI [−0.021, +0.110] | 2/10 |
| molecule+disease − BR (M=1), AUROC | +0.037 ± 0.013 [+0.021, +0.059]; mean CI [−0.027, +0.100] | 0/10 |

The sign is stable across seeds (point improvement > 0 in every seed for top-1 and AUROC at M=1), but the size varies by about
±0.014-0.016 (SD) and no seed gives a top-1 CI excluding 0.

## After removing duplicate drug-ICD combinations

103 of 2,637 test programs (3.9%) share their drug and exact ICD set with a train+validation program; they are dropped
(models and BR unchanged; 198 drugs remain). Seed 0:

| | full | molecule+disease | BR (M=1) |
|---|---|---|---|
| top-1 | 0.566 [0.495, 0.631] | 0.566 [0.495, 0.631] | 0.577 [0.510, 0.642] |
| within-drug AUROC | 0.682 [0.629, 0.727] | 0.686 [0.633, 0.735] | 0.656 [0.613, 0.706] |
| improvement over BR (M=1), top-1 | **−0.011 [−0.088, +0.064]** | **−0.011 [−0.091, +0.067]** | |
| improvement over BR (M=1), AUROC | +0.026 [−0.037, +0.082] | +0.030 [−0.032, +0.091] | |

Across seeds the top-1 improvement is −0.017 ± 0.015 (full) and −0.012 ± 0.016 (molecule+disease), i.e. at or below zero. The
top-1 advantage over BR on the full test set comes from the duplicated drug-ICD programs.

## Seen vs unseen drugs (drug ID in train+validation or not)

| | drugs | full − BR (M=1) top-1 | molecule+disease − BR (M=1) top-1 | full − BR AUROC | molecule+disease − BR AUROC |
|---|---|---|---|---|---|
| seen | 204 | +0.033 [−0.037, +0.107] | +0.038 [−0.038, +0.119] | +0.042 [−0.021, +0.100] | +0.053 [−0.005, +0.109] |
| unseen | 8 | +0.375 [+0.125, +0.750] | −0.125 [−0.500, +0.250] | +0.237 [+0.105, +0.583] | −0.132 [−0.294, +0.200] |

The unseen-drug temporal group has only 8 drugs, so it cannot support a claim. For a larger unseen sample, drug-grouped CV
(every held-out drug unseen; 711 drugs) is below.

## Drug-grouped CV (711 drugs, repro recipe, 10 repeats; all repeats averaged, paired CI)

| | full | molecule+disease | BR (M=1) |
|---|---|---|---|
| top-1 | 0.521 | 0.499 | 0.489 |
| within-drug AUROC | 0.640 | 0.623 | 0.650 |

| improvement over BR (M = 0 / 1 / 5 / 10) | full | molecule+disease |
|---|---|---|
| top-1 | **+0.039 [+0.009, +0.069]** / **+0.033 [+0.004, +0.063]** / +0.025 [−0.005, +0.055] / +0.028 [−0.002, +0.057] | +0.017 / +0.011 [−0.015, +0.039] / +0.003 / +0.006 (all CIs include 0) |
| within-drug AUROC | −0.006 / −0.010 [−0.049, +0.030] / −0.012 / −0.010 | −0.022 / −0.027 [−0.057, +0.005] / −0.029 / −0.027 |

Across the 10 CV repeats the full model's top-1 improvement at M=1 is +0.033 ± 0.015 [+0.006, +0.051], CI > 0 in 3/10 repeats;
molecule+disease +0.011 ± 0.020, CI > 0 in 1/10. Within-drug AUROC is at or below the base rate for both models.
No duplicate drug-ICD pairs cross folds (asserted: a drug's rows share a fold).

## Reading

* Temporal test: the point estimates favour the models over BR by +3 to +5 pp top-1 and +0.04 to +0.05 AUROC, but no top-1 CI
  excludes 0 and the AUROC CIs mostly include 0. The gap is not robust across seeds in significance terms and disappears
  (top-1 ≈ −1 pp) once duplicate drug-ICD programs are removed from the test set.
* CV (unseen drugs): the full model has a small, borderline top-1 edge (+3 pp, CI excludes 0 at M = 0, 1 only); molecule+disease has
  none; neither beats BR on within-drug AUROC.
* Full vs molecule+disease are indistinguishable on this metric in the temporal test.
* On this evidence Claim 2 (models choose better indications than the historical disease approval rate) is small and
  statistically inconclusive for molecule+disease and, at most, borderline for the full model in CV. It does not look strong
  enough to serve as a main claim without qualification.

Caveat: dedup removes duplicates from the test set only (models still trained on them); a train-side purge would need a refit.
Seen/unseen is by drug ID; purely-unseen-molecule results are in `results_unseen.csv` (CV: full − BR +2.3 [−1.3, +5.7]).
