# Do the repro models add value over cheap historical approval rates?

    PYTHONDONTWRITEBYTECODE=1 uv run python analysis/baseline_incremental_value/run.py       # temporal, ~5 s
    PYTHONDONTWRITEBYTECODE=1 uv run python analysis/baseline_incremental_value/run_cv.py    # CV, ~95 s
    uv run python analysis/baseline_incremental_value/plot_results.py

No training. Temporal: released repro predictions (`repro/results/{full,molecule_disease}_predictions.parquet`, seed 0).
CV: the saved out-of-fold scores in `unseen_drug_cv/oof_full.parquet` (repro recipe, 10 repeats x 5 folds, all 14,134 rows).
Baselines (`core.py`) use training-period labels only, refit per fold in CV:

* **disease rate**: smoothed approval rate of training programs with the same sorted set of 3-character ICD categories,
  `(approved + M*g) / (n + M)`, g = training mean; no match -> g.
* **drug rate**: the same, keyed on the drug's other training programs; no history -> g (drug rate "unavailable").
* **combined**: logistic regression on logit(disease rate) and logit(drug rate), fit on out-of-fold training rates (inner 5-fold;
  grouped by drug in the drug-grouped design). **combined_add**: logit(disease) + logit(drug), no fitting. M = 1 primary
  (temporal also M = 0, 5, 10; CV also M = 10).

Metrics: ROC-AUC, PR-AUC (sklearn definitions, matched exactly), and approval enrichment in the top 10/20/50% of programs
(approval rate and lift over the base rate; ties at a cutoff included fractionally). CIs: drug-cluster bootstrap (1,000 resamples), one
resample shared by all scorers so model − baseline differences are paired. CV: per-repeat results plus a pooled estimate (metric
averaged over the 10 repeats, repeat = -1 in `results_cv.csv`). Variants: dedup (drop held-out programs whose drug AND exact ICD
set occur in training), drug_available / drug_unavailable.

Files: `results_temporal.csv`, `results_cv.csv` (long format: setting, design, variant, M, repeat, kind = level | delta, scorer, metric,
estimate, lo, hi).

## Temporal test (2,637 programs, 1,137 drugs, base rate 0.237; drug history available for 86.1%; 3.9% duplicate a training drug+ICD set)

| scorer | ROC-AUC | PR-AUC | top 10% rate (lift) | top 20% (lift) | top 50% (lift) |
|---|---|---|---|---|---|
| disease rate | 0.659 | 0.364 | 0.434 (1.83) | 0.411 (1.74) | 0.322 (1.36) |
| drug rate | 0.721 | 0.427 | 0.512 (2.16) | 0.454 (1.92) | 0.358 (1.51) |
| combined | 0.753 | 0.485 | 0.594 (2.51) | 0.507 (2.14) | 0.367 (1.55) |
| molecule+disease | 0.773 | 0.550 | 0.659 (2.78) | 0.553 (2.34) | 0.373 (1.58) |
| full | 0.771 | 0.559 | 0.670 (2.83) | 0.539 (2.28) | 0.374 (1.58) |

Paired difference, model − combined baseline [95% CI]:

| | ROC-AUC | PR-AUC | lift top 10% | lift top 20% | lift top 50% |
|---|---|---|---|---|---|
| full | +0.019 [−0.001, +0.038] | **+0.074 [+0.034, +0.107]** | **+0.32 [+0.02, +0.60]** | +0.14 [−0.05, +0.29] | +0.03 [−0.04, +0.10] |
| molecule+disease | +0.021 [−0.000, +0.040] | **+0.065 [+0.024, +0.102]** | **+0.27 [+0.05, +0.57]** | +0.19 [−0.02, +0.34] | +0.03 [−0.05, +0.10] |

Both models beat the disease rate (ΔROC +0.11, ΔPR +0.20) and the drug rate (ΔROC +0.05, ΔPR +0.13) with CIs excluding 0 on every
metric except top-50% enrichment against the drug rate: full +0.07 [+0.00, +0.15] (barely excludes 0), molecule+disease +0.07 [−0.01, +0.14] (includes 0). Full − molecule+disease: ROC −0.002 [−0.018, +0.014],
PR +0.009 [−0.015, +0.032]. Restricted to programs with drug history (2,270) and with duplicates removed (2,534) the picture is the same
(ΔPR vs combined +0.06 [+0.02, +0.10] and +0.06 [+0.02, +0.10] for full; ΔROC CI includes 0). The combined baseline's fitted
coefficients (M=1): disease 0.49, drug 0.61.

## Cross-validation, pooled over 10 repeats [95% CI], model − combined baseline

| design | model | ΔROC-AUC | ΔPR-AUC | Δlift top 10% | Δlift top 20% | Δlift top 50% |
|---|---|---|---|---|---|---|
| random row (14,134 rows; drug history for 87.6%) | full | +0.006 [−0.002, +0.015] | **+0.044 [+0.025, +0.064]** | **+0.31 [+0.18, +0.45]** | **+0.12 [+0.05, +0.19]** | +0.00 [−0.02, +0.03] |
| | molecule+disease | −0.001 [−0.010, +0.008] | **+0.042 [+0.021, +0.063]** | **+0.32 [+0.19, +0.46]** | +0.07 [−0.01, +0.14] | −0.02 [−0.05, +0.01] |
| random row, duplicates removed (13.5k rows) | full | +0.002 [−0.008, +0.013] | **+0.029 [+0.009, +0.052]** | **+0.21 [+0.07, +0.36]** | **+0.09 [+0.01, +0.18]** | −0.00 [−0.03, +0.03] |
| | molecule+disease | −0.007 [−0.017, +0.003] | **+0.023 [+0.002, +0.044]** | **+0.18 [+0.05, +0.33]** | +0.02 [−0.06, +0.10] | −0.03 [−0.06, −0.00] |
| drug grouped (drug unavailable; combined = disease) | full | **+0.024 [+0.005, +0.041]** | **+0.069 [+0.047, +0.090]** | **+0.50 [+0.32, +0.67]** | **+0.20 [+0.08, +0.32]** | +0.02 [−0.02, +0.07] |
| | molecule+disease | +0.006 [−0.011, +0.022] | **+0.048 [+0.026, +0.068]** | **+0.31 [+0.14, +0.47]** | +0.10 [−0.01, +0.20] | −0.01 [−0.05, +0.03] |

Levels, random-row CV (ROC / PR): disease 0.667 / 0.290, drug 0.730 / 0.376, combined 0.768 / 0.441, molecule+disease 0.767 / 0.483,
full 0.774 / 0.484. Drug-grouped CV: disease 0.657 / 0.280, molecule+disease 0.662 / 0.327, full 0.680 / 0.348.
The per-repeat counts of repeats with CI > 0 are in `results_cv.csv`; for example, full − combined PR is > 0 in 10/10 repeats and
ROC in 3/10 (random row).

## Reading

* The models clearly beat the disease-only and drug-only baselines (all designs, every discrimination metric).
* Against the combined drug + disease baseline, ROC-AUC is essentially equal in the temporal test and in random-row CV: the models'
  ranking advantage is not detectable on ROC-AUC. The incremental value shows up in PR-AUC (+0.03 to +0.07, CIs exclude 0 in every
  setting) and in enrichment at the top 10% (+0.2 to +0.3 lift; top-20% only for the full model, top-50% never).
* Full and molecule+disease are indistinguishable from each other in the temporal test and random-row CV; the full model is better in
  drug-grouped CV (ΔPR +0.021 [+0.011, +0.030]; ΔROC +0.018 [+0.009, +0.026]).
* Duplicate removal shrinks the PR and enrichment gains by about a third but does not remove them, unlike the base-rate top-1 selection
  result in `disease_base_rate_selection/REPRO_CLAIM.md` (that metric is per-drug indication choice, this one is program ranking).
* In drug-grouped CV the drug rate is unavailable by construction (drug-rate AUROC 0.48 is a fold-to-fold training-mean artifact), so the
  combined baseline is just the disease rate there; the comparison is therefore model vs disease rate.

## Caveats

* The temporal combined baseline is trained on the same pre-2020 rows the models use; the logistic combiner has only three parameters.
* Drug identity is by drug ID, not molecule. Same-molecule drugs under different IDs would make the drug rate stronger if merged.
* Random-row CV includes the twin-row leakage described in `architecture_gap/README.md` for the models; the dedup variant removes the
  held-out side. Rates are not refit after dedup.
* Many metrics and variants are reported; only CIs that exclude 0 across several settings should be read as evidence.
* The seed variability of the temporal models (retrains) was not run here, per the instruction to reuse existing predictions.
