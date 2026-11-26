# Cross-validation: full model vs molecule+disease (overall ROC-AUC / PR-AUC)

    uv run python analysis/cv_full_vs_md/run.py            # ~20 s, no training
    uv run python analysis/cv_full_vs_md/plot_results.py

Read-only over `analysis/unseen_drug_cv/oof_full.parquet`: out-of-fold scores from the repro training recipe
(`repro/src`: PCA/SVD-50 per group, served XGBoost) on all 14,134 rows, 10 repeats of 5-fold CV. Nothing is
trained and nothing in `repro/` is touched. Models: molecule+disease, full (+ target, pathway, ADMET), plus the
disease-only model and disease prior as references (unseen design only).

* **Unseen-drug CV** (`unseen_drug_grouped`): drug-grouped folds, so every held-out row's drug is unseen in training.
* **Random row-level CV** (`random_row`): ordinary random row folds, a natural mix. About 12% of held-out rows (mean over
  repeats; 10.5% are single-row drugs) belong to a drug with no row in training; the rest are drugs seen under other
  indications. It includes the (drug, ICD set) twin-row leakage described in `architecture_gap/README.md`, so treat it as
  an upper bound. (The OOF file's `_unseen` / `_seen` column suffixes are legacy names for these two designs.)
* **Subsets**: all rows, and mature rows (start year <= 2021), where the base rate is not a censoring artifact.
* **CIs**: drug-cluster bootstrap (1,000 resamples), one resample for all models, so full - molecule+disease is paired.
  ROC/PR use integer row weights over one score sort and match sklearn exactly (asserted, ties included).

## Headline: all 10 repeats pooled, one paired CI (`pooled.csv`)

Metric computed per repeat and averaged; one drug resample per bootstrap draw is shared by both models and all repeats,
so the CI on the difference is paired. Estimates [95% drug-cluster CI]; all rows (mature rows in `pooled.csv` agree).

| design | metric | molecule+disease | full | full − molecule+disease [95% CI] | excludes 0? |
|---|---|---|---|---|---|
| unseen-drug CV | ROC-AUC | 0.662 [0.647, 0.677] | 0.680 [0.665, 0.695] | **+0.018 [+0.009, +0.026]** | yes |
| unseen-drug CV | PR-AUC | 0.327 [0.307, 0.351] | 0.348 [0.325, 0.372] | **+0.021 [+0.011, +0.030]** | yes |
| random row CV | ROC-AUC | 0.767 [0.751, 0.780] | 0.774 [0.759, 0.787] | **+0.007 [+0.003, +0.012]** | yes |
| random row CV | PR-AUC | 0.483 [0.450, 0.515] | 0.484 [0.451, 0.516] | **+0.001 [−0.007, +0.009]** | **no** |

Mature rows (start year <= 2021): unseen-drug ROC +0.017 [+0.007, +0.026], PR +0.019 [+0.009, +0.029]; random-row ROC +0.007
[+0.002, +0.012], PR −0.001 [−0.008, +0.008] (spans 0).

The two designs are two CV splittings of the same 14,134 rows, not strata of one prediction set; each row has one
out-of-fold score under each. Random row-level CV is the natural full-dataset number; unseen-drug CV is the stricter
test on new molecules.

## Per-repeat view (`summary.csv`)

Median over 10 repeats, with the range in brackets (per-repeat CIs are wider than the pooled CI above):

| design | metric | molecule+disease | full | full − molecule+disease | CI excludes 0 (>0 / <0) |
|---|---|---|---|---|---|
| unseen-drug CV | ROC-AUC | 0.662 [0.651, 0.683] | 0.679 [0.668, 0.693] | +0.017 | 5/10, 0/10 |
| unseen-drug CV | PR-AUC | 0.327 [0.312, 0.355] | 0.350 [0.332, 0.363] | +0.020 | 7/10, 0/10 |
| random row CV | ROC-AUC | 0.767 [0.757, 0.774] | 0.775 [0.758, 0.785] | +0.010 | 6/10, 1/10 |
| random row CV | PR-AUC | 0.483 [0.472, 0.495] | 0.486 [0.467, 0.498] | +0.003 | 1/10, 1/10 |

Unseen-drug CV references: disease-only ROC 0.653 / PR 0.283, disease prior ROC 0.653 / PR 0.285. Base rate 0.175
(0.158 on mature rows). Mature rows give the same picture (unseen-drug ROC +0.015, PR +0.020; random-row ROC +0.009, PR +0.002).

## Reading

* In unseen-drug CV the full model beats molecule+disease by about +0.02 on both metrics, and the pooled CI excludes 0
  (per-repeat CIs exclude 0 in only 5-7 of 10). Molecule+disease sits at the
  disease prior on ROC (0.662 vs 0.653) and only modestly above it on PR (0.327 vs 0.285).
* In random row-level CV the full model's ROC edge is smaller (+0.007, CI excludes 0) and the PR difference is nil (CI spans 0).
* CIs are per repeat and wide (about ±0.02 ROC, ±0.03 PR); the median CI is reported. The 10 repeats reuse the same
  data, so they are not independent evidence.
* These are all-row CV numbers over 2009-2026 programs. They are not comparable to the temporal test numbers
  (ROC about 0.77 for both models).

## Disease prior and significance (`pooled_comparisons.csv`)

**Disease prior.** This is the training-fold approval rate of the identical ICD set (pseudocount 10).
* The OOF file stores it for unseen-drug CV only.
* `run.py` refits it on the random-row folds using labels only. Before that, it checks that the same code reproduces
  the stored unseen-drug prior exactly.
* Random-row prior: ROC 0.660 [0.647, 0.672], PR 0.291 [0.269, 0.314].

**Paired comparisons.** Each has a two-sided bootstrap p from the pooled draws: p = 2·min(P(Δ ≤ 0), P(Δ ≥ 0)),
resolved to about 0.002 and unadjusted.

| Design | Comparison | ROC Δ (p) | PR Δ (p) |
|---|---|---|---|
| Unseen-drug | full − molecule+disease | +0.018 (< 0.002) | +0.021 (< 0.002) |
| Unseen-drug | full − prior | +0.027 (0.004) | +0.063 (< 0.002) |
| Unseen-drug | molecule+disease − prior | +0.009 (0.28) | +0.043 (< 0.002) |
| Random-row | full − molecule+disease | +0.007 (< 0.002) | +0.001 (0.70) |
| Random-row | full − prior | +0.114 (< 0.002) | +0.194 (< 0.002) |
| Random-row | molecule+disease − prior | +0.107 (< 0.002) | +0.192 (< 0.002) |

**Figure.** The figure plots the pooled estimates. Brackets mark p < 0.05 / 0.01 / 0.001 with \* / \*\* / \*\*\*,
and n.s. otherwise.

Outputs: `pooled.csv` (headline), `pooled_comparisons.csv` (paired differences with p), `results.csv` (per repeat x
design x subset x model x metric), `summary.csv`.
