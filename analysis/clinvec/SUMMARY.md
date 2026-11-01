# ClinVec vs. current disease features: summary

**Verdict: ClinVec does not improve prediction.** On the test rows it can represent, it is statistically
indistinguishable from the current ICD representation; on the full cohort it is worse.

## Mapping coverage (exact match, no fallback)
| | |
|---|---|
| ClinVec ICD-10-CM codes / embedding dim | 34,842 / **128** |
| Our unique ICD-10 codes matched | 4,195 / 6,658 (**63.0%**) |
| Unique diseases (code sets) with >=1 matched code | 80.9% (fully matched: 44.7%) |
| Drug-disease pairs with >=1 matched code | **86.3%** all; 87.9% train; **79.1% test** (2,086 / 2,637) |
| Pairs with *all* codes matched | 35.7% |

Unmatched codes are mostly newer or very specific ICD-10-CM codes (e.g. E10A2, U07.1, Z28.310; no 7-character codes match);
list in `unmatched_codes.csv`. Uncovered test rows have a much lower approval rate (12.5% vs 26.6%), so the covered subset is not
a random sample.

## PCA-50
Original dim 128; PCA-50 explained variance **99.997%**. The ClinVec ICD space is nearly low-rank (10 components already
give 99.99%), so the reduction loses essentially nothing.

## Test results (mean of 5 seeds; baseline refit in the same run; seed-to-seed SD about 0.01-0.03)
| Population | Metric | Baseline | ClinVec | Delta (mean) |
|---|---|---|---|---|
| **Covered subset** (2,086 rows, 179 eligible drugs), train on all rows + missing flag | ROC-AUC | 0.753 | 0.744 | -0.009 |
| | PR-AUC | 0.548 | 0.543 | -0.004 |
| | within-drug AUROC | 0.674 | 0.660 | -0.014 |
| | top-1 | 0.594 | 0.594 | 0.000 |
| Covered subset, train on covered rows only | ROC / PR | 0.753 / 0.548 | 0.742 / 0.556 | -0.011 / +0.009 |
| | within-drug AUROC / top-1 | 0.674 / 0.594 | 0.657 / 0.607 | -0.017 / +0.012 |
| **Full cohort** (2,637 rows, 212 eligible drugs), missing-feature strategy | ROC-AUC | 0.759 | 0.715 | **-0.044** |
| | PR-AUC | 0.526 | 0.469 | **-0.057** |
| | within-drug AUROC | 0.701 | 0.636 | **-0.065** |
| | top-1 | 0.610 | 0.524 | **-0.087** |

Confidence intervals (paired: row bootstrap for overall metrics, drug-cluster bootstrap for within-drug/top-1; 1000 resamples, 95%),
per seed in `results_all_seeds.csv`:
- Covered subset: every delta's CI spans 0 in nearly every seed (e.g. seed 0 ROC delta -0.000 [-0.016, +0.017]; top-1 delta +0.011 [-0.067, +0.089]).
  A couple of seeds show a significant ROC loss (seed 1: -0.033 [-0.053, -0.013]); none show a significant gain.
- Full cohort: ROC delta CI excludes 0 (negative) in all 5 seeds; top-1 delta CI excludes 0 in 3 of 5.

Against the stored `runs/abl_md` predictions (seed 0 only, `results_abl_md_s0.csv`): covered-subset ROC +0.003 [-0.013, +0.021],
PR +0.025 [-0.001, +0.053], top-1 +0.061 [-0.022, +0.145]; full cohort ROC -0.024 [-0.041, -0.005]. That stored baseline scores
lower than the refit one, which is why it looks slightly better for ClinVec. Treat the refit, multi-seed comparison as the headline.

## Caveats
- The full-cohort loss mostly reflects the 21% of test pairs with no embedding (the baseline's hierarchy tokens still use
  their codes); ClinVec adds nothing where it applies and loses where it can't.
- The covered subset is selected on ClinVec coverage, and the same rows are used for both models, so this comparison is fair but
  not representative of the whole cohort.
- Single temporal split; 5 seeds capture model randomness only, not split variance.

## Temporal leakage
The ClinVec release used (Harvard Dataverse v4, released 2025-05-12) postdates our 2019 train/test cutoff by years. ClinGraph
integrates eight vocabularies (ICD-9/10-CM, SNOMED CT, UMLS, ATC, RxNorm, LOINC, CPT, phecodes) and its edges and embeddings were
learned from the whole graph, so a disease's vector can encode relations created after 2019, including links to drugs (ATC/RxNorm)
and to newer-approved therapeutic areas. No patient data or approval labels are used in ClinVec, so direct label leakage is unlikely,
but indirect temporal leakage cannot be ruled out, and any ClinVec gain would be an optimistic estimate. Since no robust gain was
found, this does not change the conclusion. Newer ICD-10-CM codes (post-2019) exist in the graph but not in the 2019-era pipeline;
those are among the codes that fail to match.

## Disease-only models (no molecule features)
Same setup with the molecule block dropped: ICD multi-hot + hierarchy tokens + SVD-50 vs. ClinVec PCA-50 (+ missing flag). Mean of 5 seeds.
`run.py --disease-only`; per-seed numbers in `results_disease_only_all_seeds.csv`.

| Population | Metric | ICD | ClinVec | Delta (mean) |
|---|---|---|---|---|
| **Covered subset** (2,086 rows, 179 eligible drugs), train on all rows + missing flag | ROC-AUC | 0.640 | 0.647 | +0.007 |
| | PR-AUC | 0.391 | 0.396 | +0.005 |
| | within-drug AUROC | 0.660 | 0.645 | -0.014 |
| | top-1 | 0.545 | 0.597 | +0.051 |
| Covered subset, train on covered rows only | ROC / PR | 0.640 / 0.391 | 0.644 / 0.396 | +0.004 / +0.005 |
| | within-drug AUROC / top-1 | 0.660 / 0.545 | 0.648 / 0.582 | -0.011 / +0.037 |
| **Full cohort** (2,637 rows, 212 eligible drugs), missing-feature strategy | ROC-AUC | 0.666 | 0.617 | **-0.049** |
| | PR-AUC | 0.382 | 0.354 | **-0.029** |
| | within-drug AUROC | 0.678 | 0.629 | **-0.049** |
| | top-1 | 0.527 | 0.525 | -0.002 |

- Covered subset: ROC-AUC and PR-AUC deltas are small and their CIs span 0 in every seed. The top-1 gain (+0.04 to +0.05) has CIs that exclude 0 in
  only 2-3 of 5 seeds and are wide (about +/-0.07), and within-drug AUROC moves slightly the other way, so there is no consistent gain.
- Full cohort: ClinVec is worse on ROC-AUC in all 5 seeds (CIs exclude 0) and on within-drug AUROC in 4 of 5. This is again mostly the 21% of test
  pairs with no embedding, where the ICD model still has hierarchy tokens.
- Disease-only ROC-AUC (about 0.64-0.67) is well below the molecule+disease models (about 0.75-0.76), so the molecule features carry most of the signal.
- Top-1 random baseline is 0.430 on the covered subset and 0.407 on the full cohort; both disease-only models are above it.
