# E1: Temporal leakage sensitivity (sub-plan)

**Question:** if training is limited to programs whose outcome was very likely already settled at the 2019 cutoff, do the models still rank 2020+ programs as well as models trained on an equally sized random slice of the full training set?

If yes, post-cutoff outcome leakage in the training labels is not what drives the reported performance.

**Frozen rules:** `validation/PROTOCOL.md` §1 and §2 (E1). **Primary model:** molecule + disease (MD). The full model is reported alongside.

---

## Feasibility (checked; counts only, no models trained or evaluated)
- **Linking:** each `repro` program carries its `trial_ids`. All of them are found in `../drug-success-report/outputs/trial_detail.parquet`, which has one row per `nct_id`. The upstream `candidate_id`s use a different ID scheme, so linking is done by `nct_id`.
- **Actual-completion proxy** (protocol): status Completed, Terminated or Withdrawn; completion date present; completion ≤ last update.
  - 71.7% of training programs (8,242) have every trial meeting it.
  - Trials that fail it are mostly Unknown status (11,359), Recruiting (6,866), Active (3,118), and Withdrawn with no completion date (1,338).
- **Restricted training sets** (cutoff C = 2019-12-31):

| Buffer T | Programs | Approved | Prevalence | Drugs | Median start year |
|---|---|---|---|---|---|
| none (full training set) | 11,497 | 1,845 | 16.0% | — | — |
| 2 years | 4,611 | 547 | 11.9% | 1,908 | 2012 |
| 3 years | 3,760 | 456 | 12.1% | 1,686 | 2011 |
| 5 years | 2,304 | 284 | 12.3% | 1,244 | 2010 |

- **Selection is not neutral:**
  - Approved programs are less likely to have *all* trials completed (58% vs 74% of failed ones), because approved drugs keep running Phase 4 and new trials. Prevalence therefore drops from 16% to about 12%.
  - The restricted sets also skew older.
  - A control matched only on size (as frozen) therefore differs from the restricted set in prevalence and era too. See *Proposed amendment*.

## Steps

### 1. Build the restricted sets (`validation/e1/build_sets.py`)
- **Trial table:**
  - for each `nct_id`: `actual` (proxy), the completion date, and the last update;
  - for each program: `all_actual` and `max_completion` over its `trial_ids` (deduplicated).
- **Restricted set R_T** for T ∈ {2, 3, 5}: training programs (train + validation, 11,497) with `all_actual` and `max_completion ≤ C − T years`.
- **Size-matched random subsamples S_T,s:** s = 0..19, drawn from the full training set (`numpy default_rng(s)`, without replacement), each of size |R_T|.
- **Output:** `e1/sets/membership.parquet`: `candidate_id` × {R_2, R_3, R_5, S_T,s} as booleans, plus `max_completion` and `all_actual`. Also `e1/results/attrition.csv`: N, approved, prevalence, drugs, start-year quartiles, and the reasons for exclusion (any trial not actual; completion too late).
- **Guard:** assert that every program in R_T has `max_completion ≤ C − T` and that no test program is in any set.

### 2. Training (`validation/e1/train.py`)
- **For each training set** (3 restricted + 60 subsamples): MD and full, trained with `repro/src/train.py:fit_model`, imported read-only.
  - The early-stopping slice comes from `data.carve_validation` (stratified 10%, seed 0) applied to that training set, just as the released models carve theirs.
  - Config fixed: no tuning.
- **Score** the 2,637 test programs: `clf.predict_proba(pipeline.transform(test))[:, 1]`, the raw-score basis of the released models.
- **Training gate (before anything else runs):** running the same function on the original train/validation split must reproduce `repro/results/{molecule_disease,full}_predictions.parquet` bit for bit. This proves the training path is identical to the released one.
- **Output:** `e1/predictions/{set_id}_{model}.parquet` (`candidate_id`, score). 126 small files, about 2 MB in total.
- **Run cost:** 126 fits on at most 4,611 rows. This runs in the background with a process pool, and should take roughly 30–60 minutes.

### 3. Baselines for each training set
- Drug, disease and combined rates refit on each training set with `core.baselines(..., M=1, grouped=False)`.
- The combined rate remains the prespecified strongest baseline (E2); it is **not** re-chosen per set.

### 4. Evaluation (`validation/e1/run.py`, using `validation/harness.py`)
Cohorts: test (primary) and the mature test (re-ranked within it).
- **Restricted models:**
  - `H.ranking` on the scores of [MD_R_T, full_R_T, combined_R_T, MD_full-data, full_full-data], B = 2,000;
  - paired differences: restricted model vs the full-data model, and vs combined_R_T.
- **Subsample band:** for each T, the point estimates (top 10%, AUROC) of the 20 subsample models give a mean and a 2.5–97.5 percentile band.
- **Primary readout:** Δ_T = top10(MD_R_T) − mean over s of top10(MD_S_T,s), together with whether MD_R_T falls inside the band.
- **Holm family:** MD_R_T vs combined_R_T for T = 2, 3, 5 (top 10%, test set). The same family is formed separately for full.
- **Not computed:** probability metrics (Brier, ECE). They would need a calibrator for each of the 126 models, and E1's endpoints are ranking-based (protocol §2 E1).
- **Output:** `e1/results/{levels,differences,subsample_band}.csv`.

### 5. Figures (`validation/e1/plot.py`)
- **(a) Main panel:** top-10% approval rate against buffer T (none, 2, 3, 5), for MD (left) and full (right):
  - the restricted model as points with 95% CI;
  - the size-matched subsamples as a gray band (mean ± 2.5–97.5%);
  - the full-data model at T = none;
  - the combined rate refit on the same training set as a dashed purple line.
  
  The same layout is repeated for AUROC.
- **(b) Training-set attrition:** N and approved counts for each T (bars), prevalence as a labelled value, and start-year distributions (box plots) for the restricted sets vs the full training set.
- **(c) Mature cohort:** panel (a) repeated for the 2020–21 programs.

### 6. README
- The numbers, the readout under PROTOCOL §1.7, and the limitations (D2, D8, D9 in DEVIATIONS).
- The verdict applies to the claims "temporal generalization" and "+X pp over the strongest baseline" as they hold under the restricted training.

## Readout (pre-specified)
- **Leakage not driving performance:** MD_R_T falls inside or above the subsample band for every T.
- **Leakage concern:** MD_R_T falls below the band. Δ_T is then reported as the estimated leakage contribution, and the claims are qualified.
- **Additionally reported:** whether the models still beat the combined rate refit on the same restricted data.

## Proposed amendment (needs your OK, before any E1 result exists)
The frozen control matches **size only**. Restricted sets have lower prevalence (about 12% vs 16%) and are older, so a gap against the size-matched band could come from prevalence or era rather than leakage.

**Proposal:** add a **secondary** control of 20 subsamples per T matched on size **and number of approved programs** (stratified draw).
- Cost: 120 more fits, about another 30–60 minutes.
- The primary readout stays the frozen size-only band.
- Logged in DEVIATIONS as a pre-result amendment.

Era is not matched: matching on start year would leave too few programs at T = 5. Era is instead reported descriptively in (b).

## Guards
- Training gate: bit-for-bit reproduction of the released predictions through the same code path.
- No test program appears in any training set; no restricted program has a trial completing after C − T.
- Nothing is written into `repro/` (checked at the end).
- No hyperparameter or threshold is changed after results are seen.
