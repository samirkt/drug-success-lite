# Validation protocol (frozen)

**Frozen:** tag `validation-protocol-v1`, committed before any E1–E4 code or result exists.

- **Baseline for comparison:** tag `manuscript-v1-frozen`. Every manuscript number was reproduced; see `s0/manuscript_numbers.csv`.
- **Changes after freezing:** recorded in `DEVIATIONS.md`, with the date, the reason, and whether any test-set result had been seen beforehand.
- **Scope:** validate the existing approach. No new architectures, feature sets or hyperparameter searches. No changes made to recover significance. Unfavorable results are reported as they are.

---

## 1. Fixed elements

### 1.1 Models (unchanged)
- **Released models:** `full` and `molecule_disease` (MD), with the `repro/src/config.py` and `repro/src/model.py` settings:
  - XGBoost with 1,000 trees, learning rate 0.05, max depth 6, subsample 0.85;
  - positive weight = the ratio of negatives to positives;
  - early stopping after 50 rounds on a stratified 10% validation slice (seed 0);
  - each feature group compressed to 50 dimensions.
- **Retraining in E1 and E3-A:**
  - uses the same code path (`repro/src/train.py`) on a different training table;
  - writes outputs only under `validation/` and never into `repro/`;
  - uses seed 0 unless a design states otherwise.
- **Calibration:** Platt scaling fit on out-of-fold training predictions, as in the manuscript (`repro/src/calibration.py`). It is used only for the Brier, calibration-slope and ECE metrics.

### 1.2 Baselines
- **Historical rates.** Every rate is fit only on the training rows of the analysis at hand. The code is `analysis/baseline_incremental_value/core.py`.
  - **Drug rate:** (a + M·g)/(n + M) by drug ID, with M = 1 and g = the training approval rate. Drugs not seen in training get g.
  - **Disease rate:** the same formula by the exact set of 3-character ICD-10 codes.
  - **Combined rate:** a logistic regression on logit(drug rate) and logit(disease rate), fit on out-of-fold training rates.
- **Learned comparators:**
  - L2 logistic regression on the MD features, with C chosen by inner drug-grouped 5-fold CV on training rows only (AUROC);
  - molecule-only XGBoost;
  - disease-only XGBoost.
  
  The XGBoost comparators use the released config with the `molecule` or `disease` feature set.
- **Random:** the approval rate of the evaluation cohort.

### 1.3 Strongest baseline
- It is picked **once, before any test evaluation**, as the historical-rate baseline (drug, disease or combined) with the highest top-10% approval rate in:
  - **5-fold random-row CV**, seed 0,
  - restricted to **training-period programs** (start ≤ 2019, 11,497 programs),
  - with rates refit within each fold.
- If the best two are within 1.0 pp of each other, the combined rate is chosen.
- The choice, with its CV values, is written to `e2/strongest_baseline.json` before any E2 test metric is computed, and then used unchanged in E1–E4.
- The learned comparators are reported as secondary comparisons. They are not candidates for the "strongest baseline", because they are models of the same kind as ours.

### 1.4 Cohorts
| Name | Definition | N (approved) |
|---|---|---|
| Train | `repro` train + validation: starts ≤ 2019 | 11,497 |
| Test | `repro` test: starts ≥ 2020 | 2,637 (624) |
| Mature test | test programs starting 2020–2021 | 1,486 (210) |

- Within a single comparison, every method is scored on the same `candidate_id` set. The harness asserts this.

### 1.5 Endpoints
- **Primary:** approval rate among the top 10% of programs ranked by score.
  - Ties at the cutoff are weighted fractionally (as in `fig3_program_prioritization/run_selection.py`).
  - The effect is model minus the strongest baseline, in percentage points.
- **Primary model:**
  - **full** for E2–E4, matching the manuscript's headline;
  - **MD** for E1, because MD uses no approval-related biological features.
  - Both models are always reported.
- **Secondary:**
  - approval rate among the top 5%, 20% and 50%;
  - AUROC and PR-AUC;
  - on the mature test only: Brier score, calibration slope and ECE (10 equal-frequency bins).
- Probability metrics are reported only on the mature test, because later start years are right-censored.

### 1.6 Statistics
- **Bootstrap:** resample whole drugs with replacement, B = 2,000, seed 0 (`analysis/common.py`). One set of resamples is shared by every method in a comparison, so differences are paired.
- **Reported:** 95% percentile CIs, and two-sided p = 2·min(P(Δ ≤ 0), P(Δ ≥ 0)).
- **Holm correction** is applied within each experiment's family (defined per experiment below). Both unadjusted and Holm-adjusted p-values are reported.
- The manuscript used B = 1,000. The S0 reproduction uses the manuscript's settings; the new analyses use B = 2,000.

### 1.7 Readout categories (applied to each manuscript claim)
- **Supported:** the effect has the same sign as the manuscript, and the 95% CI excludes 0.
- **Qualify:** the same sign but the CI includes 0, **or** the point estimate is less than half the manuscript's.
- **Remove:** the sign reverses, or the CI excludes the manuscript's claimed direction.

---

## 2. Experiments

### E1. Temporal leakage sensitivity (primary model: MD)
- **Restricted training:** for T ∈ {2, 3, 5} years and cutoff C = 2019-12-31, keep training programs where **every** linked trial (from `trial_detail.parquet`, via `candidate_id` or `also_in_candidate_ids`) has an *actual* completion date ≤ C − T.
- **Actual completion:** the trial status is Completed, Terminated or Withdrawn, the completion date is present, and completion ≤ last update.
  - Programs with any trial failing this rule are excluded.
  - Programs whose drug ID appears only in excluded programs simply have no training drug-rate history; no special handling.
- **Control:** for each T, 20 random subsamples of the full training set (seeds 0–19), each the same size as the restricted set. Positives are not matched.
- **Trained per set:** MD and full, with the fixed config. Baselines are refit on the same set.
- **Evaluation:** the unchanged test set (primary) and the mature test.
- **Primary readout:** Δ = restricted MD top-10% − mean of the subsample MD top-10%, against the subsample 2.5–97.5 percentile band.
  - "Within band" means there is no evidence that leakage inflated performance beyond what the smaller training set explains.
  - Also reported: restricted vs the full-data model, and restricted vs the strongest baseline refit on the restricted set (paired bootstrap).
- **Holm family:** the restricted-vs-strongest-baseline tests for the 3 values of T, per model.
- **Not applied:** the exclusion of definite post-cutoff approvals (there are no approval dates); see DEVIATIONS.

### E2. Stronger baselines
- **Methods:** full and MD (released) plus every baseline and learned comparator in §1.2, all on the test set and the mature test.
- **Existing runs:** `runs_repro/logreg_*`, `runs_repro/abl_molecule` and `runs_repro/abl_disease` are reused **only if** they use the identical `repro` split, and (for logreg) the L2 penalty with C chosen on training only. Otherwise the comparator is retrained per §1.2.
- **Holm family:** full minus each other method on top-10%, on the test set.

### E3. Outcome definition robustness
- **Part A, inactivity threshold T ∈ {2, 3, 5} years.** Non-approved programs are relabeled with the pipeline rule:
  - Ongoing if the program's latest `trial_last_update_submitted_date` is less than T·365.25 days before 2026-05-07;
  - otherwise Failed (by highest phase).
  
  Approved labels are unchanged. Cohort filters and the temporal split are rebuilt with `repro/src/data.py` logic, writing only to `validation/`.
  - **Gate:** T = 2 must reproduce the current labels exactly before T = 3 and 5 are run.
  - **Primary:** retrain MD and full on the relabeled training set, and evaluate on the relabeled test set.
  - **Secondary:** the frozen models evaluated on the relabeled test set.
  - **Holm family:** full vs the strongest baseline for the 3 values of T.
- **Part B, unresolved programs added:**
  - Mature test plus every Ongoing program that started in 2020–2021 and passes the cohort filters (molecule structure, ICD-10 code). Their approval status was checked by the pipeline (NDC lookup plus LLM label match).
  - Endpoint: approved by 2026-05-07 (Ongoing = 0).
  - Models: the frozen models, with no retraining.
  - Compared against the resolved-only mature test.
  - **Holm family:** full vs the strongest baseline, and full vs MD, in the expanded cohort.

### E4. Generalization (primary model: full)
- **Seen vs unseen molecule (primary definition):** a test program is *seen* if its `molecule_fp` exactly matches the fingerprint of any training program. Also reported: seen by drug ID.
- **Initial phase:** the phase of the program's earliest-starting linked trial, with ties going to the lowest phase. Levels are 1, 2, 3, 4 and Other (N/A or Unknown).
  - Any level with fewer than 100 programs or fewer than 10 approvals is merged into the neighbouring lower phase. Other is never merged.
- **For each subgroup:**
  - N programs, N drugs and prevalence;
  - top-10% within the subgroup (re-ranked within it) and AUROC, for every method;
  - paired difference: full minus the strongest baseline.
- **Top-10% composition:** the share of the global top 10% that is seen or unseen and in each initial phase, compared with the whole test set.
- **Holm family:** full vs the strongest baseline across all subgroups.

---

## 3. Figures
- Each experiment has a `plot.py` that reads only its saved results CSVs and writes `figures/*.{png,pdf}`.
- All figures use the shared style in `validation/plot_style.py`: one fixed color per method, 95% drug-cluster CIs, and significance markers.
- The specific panels are listed in the approved plan (`validation/plans/`).
- `validation/figures/summary.pdf` collects the main panel from each experiment, plus a panel showing each claim's status.

## 4. Leakage guards (asserted in code)
- Baselines and calibrators are fit only on the training rows of the current analysis.
- Every method in a comparison uses the same `candidate_id` set.
- E1: no restricted training program has a trial completing after C − T.
- No hyperparameter, threshold or cohort rule is changed after any test result has been seen, unless it is logged in DEVIATIONS.
