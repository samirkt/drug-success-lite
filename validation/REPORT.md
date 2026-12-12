# Validation report: E1–E4 results and methods

## Scope and conventions
This report gives the exact results and methods of four validation experiments (E1–E4) on the released models. All numbers are read directly from the committed result files in `validation/e1`–`e4/results/`.

| Item | Definition |
| --- | --- |
| Programs | Drug–disease development programs (one drug, one indication) |
| Training period | Programs whose earliest trial started in 2019 or earlier: 11,497 programs, 1,845 approved (16.0%) |
| Test set | Programs starting 2020 or later: 2,637 programs, 1,137 drugs, 624 approved (23.7%) |
| Mature test cohort | Test programs starting 2020–2021: 1,486 programs, 798 drugs, 210 approved (14.1%) |
| Primary endpoint | Approval rate among the top 10% of programs ranked by each method |
| Primary model | Molecule + disease (MD) for E1; full model for E2–E4. The other is reported alongside |
| Strongest baseline | Combined historical drug + disease approval rate, chosen on training-period CV before any test evaluation |
| Confidence intervals | 95% percentile intervals from a drug-cluster paired bootstrap, B = 2,000, seed 0 |
| p-values | Two-sided bootstrap p = 2 × min(P(Δ ≤ 0), P(Δ ≥ 0)) |
| Multiplicity | Holm correction within one prespecified family per experiment |

**Units:** approval rates and their differences are in percent and percentage points (pp). ROC-AUC, PR-AUC, Brier and ECE are on the 0–1 scale.

**Brackets:** square brackets give the 95% CI.

**Unadjusted values:** p-values are unadjusted unless labelled "Holm".

## Methods

### Shared implementation
**Data and labels.**
- Unit of analysis: a drug–disease program, i.e. one drug for one indication, with its linked ClinicalTrials.gov trials.
- Inclusion: a molecular structure (fingerprint) and at least one ICD-10 code.
- Labels:
  - **approved = 1:** an FDA label currently covers the indication (NDC lookup plus LLM match against current labels);
  - **0:** no approval, and no trial update for at least 2 years before the labelling run (failed at phase 1, 2 or 3);
  - **excluded:** Ongoing programs (no approval, but a trial updated within 2 years).
- Temporal split by the earliest trial start date: training ≤ 2019 (11,497 programs) and test ≥ 2020 (2,637).
- A stratified 10% of training (seed 0) is held out for early stopping.

**Models.**
- XGBoost with the released, fixed configuration; no tuning in any experiment.
- Feature groups, each reduced to 50 components fit on training rows:
  - molecule: Morgan fingerprint → PCA;
  - disease: ICD-10 multi-hot → truncated SVD;
  - target, pathway and ADMET: PCA.
- **Full** = all five groups. **Molecule + disease (MD)** = molecule and disease only.
- Ranking metrics use raw model scores.
- Probabilities use Platt scaling fit on 5-fold out-of-fold predictions over the training period (`repro/src/calibration.py`).

**Historical-rate baselines** (`analysis/baseline_incremental_value/core.py`), all fit on training rows only:
- **Drug rate:** (a + M·g)/(n + M) by drug ID, with M = 1 and g = the training approval rate; drugs absent from training get g.
- **Disease rate:** the same formula, keyed on the exact set of 3-character ICD-10 codes.
- **Combined rate:** a logistic regression (C = 10^6) on logit(drug rate) and logit(disease rate). It is fit on out-of-fold training rates (5-fold stratified, seed 0) and, for probabilities, turned into a probability with the sigmoid.

**Strongest baseline.** Chosen once, before any test evaluation:
- the historical rate with the highest mean top-10% approval rate in 5-fold random-row cross-validation over the 11,497 training-period programs, with rates refit in each fold;
- the combined rate if the best two were within 1.0 pp.
- **Result:** combined rate, CV top 10% = 48.5% (drug rate 40.9%, disease rate 34.8%). Used unchanged in E1–E4.

**Learned comparators** (E2, secondary):
- L2 logistic regression on the MD features (StandardScaler, lbfgs, balanced class weights). C was chosen from 10^−4 to 10^2 by drug-grouped 5-fold CV ROC-AUC on training rows; chosen C = 0.01.
- Molecule-only and disease-only XGBoost, with the released configuration.
- Each Platt-calibrated the same way as the main models.

**Metrics.**
- **Top-X% approval rate:** the approval rate among the X% highest-scoring programs. Programs tied at the cutoff count fractionally.
- **Discrimination:** ROC-AUC and PR-AUC.
- **Probability metrics** (mature 2020–21 cohort only):
  - Brier score;
  - calibration slope: logistic regression of the outcome on logit(p);
  - ECE: 10 equal-frequency bins, held fixed across resamples.
- **Random:** the cohort approval rate.

**Statistics.**
- **Paired drug-cluster bootstrap:** drugs are resampled with replacement (B = 2,000, numpy `default_rng(0)`). Each drug's programs enter with the drug's resample count as a weight, and every method is evaluated on the same resample.
- **CIs:** 2.5th–97.5th percentiles.
- **p-values:** two-sided p = 2·min(P(Δ ≤ 0), P(Δ ≥ 0)).
- **Holm correction** within each experiment's prespecified family.
- **Harness check:** with B = 1,000 the harness reproduces the manuscript's Fig 3 exactly (1,200 curve points, 48 comparisons). Code: `validation/harness.py`.

**Reproduction (S0).** Before any new analysis, every reproducible manuscript number was rechecked against regenerated outputs: 95 of 95 traceable numbers matched, and 5 were literature or arithmetic values. Retraining reproduced all released predictions bit for bit.

### E1: Temporal leakage sensitivity
- **Restricted training sets R_T** (T = 2, 3, 5 years) are training-period programs whose every linked trial has an actual completion date on or before 2019-12-31 minus T years.
  - A completion date counts as actual when the trial status is Completed, Terminated or Withdrawn, the date is present, and it is on or before the trial's last update; the registry has no flag for actual vs anticipated dates.
  - Programs with any trial lacking an actual completion date are excluded.
- **Control:** for each T, 20 random subsets of the full training set with the same number of programs as R_T (numpy `default_rng(s)`, s = 0–19). They are matched on size only.
- **Training:**
  - MD and full trained on each set with the released training function (`repro/src/train.py:fit_model`), each with its own stratified 10% early-stopping slice (seed 0): 126 models.
  - Gate: the same function on the original split reproduced the released predictions bit for bit.
- **Evaluation:**
  - All models score the same test programs.
  - The combined rate is refit on R_T's programs only.
  - Cohorts: test (2020+) and mature (2020–21).
- **Subsample band:** the mean and 2.5–97.5 percentiles of the 20 subsample models' point estimates. "Within" means R_T lies inside the band.
- **Holm family:** per model, restricted model − combined rate refit on R_T, top 10%, test cohort, over T = 2, 3, 5.

### E2: Stronger baselines
- **Methods:** all models and baselines above.
- **Cohorts:** ranking metrics on the test set and the mature cohort; probability metrics on the mature cohort.
- **Holm family:** full − each other method, top 10%, test set.

### E3: Unresolved programs added
- **Cohort:**
  - Rebuilt with the released cohort code (`repro/src/data.py:canonical_frame`) with Ongoing programs kept and labelled 0, i.e. not approved by May 2026.
  - Programs starting 2020–21 are compared with and without the 1,173 Ongoing programs added.
- **Gates:**
  - the standard rebuild reproduces the frozen test set exactly;
  - scores of resolved programs equal E2's exactly.
- **Models and rates:** frozen models, no retraining; rates refit on the unchanged training data.
- **Scoring:** the released pipelines are batch-dependent at float32 rounding, so resolved programs are scored as the original test batch and the added programs as one separate batch.
- **Holm family:** full − combined and full − MD, top 10%, expanded cohort.
- **Part A dropped:** the inactivity-threshold variant (2, 3 and 5 years) was dropped before any result because its gate failed: the 2-year rule recomputed from the current trial file does not reproduce the current labels (DEVIATIONS D11).

### E4: Generalization
- **Seen molecule (primary):** the test program's molecular fingerprint matches that of any training program.
- **Seen drug ID:** reported for continuity.
- **Initial phase:**
  - the phase of the program's earliest-starting linked trial; ties go to the lowest phase;
  - Other = N/A or Unknown;
  - merge rule: levels with fewer than 100 programs or 10 approvals merge into the lower phase. None needed merging.
- **Analysis:**
  - Each subgroup is re-ranked on its own, with all methods evaluated.
  - Holm family: full − combined, top 10%, across the 9 prespecified subgroups.
  - Composition: shares of the global top 10% (264 programs).
- **Exploratory:**
  - difference-in-differences, (full − combined | unseen) − (full − combined | seen), from one shared bootstrap over the whole test set;
  - a subgroup chosen after seeing the results: new drug ID but known molecule. Not in the Holm family.

## E1 results: temporal leakage sensitivity

**Primary result:** the restricted MD model's top-10% rate lies within the size-matched subsample band at every buffer, but below the band mean each time. The full model lies below the band at every buffer.

### E1.1 Training sets

| Training set | Programs | Drugs | Approved | Approval rate (%) | Start year, median (IQR) | Excluded: no actual completion | Excluded: completed too late |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full training set (no buffer) | 11,497 | 2,947 | 1,845 | 16.0 | 2014 (2011–2016) | — | — |
| R2 (T = 2 years) | 4,611 | 1,908 | 547 | 11.9 | 2012 (2010–2014) | 3,255 | 3,631 |
| R3 (T = 3 years) | 3,760 | 1,686 | 456 | 12.1 | 2011 (2010–2013) | 3,255 | 4,482 |
| R5 (T = 5 years) | 2,304 | 1,244 | 284 | 12.3 | 2010 (2009–2012) | 3,255 | 5,938 |

**Size-matched subsamples** (20 per buffer): T = 2: 4,611 programs, approval rate 16.0% (range 15.2–16.6), mean of median start years 2014.0; T = 3: 3,760 programs, approval rate 16.0% (range 15.2–16.7), mean of median start years 2014.0; T = 5: 2,304 programs, approval rate 16.2% (range 15.0–17.3), mean of median start years 2014.0.

### E1.2 Performance, test set (starts 2020+): 2,637 programs, 624 approved

| T (years) | Method | Top 5% (%) | Top 10% (%) | Top 20% (%) | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | Molecule + disease, restricted | 55.4 [44.8, 68.4] | 51.2 [42.4, 57.7] | 39.5 [34.5, 45.2] | 0.663 [0.634, 0.693] | 0.408 [0.358, 0.457] |
| 2 | Combined rate refit on R_T | 45.4 [36.1, 55.5] | 44.0 [35.5, 49.6] | 37.9 [32.7, 42.6] | 0.612 [0.579, 0.646] | 0.345 [0.306, 0.387] |
| 3 | Molecule + disease, restricted | 48.4 [39.3, 57.5] | 42.5 [35.2, 50.0] | 37.7 [33.0, 42.6] | 0.627 [0.597, 0.656] | 0.352 [0.313, 0.396] |
| 3 | Combined rate refit on R_T | 47.0 [35.6, 55.6] | 42.4 [34.9, 48.9] | 37.7 [32.4, 42.2] | 0.604 [0.572, 0.637] | 0.335 [0.295, 0.378] |
| 5 | Molecule + disease, restricted | 39.4 [30.8, 49.2] | 35.5 [29.0, 41.2] | 31.3 [26.9, 36.5] | 0.602 [0.569, 0.636] | 0.315 [0.281, 0.356] |
| 5 | Combined rate refit on R_T | 46.9 [35.8, 56.0] | 41.4 [34.2, 48.8] | 36.7 [31.8, 41.4] | 0.574 [0.537, 0.611] | 0.314 [0.278, 0.358] |
| — | Molecule + disease, all training data | 73.5 [63.0, 84.8] | 65.9 [58.4, 73.7] | 55.3 [49.5, 60.2] | 0.773 [0.748, 0.798] | 0.550 [0.494, 0.607] |
| 2 | Full model, restricted | 51.6 [39.2, 62.0] | 42.0 [35.3, 48.9] | 37.8 [33.0, 43.0] | 0.643 [0.614, 0.673] | 0.372 [0.328, 0.416] |
| 2 | Combined rate refit on R_T | 45.4 [36.1, 55.5] | 44.0 [35.5, 49.6] | 37.9 [32.7, 42.6] | 0.612 [0.579, 0.646] | 0.345 [0.306, 0.387] |
| 3 | Full model, restricted | 49.2 [40.3, 57.2] | 41.3 [35.5, 47.9] | 37.9 [33.1, 43.1] | 0.648 [0.618, 0.677] | 0.366 [0.327, 0.408] |
| 3 | Combined rate refit on R_T | 47.0 [35.6, 55.6] | 42.4 [34.9, 48.9] | 37.7 [32.4, 42.2] | 0.604 [0.572, 0.637] | 0.335 [0.295, 0.378] |
| 5 | Full model, restricted | 34.9 [27.4, 44.7] | 33.0 [26.9, 39.4] | 31.9 [27.1, 36.7] | 0.588 [0.555, 0.622] | 0.309 [0.276, 0.347] |
| 5 | Combined rate refit on R_T | 46.9 [35.8, 56.0] | 41.4 [34.2, 48.8] | 36.7 [31.8, 41.4] | 0.574 [0.537, 0.611] | 0.314 [0.278, 0.358] |
| — | Full model, all training data | 80.3 [71.1, 88.3] | 67.0 [58.5, 74.5] | 53.9 [48.6, 59.3] | 0.771 [0.745, 0.797] | 0.559 [0.506, 0.611] |

**Restricted vs size-matched subsamples, test set (starts 2020+)** (point estimates; band = 2.5–97.5 percentiles of 20 subsample models):

| Model | T | Metric | Restricted | Subsample mean | Subsample band | Restricted − mean | Subsamples below restricted | Position |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Molecule + disease | 2 | Top 10% (%) | 51.2 | 52.2 | [46.2, 57.3] | -1.0 | 8/20 | within |
| Molecule + disease | 2 | ROC-AUC | 0.663 | 0.688 | [0.655, 0.718] | -0.025 | 2/20 | within |
| Molecule + disease | 3 | Top 10% (%) | 42.5 | 49.6 | [37.5, 58.8] | -7.1 | 4/20 | within |
| Molecule + disease | 3 | ROC-AUC | 0.627 | 0.667 | [0.629, 0.705] | -0.040 | 0/20 | below |
| Molecule + disease | 5 | Top 10% (%) | 35.5 | 44.0 | [33.4, 55.0] | -8.5 | 1/20 | within |
| Molecule + disease | 5 | ROC-AUC | 0.602 | 0.635 | [0.587, 0.690] | -0.033 | 5/20 | within |
| Full model | 2 | Top 10% (%) | 42.0 | 54.3 | [45.6, 61.3] | -12.3 | 0/20 | below |
| Full model | 2 | ROC-AUC | 0.643 | 0.695 | [0.652, 0.723] | -0.052 | 0/20 | below |
| Full model | 3 | Top 10% (%) | 41.3 | 51.5 | [42.5, 59.0] | -10.1 | 0/20 | below |
| Full model | 3 | ROC-AUC | 0.648 | 0.679 | [0.630, 0.710] | -0.031 | 2/20 | within |
| Full model | 5 | Top 10% (%) | 33.0 | 45.3 | [34.6, 52.6] | -12.3 | 1/20 | below |
| Full model | 5 | ROC-AUC | 0.588 | 0.647 | [0.601, 0.681] | -0.059 | 1/20 | below |

**Paired differences, test set (starts 2020+):**

| Model | T | Comparison | Δ top 10% (pp) | p | Holm p | Δ ROC-AUC | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Molecule + disease | 2 | restricted − all-data model | -14.7 [-22.7, -8.4] | <0.001 | — | -0.110 [-0.135, -0.084] | <0.001 |
| Molecule + disease | 2 | restricted − combined rate refit on R_T | +7.2 [1.1, 14.0] | 0.020 | 0.060 | +0.051 [0.024, 0.079] | <0.001 |
| Molecule + disease | 3 | restricted − all-data model | -23.4 [-30.9, -16.0] | <0.001 | — | -0.146 [-0.176, -0.116] | <0.001 |
| Molecule + disease | 3 | restricted − combined rate refit on R_T | +0.1 [-6.3, 7.0] | 0.936 | 0.936 | +0.023 [-0.007, 0.053] | 0.105 |
| Molecule + disease | 5 | restricted − all-data model | -30.3 [-39.9, -22.4] | <0.001 | — | -0.171 [-0.209, -0.133] | <0.001 |
| Molecule + disease | 5 | restricted − combined rate refit on R_T | -5.9 [-14.0, 1.4] | 0.121 | 0.242 | +0.028 [-0.008, 0.062] | 0.113 |
| Full model | 2 | restricted − all-data model | -25.0 [-31.9, -16.5] | <0.001 | — | -0.129 [-0.156, -0.101] | <0.001 |
| Full model | 2 | restricted − combined rate refit on R_T | -2.0 [-8.0, 6.0] | 0.855 | 1.000 | +0.030 [0.002, 0.060] | 0.036 |
| Full model | 3 | restricted − all-data model | -25.7 [-32.2, -17.8] | <0.001 | — | -0.124 [-0.153, -0.093] | <0.001 |
| Full model | 3 | restricted − combined rate refit on R_T | -1.1 [-7.6, 6.0] | 0.889 | 1.000 | +0.044 [0.014, 0.075] | 0.002 |
| Full model | 5 | restricted − all-data model | -34.0 [-43.0, -24.2] | <0.001 | — | -0.183 [-0.220, -0.145] | <0.001 |
| Full model | 5 | restricted − combined rate refit on R_T | -8.5 [-15.1, -1.3] | 0.018 | 0.054 | +0.014 [-0.020, 0.048] | 0.419 |

### E1.3 Performance, mature cohort (starts 2020–21): 1,486 programs, 210 approved

| T (years) | Method | Top 5% (%) | Top 10% (%) | Top 20% (%) | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | Molecule + disease, restricted | 36.7 [24.5, 52.0] | 32.3 [22.8, 42.2] | 25.2 [20.0, 31.6] | 0.667 [0.627, 0.712] | 0.276 [0.210, 0.362] |
| 2 | Combined rate refit on R_T | 35.4 [20.9, 48.6] | 21.5 [14.2, 32.5] | 19.2 [14.8, 25.7] | 0.562 [0.514, 0.610] | 0.202 [0.158, 0.262] |
| 3 | Molecule + disease, restricted | 37.7 [25.4, 48.4] | 29.6 [21.0, 38.5] | 24.2 [19.0, 30.0] | 0.644 [0.601, 0.688] | 0.246 [0.196, 0.313] |
| 3 | Combined rate refit on R_T | 32.3 [17.2, 44.4] | 22.9 [15.2, 31.9] | 20.7 [15.6, 26.2] | 0.572 [0.526, 0.620] | 0.199 [0.155, 0.259] |
| 5 | Molecule + disease, restricted | 24.2 [16.2, 37.2] | 22.9 [15.3, 30.2] | 18.9 [15.0, 24.0] | 0.614 [0.564, 0.659] | 0.203 [0.167, 0.253] |
| 5 | Combined rate refit on R_T | 25.6 [16.0, 37.4] | 26.9 [19.3, 34.5] | 22.9 [17.5, 28.5] | 0.566 [0.516, 0.616] | 0.192 [0.156, 0.245] |
| — | Molecule + disease, all training data | 60.6 [46.3, 76.0] | 51.8 [40.5, 61.4] | 38.7 [31.4, 46.1] | 0.798 [0.760, 0.834] | 0.464 [0.372, 0.554] |
| 2 | Full model, restricted | 29.6 [14.7, 44.0] | 24.9 [17.5, 34.1] | 23.9 [17.5, 29.3] | 0.618 [0.573, 0.664] | 0.218 [0.170, 0.285] |
| 2 | Combined rate refit on R_T | 35.4 [20.9, 48.6] | 21.5 [14.2, 32.5] | 19.2 [14.8, 25.7] | 0.562 [0.514, 0.610] | 0.202 [0.158, 0.262] |
| 3 | Full model, restricted | 35.0 [22.6, 46.9] | 32.7 [24.0, 41.2] | 26.2 [20.6, 32.9] | 0.659 [0.611, 0.705] | 0.239 [0.192, 0.302] |
| 3 | Combined rate refit on R_T | 32.3 [17.2, 44.4] | 22.9 [15.2, 31.9] | 20.7 [15.6, 26.2] | 0.572 [0.526, 0.620] | 0.199 [0.155, 0.259] |
| 5 | Full model, restricted | 19.2 [11.2, 29.6] | 20.6 [14.1, 27.3] | 19.6 [14.7, 25.0] | 0.577 [0.530, 0.625] | 0.184 [0.150, 0.230] |
| 5 | Combined rate refit on R_T | 25.6 [16.0, 37.4] | 26.9 [19.3, 34.5] | 22.9 [17.5, 28.5] | 0.566 [0.516, 0.616] | 0.192 [0.156, 0.245] |
| — | Full model, all training data | 61.0 [46.1, 76.7] | 49.1 [37.4, 59.0] | 36.4 [29.9, 43.4] | 0.789 [0.752, 0.824] | 0.445 [0.356, 0.536] |

**Restricted vs size-matched subsamples, mature cohort (starts 2020–21)** (point estimates; band = 2.5–97.5 percentiles of 20 subsample models):

| Model | T | Metric | Restricted | Subsample mean | Subsample band | Restricted − mean | Subsamples below restricted | Position |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Molecule + disease | 2 | Top 10% (%) | 32.3 | 37.2 | [33.0, 40.7] | -4.9 | 0/20 | below |
| Molecule + disease | 2 | ROC-AUC | 0.667 | 0.705 | [0.668, 0.738] | -0.038 | 1/20 | below |
| Molecule + disease | 3 | Top 10% (%) | 29.6 | 36.0 | [26.8, 42.9] | -6.4 | 3/20 | within |
| Molecule + disease | 3 | ROC-AUC | 0.644 | 0.686 | [0.642, 0.718] | -0.042 | 2/20 | within |
| Molecule + disease | 5 | Top 10% (%) | 22.9 | 30.9 | [21.8, 40.5] | -8.0 | 2/20 | within |
| Molecule + disease | 5 | ROC-AUC | 0.614 | 0.646 | [0.601, 0.714] | -0.032 | 3/20 | within |
| Full model | 2 | Top 10% (%) | 24.9 | 38.1 | [30.9, 47.1] | -13.2 | 0/20 | below |
| Full model | 2 | ROC-AUC | 0.618 | 0.700 | [0.649, 0.731] | -0.082 | 0/20 | below |
| Full model | 3 | Top 10% (%) | 32.7 | 36.4 | [28.9, 43.8] | -3.7 | 3/20 | within |
| Full model | 3 | ROC-AUC | 0.659 | 0.682 | [0.618, 0.728] | -0.022 | 3/20 | within |
| Full model | 5 | Top 10% (%) | 20.6 | 30.9 | [21.2, 38.4] | -10.3 | 0/20 | below |
| Full model | 5 | ROC-AUC | 0.577 | 0.648 | [0.600, 0.692] | -0.070 | 0/20 | below |

**Paired differences, mature cohort (starts 2020–21):**

| Model | T | Comparison | Δ top 10% (pp) | p | Holm p | Δ ROC-AUC | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Molecule + disease | 2 | restricted − all-data model | -19.5 [-28.4, -9.5] | <0.001 | — | -0.131 [-0.173, -0.087] | <0.001 |
| Molecule + disease | 2 | restricted − combined rate refit on R_T | +10.8 [2.1, 17.6] | 0.012 | — | +0.106 [0.062, 0.148] | <0.001 |
| Molecule + disease | 3 | restricted − all-data model | -22.2 [-31.0, -13.2] | <0.001 | — | -0.154 [-0.201, -0.106] | <0.001 |
| Molecule + disease | 3 | restricted − combined rate refit on R_T | +6.7 [-1.4, 15.1] | 0.142 | — | +0.072 [0.026, 0.119] | 0.003 |
| Molecule + disease | 5 | restricted − all-data model | -28.9 [-39.9, -17.4] | <0.001 | — | -0.184 [-0.243, -0.127] | <0.001 |
| Molecule + disease | 5 | restricted − combined rate refit on R_T | -4.0 [-11.6, 3.4] | 0.345 | — | +0.048 [-0.000, 0.095] | 0.056 |
| Full model | 2 | restricted − all-data model | -24.2 [-33.0, -13.0] | <0.001 | — | -0.171 [-0.215, -0.129] | <0.001 |
| Full model | 2 | restricted − combined rate refit on R_T | +3.4 [-5.5, 11.7] | 0.491 | — | +0.057 [0.007, 0.103] | 0.023 |
| Full model | 3 | restricted − all-data model | -16.4 [-26.1, -6.2] | 0.001 | — | -0.130 [-0.178, -0.082] | <0.001 |
| Full model | 3 | restricted − combined rate refit on R_T | +9.8 [0.7, 17.3] | 0.037 | — | +0.088 [0.038, 0.137] | <0.001 |
| Full model | 5 | restricted − all-data model | -28.5 [-39.2, -17.1] | <0.001 | — | -0.212 [-0.269, -0.160] | <0.001 |
| Full model | 5 | restricted − combined rate refit on R_T | -6.3 [-13.2, 0.9] | 0.093 | — | +0.011 [-0.040, 0.060] | 0.662 |

Holm p is given for the prespecified family only (test set, restricted − combined rate refit on R_T, per model across T). Top-50% values and the 20 individual subsample results are in `validation/e1/results/`.

## E2 results: stronger baselines

**Primary result:** full − combined rate, top 10%, test set: +7.6 [0.8, 14.4] pp, p = 0.026, Holm p = 0.052.

### E2.1 Selection and discrimination, test set (starts 2020+; 2,637 programs, 1,137 drugs, 624 approved)

| Method | Top 5% (%) | Top 10% (%) | Top 20% (%) | Top 50% (%) | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Full model | 80.3 [71.1, 88.3] | 67.0 [58.5, 74.5] | 53.9 [48.6, 59.3] | 37.4 [33.9, 41.0] | 0.771 [0.745, 0.797] | 0.559 [0.506, 0.611] |
| Molecule + disease | 73.5 [63.0, 84.8] | 65.9 [58.4, 73.7] | 55.3 [49.5, 60.2] | 37.3 [33.6, 40.9] | 0.773 [0.748, 0.798] | 0.550 [0.494, 0.607] |
| Combined rate | 65.9 [55.8, 74.0] | 59.4 [51.7, 66.0] | 50.7 [45.9, 56.5] | 36.7 [33.1, 40.5] | 0.753 [0.726, 0.779] | 0.485 [0.438, 0.537] |
| Drug rate | 57.8 [48.4, 67.2] | 51.2 [42.8, 59.5] | 45.4 [39.9, 50.9] | 35.8 [32.0, 39.2] | 0.721 [0.691, 0.750] | 0.427 [0.381, 0.477] |
| Disease rate | 45.8 [36.5, 53.7] | 43.4 [37.2, 50.0] | 41.1 [36.1, 46.1] | 32.2 [28.8, 35.7] | 0.659 [0.633, 0.687] | 0.364 [0.325, 0.407] |
| Logistic regression (L2) | 41.0 [31.0, 49.5] | 40.1 [32.5, 47.3] | 37.4 [32.3, 43.3] | 32.2 [28.6, 35.7] | 0.653 [0.622, 0.683] | 0.345 [0.306, 0.392] |
| Molecule-only XGBoost | 49.3 [39.2, 60.9] | 49.2 [42.2, 56.9] | 46.3 [40.8, 51.2] | 35.6 [31.7, 39.3] | 0.721 [0.693, 0.748] | 0.419 [0.370, 0.473] |
| Disease-only XGBoost | 45.2 [35.9, 55.7] | 44.1 [36.8, 52.0] | 38.4 [33.4, 44.1] | 33.9 [30.6, 37.5] | 0.656 [0.629, 0.683] | 0.359 [0.319, 0.406] |
| Random | 23.7 [21.4, 26.0] | 23.7 [21.4, 26.0] | 23.7 [21.4, 26.0] | 23.7 [21.4, 26.0] | 0.500 | 0.237 [0.214, 0.260] |

### E2.2 Selection and discrimination, mature cohort (starts 2020–21; 1,486 programs, 798 drugs, 210 approved)

| Method | Top 5% (%) | Top 10% (%) | Top 20% (%) | Top 50% (%) | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Full model | 61.0 [46.1, 76.7] | 49.1 [37.4, 59.0] | 36.4 [29.9, 43.4] | 24.2 [20.0, 28.0] | 0.789 [0.752, 0.824] | 0.445 [0.356, 0.536] |
| Molecule + disease | 60.6 [46.3, 76.0] | 51.8 [40.5, 61.4] | 38.7 [31.4, 46.1] | 24.0 [19.8, 28.3] | 0.798 [0.760, 0.834] | 0.464 [0.372, 0.554] |
| Combined rate | 54.2 [38.4, 65.7] | 42.5 [34.0, 53.0] | 34.7 [27.5, 41.3] | 22.1 [18.5, 25.9] | 0.754 [0.717, 0.792] | 0.367 [0.299, 0.453] |
| Drug rate | 45.3 [32.4, 56.9] | 35.3 [25.7, 46.5] | 28.4 [22.7, 35.7] | 21.5 [18.0, 25.5] | 0.718 [0.677, 0.758] | 0.301 [0.245, 0.373] |
| Disease rate | 28.1 [18.7, 41.3] | 31.6 [23.6, 41.0] | 28.8 [22.7, 34.8] | 20.8 [17.4, 24.3] | 0.675 [0.635, 0.718] | 0.251 [0.202, 0.316] |
| Logistic regression (L2) | 31.0 [19.7, 43.0] | 28.3 [20.2, 37.2] | 25.6 [19.7, 31.6] | 20.3 [16.6, 24.1] | 0.675 [0.632, 0.716] | 0.238 [0.191, 0.299] |
| Molecule-only XGBoost | 37.7 [24.5, 52.6] | 37.0 [26.8, 46.8] | 31.6 [24.8, 39.0] | 22.3 [18.5, 26.1] | 0.729 [0.688, 0.769] | 0.307 [0.242, 0.391] |
| Disease-only XGBoost | 29.6 [17.7, 40.7] | 33.6 [23.3, 41.5] | 26.6 [20.8, 33.0] | 21.8 [18.0, 25.6] | 0.678 [0.636, 0.721] | 0.240 [0.194, 0.301] |
| Random | 14.1 [11.9, 16.4] | 14.1 [11.9, 16.4] | 14.1 [11.9, 16.4] | 14.1 [11.9, 16.4] | 0.500 | 0.141 [0.119, 0.164] |

### E2.3 Paired differences vs the combined rate

| Cohort | Method − combined | Δ top 5% (pp) | Δ top 10% (pp) | Δ top 20% (pp) | Δ ROC-AUC | Δ PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Test | Full model | +14.4 [4.5, 24.5] (p 0.003) | +7.6 [0.8, 14.4] (p 0.026) | +3.2 [-1.1, 6.9] (p 0.183) | +0.019 [-0.002, 0.038] (p 0.065) | +0.074 [0.035, 0.108] (p <0.001) |
| Test | Molecule + disease | +7.6 [-1.0, 19.5] (p 0.087) | +6.4 [1.1, 13.4] (p 0.018) | +4.6 [-0.5, 7.8] (p 0.084) | +0.021 [-0.001, 0.041] (p 0.056) | +0.065 [0.025, 0.102] (p 0.001) |
| Test | Drug rate | -8.1 [-15.0, 0.4] (p 0.063) | -8.2 [-13.0, -2.8] (p 0.001) | -5.3 [-9.3, -2.3] (p 0.002) | -0.032 [-0.046, -0.018] (p <0.001) | -0.058 [-0.078, -0.037] (p <0.001) |
| Test | Disease rate | -20.1 [-31.3, -9.4] (p 0.002) | -16.0 [-22.6, -8.2] (p <0.001) | -9.6 [-14.5, -5.9] (p <0.001) | -0.094 [-0.121, -0.068] (p <0.001) | -0.121 [-0.161, -0.083] (p <0.001) |
| Test | Logistic regression (L2) | -24.9 [-36.6, -12.8] (p <0.001) | -19.3 [-27.0, -11.4] (p <0.001) | -13.3 [-18.3, -8.5] (p <0.001) | -0.100 [-0.131, -0.068] (p <0.001) | -0.140 [-0.182, -0.097] (p <0.001) |
| Test | Molecule-only XGBoost | -16.6 [-26.1, -4.7] (p 0.003) | -10.2 [-16.6, -2.3] (p 0.008) | -4.4 [-9.3, -1.1] (p 0.010) | -0.032 [-0.052, -0.013] (p 0.002) | -0.066 [-0.101, -0.033] (p <0.001) |
| Test | Disease-only XGBoost | -20.7 [-31.3, -7.7] (p 0.001) | -15.4 [-22.5, -6.8] (p 0.001) | -12.3 [-17.1, -8.0] (p <0.001) | -0.097 [-0.124, -0.069] (p <0.001) | -0.126 [-0.168, -0.086] (p <0.001) |
| Test | Random | -42.2 [-50.2, -32.4] (p <0.001) | -35.8 [-41.8, -28.4] (p <0.001) | -27.0 [-31.7, -23.1] (p <0.001) | -0.253 [-0.279, -0.226] (p <0.001) | -0.249 [-0.296, -0.209] (p <0.001) |
| Mature | Full model | +6.7 [-5.3, 22.3] (p 0.242) | +6.6 [-4.0, 14.4] (p 0.266) | +1.7 [-2.5, 6.8] (p 0.400) | +0.036 [0.004, 0.065] (p 0.028) | +0.078 [0.005, 0.131] (p 0.034) |
| Mature | Molecule + disease | +6.3 [-4.2, 21.2] (p 0.210) | +9.3 [-0.8, 16.4] (p 0.087) | +4.0 [-0.2, 8.3] (p 0.071) | +0.045 [0.015, 0.073] (p 0.006) | +0.096 [0.028, 0.150] (p 0.008) |
| Mature | Drug rate | -8.9 [-19.9, 3.5] (p 0.194) | -7.3 [-13.5, -1.3] (p 0.019) | -6.2 [-10.0, -1.0] (p 0.020) | -0.036 [-0.057, -0.015] (p <0.001) | -0.066 [-0.104, -0.033] (p <0.001) |
| Mature | Disease rate | -26.2 [-36.2, -10.1] (p <0.001) | -10.9 [-20.5, -2.6] (p 0.017) | -5.8 [-10.8, -1.0] (p 0.019) | -0.078 [-0.117, -0.040] (p <0.001) | -0.116 [-0.173, -0.065] (p <0.001) |
| Mature | Logistic regression (L2) | -23.3 [-37.7, -5.4] (p 0.010) | -14.3 [-25.0, -5.4] (p <0.001) | -9.1 [-14.5, -3.5] (p <0.001) | -0.078 [-0.124, -0.035] (p <0.001) | -0.130 [-0.200, -0.063] (p <0.001) |
| Mature | Molecule-only XGBoost | -16.6 [-27.6, -2.4] (p 0.021) | -5.5 [-14.3, 0.8] (p 0.091) | -3.0 [-7.8, 2.5] (p 0.278) | -0.025 [-0.053, 0.003] (p 0.068) | -0.060 [-0.107, -0.013] (p 0.009) |
| Mature | Disease-only XGBoost | -24.6 [-37.5, -9.4] (p 0.004) | -8.9 [-20.6, -1.4] (p 0.031) | -8.1 [-12.4, -3.2] (p 0.003) | -0.076 [-0.117, -0.035] (p <0.001) | -0.127 [-0.191, -0.068] (p <0.001) |
| Mature | Random | -40.1 [-51.1, -25.0] (p <0.001) | -28.4 [-37.9, -20.5] (p <0.001) | -20.5 [-25.8, -14.8] (p <0.001) | -0.254 [-0.292, -0.217] (p <0.001) | -0.226 [-0.303, -0.167] (p <0.001) |

### E2.4 Prespecified Holm family: full − each method, top 10%, test set

| Comparison | Δ top 10% (pp) | p | Holm p |
| --- | --- | --- | --- |
| Full − combined rate | +7.6 [0.8, 14.4] | 0.026 | 0.052 |
| Full − molecule + disease | +1.1 [-4.8, 5.3] | 0.977 | 0.977 |
| Full − drug rate | +15.8 [8.8, 22.4] | <0.001 | <0.001 |
| Full − disease rate | +23.6 [15.3, 30.3] | <0.001 | <0.001 |
| Full − logistic regression (L2) | +26.9 [18.5, 34.5] | <0.001 | <0.001 |
| Full − molecule-only XGBoost | +17.8 [9.8, 24.0] | <0.001 | <0.001 |
| Full − disease-only XGBoost | +22.9 [14.4, 29.7] | <0.001 | <0.001 |

### E2.5 Calibration, mature cohort (observed approval rate 14.1%)

| Method | Brier | Calibration slope | ECE | Mean predicted (%) |
| --- | --- | --- | --- | --- |
| Full model | 0.1013 [0.0884, 0.1143] | 1.001 [0.851, 1.153] | 0.023 [0.020, 0.046] | 13.0 |
| Molecule + disease | 0.0992 [0.0870, 0.1114] | 1.219 [1.035, 1.416] | 0.022 [0.019, 0.045] | 14.2 |
| Combined rate | 0.1068 [0.0941, 0.1194] | 0.982 [0.813, 1.196] | 0.024 [0.020, 0.047] | 15.9 |
| Drug rate | 0.1175 [0.1044, 0.1312] | 0.593 [0.472, 0.738] | 0.051 [0.040, 0.075] | 17.2 |
| Disease rate | 0.1171 [0.1028, 0.1318] | 0.629 [0.471, 0.815] | 0.040 [0.030, 0.059] | 13.9 |
| Logistic regression (L2) | 0.1170 [0.1030, 0.1314] | 1.855 [1.349, 2.369] | 0.032 [0.027, 0.054] | 15.9 |
| Molecule-only XGBoost | 0.1114 [0.0989, 0.1240] | 1.234 [0.987, 1.500] | 0.025 [0.022, 0.048] | 16.5 |
| Disease-only XGBoost | 0.1172 [0.1028, 0.1318] | 1.902 [1.418, 2.435] | 0.049 [0.043, 0.072] | 15.6 |

**Brier differences vs the combined rate** (negative = more accurate than the combined rate):

| Comparison | Δ Brier | p |
| --- | --- | --- |
| Full model − combined | -0.0055 [-0.0105, 0.0000] | 0.052 |
| Molecule + disease − combined | -0.0077 [-0.0123, -0.0028] | 0.003 |
| Drug rate − combined | +0.0106 [0.0063, 0.0153] | <0.001 |
| Disease rate − combined | +0.0102 [0.0050, 0.0155] | <0.001 |
| Logistic regression (L2) − combined | +0.0102 [0.0046, 0.0165] | 0.001 |
| Molecule-only XGBoost − combined | +0.0045 [0.0009, 0.0085] | 0.011 |
| Disease-only XGBoost − combined | +0.0104 [0.0047, 0.0163] | <0.001 |

Approval rates at every top-X% (1–100) and the reliability-curve points are in `validation/e2/results/curves.csv` and `reliability.csv`.

## E3 results: before and after including unresolved programs

**Primary result:** with unresolved programs counted as not approved by May 2026, the full model's top-10% rate falls from 49.1% to 27.5%. Its enrichment over the cohort rate and its advantage over the combined rate change little.

### E3.1 Cohorts (starts 2020–21)

| Cohort | Programs | Drugs | Approved | Approval rate (%) | Unresolved programs |
| --- | --- | --- | --- | --- | --- |
| Before: resolved only | 1,486 | 798 | 210 | 14.1 | 0 |
| After: unresolved added | 2,659 | 1,137 | 210 | 7.9 | 1,173 |
| After, started 2020 | 1,345 | 737 | 93 | 6.9 | 554 |
| After, started 2021 | 1,314 | 719 | 117 | 8.9 | 619 |

### E3.2 Performance before and after

| Method | Top 10% before (%) | Top 10% after (%) | ROC-AUC before | ROC-AUC after | PR-AUC before | PR-AUC after | Top 10% ÷ cohort rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full model | 49.1 [37.4, 59.0] | 27.5 [20.7, 34.7] | 0.789 [0.752, 0.824] | 0.771 [0.733, 0.808] | 0.445 [0.356, 0.536] | 0.274 [0.203, 0.360] | 3.48× → 3.48× |
| Molecule + disease | 51.8 [40.5, 61.4] | 29.0 [21.7, 35.3] | 0.798 [0.760, 0.834] | 0.774 [0.737, 0.810] | 0.464 [0.372, 0.554] | 0.270 [0.195, 0.363] | 3.67× → 3.67× |
| Combined rate | 42.5 [34.0, 53.0] | 22.9 [18.3, 30.5] | 0.754 [0.717, 0.792] | 0.735 [0.698, 0.773] | 0.367 [0.299, 0.453] | 0.219 [0.169, 0.292] | 3.01× → 2.90× |
| Drug rate | 35.3 [25.7, 46.5] | 21.3 [15.3, 28.1] | 0.718 [0.677, 0.758] | 0.709 [0.669, 0.750] | 0.301 [0.245, 0.373] | 0.176 [0.139, 0.230] | 2.50× → 2.70× |
| Disease rate | 31.6 [23.6, 41.0] | 15.0 [9.9, 20.7] | 0.675 [0.635, 0.718] | 0.643 [0.603, 0.685] | 0.251 [0.202, 0.316] | 0.128 [0.102, 0.168] | 2.24× → 1.90× |
| Random | 14.1 [11.9, 16.4] | 7.9 [6.7, 9.2] | 0.500 | 0.500 | 0.141 [0.119, 0.164] | 0.079 [0.067, 0.092] | 1.00× → 1.00× |

**Other selection budgets:**

| Method | Top 5% before | Top 5% after | Top 20% before | Top 20% after | Top 50% before | Top 50% after |
| --- | --- | --- | --- | --- | --- | --- |
| Full model | 61.0 [46.1, 76.7] | 33.1 [23.7, 46.2] | 36.4 [29.9, 43.4] | 21.1 [17.1, 25.7] | 24.2 [20.0, 28.0] | 13.5 [11.2, 15.8] |
| Molecule + disease | 60.6 [46.3, 76.0] | 33.8 [23.6, 45.6] | 38.7 [31.4, 46.1] | 21.0 [16.7, 25.3] | 24.0 [19.8, 28.3] | 13.4 [11.1, 15.9] |
| Combined rate | 54.2 [38.4, 65.7] | 30.8 [20.6, 40.3] | 34.7 [27.5, 41.3] | 19.2 [15.2, 23.3] | 22.1 [18.5, 25.9] | 12.3 [10.3, 14.7] |
| Drug rate | 45.3 [32.4, 56.9] | 29.3 [19.3, 37.8] | 28.4 [22.7, 35.7] | 17.0 [13.3, 21.1] | 21.5 [18.0, 25.5] | 12.1 [9.9, 14.5] |
| Disease rate | 28.1 [18.7, 41.3] | 13.5 [7.6, 20.7] | 28.8 [22.7, 34.8] | 13.6 [10.4, 17.2] | 20.8 [17.4, 24.3] | 11.2 [9.3, 13.4] |
| Random | 14.1 [11.9, 16.4] | 7.9 [6.7, 9.2] | 14.1 [11.9, 16.4] | 7.9 [6.7, 9.2] | 14.1 [11.9, 16.4] | 7.9 [6.7, 9.2] |

### E3.3 Paired differences before and after

| Comparison | Δ top 10% before (pp) | p | Δ top 10% after (pp) | p | Δ ROC-AUC before | p | Δ ROC-AUC after | p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full model − combined rate | +6.6 [-4.0, 14.4] | 0.266 | +4.5 [-1.5, 9.0] | 0.223 (Holm 0.446) | +0.036 [0.004, 0.065] | 0.028 | +0.036 [0.007, 0.066] | 0.021 |
| Molecule + disease − combined rate | +9.3 [-0.8, 16.4] | 0.087 | +6.0 [-0.7, 9.6] | 0.091 | +0.045 [0.015, 0.073] | 0.006 | +0.039 [0.011, 0.068] | 0.009 |
| Full model − molecule + disease | -2.7 [-9.0, 3.8] | 0.475 | -1.5 [-5.1, 3.2] | 0.647 (Holm 0.647) | -0.009 [-0.030, 0.011] | 0.354 | -0.003 [-0.022, 0.016] | 0.748 |
| Drug rate − combined rate | -7.3 [-13.5, -1.3] | 0.019 | -1.6 [-6.2, 1.1] | 0.167 | -0.036 [-0.057, -0.015] | <0.001 | -0.025 [-0.047, -0.005] | 0.018 |
| Disease rate − combined rate | -10.9 [-20.5, -2.6] | 0.017 | -7.9 [-14.3, -3.6] | <0.001 | -0.078 [-0.117, -0.040] | <0.001 | -0.091 [-0.128, -0.054] | <0.001 |

### E3.4 Unresolved programs in each method's top 10% (after; 266 programs)

| Method | Unresolved share of top 10% (%) | Unresolved share of cohort (%) |
| --- | --- | --- |
| Full model | 42.9 | 44.1 |
| Molecule + disease | 43.6 | 44.1 |
| Combined rate | 45.5 | 44.1 |
| Drug rate | 39.1 | 44.1 |
| Disease rate | 51.9 | 44.1 |

## E4 results: generalization

**Primary result:** on molecules not seen in training, the full model's top-10% rate is 44.4% against a cohort rate of 21.5%. Its difference from the combined rate is +5.6 [-14.8, 32.4] pp. No subgroup difference survives Holm correction.

### E4.1 Subgroups (test set, starts 2020+)

| Subgroup | Programs | Drugs | Approved | Approval rate (%) |
| --- | --- | --- | --- | --- |
| Molecule: Seen | 2,367 | 922 | 566 | 23.9 |
| Molecule: Unseen | 270 | 215 | 58 | 21.5 |
| Drug ID: Seen | 2,270 | 846 | 521 | 23.0 |
| Drug ID: Unseen | 367 | 291 | 103 | 28.1 |
| Initial phase 1 | 376 | 292 | 54 | 14.4 |
| Initial phase 2 | 614 | 469 | 133 | 21.7 |
| Initial phase 3 | 406 | 304 | 138 | 34.0 |
| Initial phase 4 | 629 | 359 | 162 | 25.8 |
| Initial other | 612 | 375 | 137 | 22.4 |
| New drug ID, known molecule (exploratory) | 122 | 83 | 47 | 38.5 |

### E4.2 Top-10% approval rate within each subgroup (%), 95% CI

| Subgroup | Full | MD | Combined rate | Drug rate | Disease rate | Random |
| --- | --- | --- | --- | --- | --- | --- |
| Molecule: Seen | 67.6 [60.6, 77.1] | 68.3 [60.9, 76.6] | 60.4 [52.2, 67.6] | 51.3 [43.2, 61.3] | 44.5 [38.0, 51.4] | 23.9 |
| Molecule: Unseen | 44.4 [27.5, 69.2] | 25.9 [11.2, 47.8] | 38.9 [23.1, 58.0] | 25.7 [18.3, 34.6] | 37.0 [19.5, 54.9] | 21.5 |
| Drug ID: Seen | 66.1 [57.4, 75.3] | 66.1 [58.5, 74.0] | 61.2 [52.6, 68.7] | 53.1 [43.7, 62.7] | 43.7 [36.9, 50.6] | 23.0 |
| Drug ID: Unseen | 70.0 [51.3, 86.7] | 64.6 [39.5, 86.8] | 44.6 [24.0, 61.4] | 28.1 [22.6, 33.8] | 44.6 [24.0, 61.4] | 28.1 |
| Initial phase 1 | 50.5 [32.6, 72.1] | 49.5 [30.2, 71.8] | 37.2 [16.4, 60.6] | 23.9 [7.3, 44.7] | 46.0 [27.6, 63.1] | 14.4 |
| Initial phase 2 | 54.4 [41.7, 71.8] | 50.5 [39.1, 68.1] | 57.0 [44.3, 69.7] | 50.5 [34.6, 66.4] | 44.0 [32.2, 57.1] | 21.7 |
| Initial phase 3 | 82.8 [70.4, 97.1] | 90.1 [77.9, 97.5] | 82.8 [67.3, 92.5] | 72.9 [57.6, 87.8] | 57.6 [41.8, 72.7] | 34.0 |
| Initial phase 4 | 77.9 [66.0, 90.4] | 74.7 [63.3, 85.1] | 63.5 [49.8, 77.9] | 60.4 [46.0, 73.2] | 42.3 [30.5, 56.4] | 25.8 |
| Initial other | 57.2 [41.9, 70.8] | 55.6 [40.6, 71.2] | 50.7 [37.9, 64.8] | 50.7 [35.6, 65.4] | 30.7 [21.1, 44.4] | 22.4 |
| New drug ID, known molecule (exploratory) | 83.6 [63.2, 100.0] | 83.6 [62.1, 100.0] | 50.8 [15.8, 80.0] | 38.5 [28.6, 49.2] | 50.8 [15.8, 80.0] | 38.5 |

### E4.3 ROC-AUC within each subgroup, 95% CI

| Subgroup | Full | MD | Combined rate | Drug rate | Disease rate |
| --- | --- | --- | --- | --- | --- |
| Molecule: Seen | 0.778 [0.751, 0.803] | 0.780 [0.754, 0.805] | 0.759 [0.732, 0.785] | 0.730 [0.699, 0.758] | 0.660 [0.631, 0.687] |
| Molecule: Unseen | 0.708 [0.619, 0.787] | 0.703 [0.618, 0.774] | 0.678 [0.588, 0.762] | 0.554 [0.500, 0.619] | 0.652 [0.564, 0.735] |
| Drug ID: Seen | 0.781 [0.751, 0.808] | 0.782 [0.754, 0.807] | 0.768 [0.740, 0.795] | 0.739 [0.706, 0.768] | 0.664 [0.636, 0.692] |
| Drug ID: Unseen | 0.714 [0.643, 0.781] | 0.711 [0.636, 0.775] | 0.625 [0.550, 0.691] | 0.500 [0.500, 0.500] | 0.625 [0.550, 0.691] |
| Initial phase 1 | 0.755 [0.669, 0.834] | 0.775 [0.698, 0.844] | 0.727 [0.642, 0.805] | 0.634 [0.547, 0.723] | 0.760 [0.686, 0.825] |
| Initial phase 2 | 0.722 [0.668, 0.770] | 0.713 [0.657, 0.762] | 0.735 [0.681, 0.787] | 0.689 [0.633, 0.743] | 0.677 [0.624, 0.728] |
| Initial phase 3 | 0.779 [0.726, 0.831] | 0.804 [0.754, 0.853] | 0.743 [0.687, 0.795] | 0.733 [0.678, 0.785] | 0.630 [0.565, 0.695] |
| Initial phase 4 | 0.817 [0.774, 0.855] | 0.802 [0.754, 0.842] | 0.783 [0.735, 0.825] | 0.767 [0.715, 0.812] | 0.648 [0.596, 0.698] |
| Initial other | 0.769 [0.720, 0.814] | 0.777 [0.729, 0.823] | 0.778 [0.732, 0.820] | 0.743 [0.691, 0.791] | 0.641 [0.591, 0.690] |
| New drug ID, known molecule (exploratory) | 0.755 [0.651, 0.846] | 0.742 [0.615, 0.851] | 0.578 [0.457, 0.694] | 0.500 [0.500, 0.500] | 0.578 [0.457, 0.694] |

### E4.4 Learned comparators within each subgroup (point estimates)

| Subgroup | Logistic regression: top 10% (%) / ROC-AUC | Molecule-only XGBoost | Disease-only XGBoost |
| --- | --- | --- | --- |
| Molecule: Seen | 41.8 / 0.656 | 49.0 / 0.725 | 45.5 / 0.657 |
| Molecule: Unseen | 33.3 / 0.637 | 37.0 / 0.665 | 29.6 / 0.644 |
| Drug ID: Seen | 40.5 / 0.662 | 47.8 / 0.727 | 43.4 / 0.659 |
| Drug ID: Unseen | 40.1 / 0.593 | 65.2 / 0.687 | 35.0 / 0.626 |
| Initial phase 1 | 26.6 / 0.633 | 26.6 / 0.630 | 42.0 / 0.734 |
| Initial phase 2 | 38.1 / 0.620 | 45.6 / 0.689 | 44.0 / 0.662 |
| Initial phase 3 | 59.1 / 0.678 | 68.0 / 0.739 | 60.6 / 0.631 |
| Initial phase 4 | 46.1 / 0.696 | 58.8 / 0.764 | 44.4 / 0.655 |
| Initial other | 42.5 / 0.666 | 42.7 / 0.733 | 39.4 / 0.654 |
| New drug ID, known molecule (exploratory) | 50.8 / 0.550 | 83.6 / 0.728 | 41.0 / 0.575 |

### E4.5 Paired differences vs the combined rate

| Subgroup | Comparison | Δ top 10% (pp) | p | Holm p | Δ ROC-AUC | p |
| --- | --- | --- | --- | --- | --- | --- |
| Molecule: Seen | Full model − combined | +7.2 [1.4, 16.0] | 0.025 | 0.200 | +0.018 [-0.003, 0.040] | 0.090 |
| Molecule: Seen | Molecule + disease − combined | +7.9 [2.1, 15.0] | 0.008 | — | +0.021 [0.000, 0.042] | 0.048 |
| Molecule: Unseen | Full model − combined | +5.6 [-14.8, 32.4] | 0.491 | 1.000 | +0.030 [-0.060, 0.112] | 0.446 |
| Molecule: Unseen | Molecule + disease − combined | -13.0 [-33.9, 11.1] | 0.351 | — | +0.025 [-0.064, 0.120] | 0.612 |
| Drug ID: Seen | Full model − combined | +4.8 [-1.9, 12.4] | 0.154 | 0.770 | +0.012 [-0.010, 0.033] | 0.291 |
| Drug ID: Seen | Molecule + disease − combined | +4.8 [-1.1, 11.6] | 0.114 | — | +0.014 [-0.007, 0.034] | 0.221 |
| Drug ID: Unseen | Full model − combined | +25.5 [5.3, 48.3] | 0.017 | 0.153 | +0.090 [0.016, 0.161] | 0.014 |
| Drug ID: Unseen | Molecule + disease − combined | +20.0 [-0.6, 44.9] | 0.068 | — | +0.087 [0.012, 0.160] | 0.029 |
| Initial phase 1 | Full model − combined | +13.3 [0.0, 32.1] | 0.075 | 0.450 | +0.028 [-0.055, 0.115] | 0.486 |
| Initial phase 1 | Molecule + disease − combined | +12.2 [-2.7, 29.3] | 0.115 | — | +0.048 [-0.016, 0.111] | 0.131 |
| Initial phase 2 | Full model − combined | -2.6 [-13.7, 12.6] | 0.956 | 1.000 | -0.013 [-0.057, 0.028] | 0.525 |
| Initial phase 2 | Molecule + disease − combined | -6.5 [-16.7, 8.6] | 0.525 | — | -0.022 [-0.069, 0.025] | 0.343 |
| Initial phase 3 | Full model − combined | +0.0 [-12.3, 19.4] | 0.680 | 1.000 | +0.036 [-0.005, 0.079] | 0.086 |
| Initial phase 3 | Molecule + disease − combined | +7.4 [-5.0, 22.0] | 0.299 | — | +0.061 [0.021, 0.099] | 0.002 |
| Initial phase 4 | Full model − combined | +14.4 [1.6, 28.3] | 0.032 | 0.224 | +0.034 [-0.003, 0.069] | 0.073 |
| Initial phase 4 | Molecule + disease − combined | +11.2 [-1.6, 22.6] | 0.085 | — | +0.019 [-0.022, 0.059] | 0.347 |
| Initial other | Full model − combined | +6.5 [-10.5, 19.9] | 0.516 | 1.000 | -0.010 [-0.045, 0.027] | 0.626 |
| Initial other | Molecule + disease − combined | +4.9 [-9.4, 18.6] | 0.499 | — | -0.001 [-0.036, 0.034] | 0.981 |
| New drug ID, known molecule (exploratory) | Full model − combined | +32.8 [0.0, 72.1] | 0.052 | — | +0.178 [0.062, 0.306] | 0.003 |
| New drug ID, known molecule (exploratory) | Molecule + disease − combined | +32.8 [6.4, 72.6] | 0.031 | — | +0.165 [0.046, 0.288] | 0.003 |

### E4.6 Difference-in-differences (exploratory)

(full − combined | unseen) − (full − combined | seen):

| Unseen defined by | Metric | Difference-in-differences | p |
| --- | --- | --- | --- |
| Molecule | Top 10% (pp) | -1.6 [-24.4, 25.3] | 0.983 |
| Molecule | ROC-AUC | +0.012 [-0.073, 0.096] | 0.742 |
| Drug ID | Top 10% (pp) | +20.6 [0.8, 43.5] | 0.042 |
| Drug ID | ROC-AUC | +0.078 [0.003, 0.155] | 0.043 |

### E4.7 Composition of the global top 10% (264 of 2,637 programs), % of programs

| Group | Whole test set | Top 10%: full | Top 10%: MD | Top 10%: combined rate |
| --- | --- | --- | --- | --- |
| Molecule: Seen | 89.8 (2367) | 97.0 (256) | 96.2 (254) | 98.5 (260) |
| Molecule: Unseen | 10.2 (270) | 3.0 (8) | 3.8 (10) | 1.5 (4) |
| Drug ID: Seen | 86.1 (2270) | 87.9 (232) | 87.1 (230) | 98.5 (260) |
| Drug ID: Unseen | 13.9 (367) | 12.1 (32) | 12.9 (34) | 1.5 (4) |
| Initial phase: Phase 1 | 14.3 (376) | 11.7 (31) | 12.5 (33) | 14.4 (38) |
| Initial phase: Phase 2 | 23.3 (614) | 24.6 (65) | 23.1 (61) | 25.4 (67) |
| Initial phase: Phase 3 | 15.4 (406) | 18.6 (49) | 20.1 (53) | 19.3 (51) |
| Initial phase: Phase 4 | 23.9 (629) | 25.4 (67) | 24.6 (65) | 20.8 (55) |
| Initial phase: Other | 23.2 (612) | 19.7 (52) | 19.7 (52) | 20.1 (53) |

## Deviations and limitations
- **D1, D2:** no FDA approval dates. Labels reflect current FDA labels, so E1 uses trial-completion buffers and cannot exclude approvals that came more than T years after the last trial.
- **D3, D4:** the prior-approval baseline (E2) and the prior-approval strata (E4) were not run.
- **D5:** no feature-removal model. The molecule + disease model is the answer to approval-related feature leakage.
- **D6, D7:** the expanded label audit (E5) and the disease-prioritization re-test (E6) were dropped.
- **D8:** the actual-completion proxy (terminal status, completion ≤ last update) is not checked against ClinicalTrials.gov.
- **D9:** trial dates and phases are registry values as of 2026.
- **D10:** B = 2,000 bootstrap resamples (the manuscript used 1,000).
- **D11:** E3 Part A (inactivity thresholds) was dropped after its gate failed.
- **E1 control:** matched on size only. Restricted sets have a lower approval rate (≈ 12% vs 16%) and older start years (median 2010–2012 vs 2014) than the subsamples.
- **S0-1:** `analysis/cluster_ci/manuscript_notes.md` quotes pre-release models. The manuscript's numbers match the released models.
- **S0-2:** "4,190 diseases" counts distinct indication strings (1,967 distinct ICD-10 code sets).
- **S3-1:** the released pipelines score in a batch-dependent way. The published predictions reproduce only when the test set is scored as one batch.
- **E4 exploratory subgroup:** "new drug ID, known molecule" was defined after seeing the results.

**Sources:**
- `validation/PROTOCOL.md` (frozen design, tag `validation-protocol-v1`);
- `validation/DEVIATIONS.md`;
- `validation/e1`–`e4/results/*.csv`;
- `validation/CLAIMS.md`;
- `validation/figures/summary.pdf`.

Generated by `validation/summary/make_report.py`.
