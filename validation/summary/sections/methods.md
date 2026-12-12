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
