# E2: Stronger baselines (sub-plan)

**Question:** do the released full and MD models still rank programs better than the strongest simple alternatives, when everything is evaluated on the same cohort with the same endpoints?

**Built here for reuse:** E2 also builds the shared evaluation harness (S2) that E1, E3 and E4 use.

**Frozen rules:** `validation/PROTOCOL.md` §1.2–1.6 and §2 (E2). Nothing in this plan changes them.

---

## What already exists (checked)
| Method | Existing artifact | Reuse? |
|---|---|---|
| Full, MD | `repro/results/{full,molecule_disease}_predictions.parquet` | **Yes.** These are the released models, reproduced in S0. |
| Molecule-only XGBoost | `repro/results/molecule_predictions.parquet` (same as `runs_repro/abl_molecule`) | **Yes.** Same split and config; reproduced bit-for-bit in S0. |
| Disease-only XGBoost | `repro/results/disease_predictions.parquet` | **Yes**, for the same reasons. |
| Drug, disease and combined rates | `analysis/baseline_incremental_value/core.py:baselines()` | **Yes.** Refit on the 11,497 training programs (M = 1), as in Fig 3. |
| Logistic regression | `runs_repro/logreg_abl_md` (AUROC 0.657) | **No.** It came from the older `dsm` feature pipeline, with a fixed C=1 and no tuning. That breaks protocol §1.2, which requires L2 with C chosen on training only. It is retrained (below). |

## Steps

### 1. Pick the strongest baseline: before any test metric (`validation/e2/strongest_baseline.py`)
- **Data:** the training-period programs only (`repro` train + validation, 11,497 rows). No test row is loaded. The script asserts this.
- **CV:** 5-fold `StratifiedKFold`, seed 0. In each fold, refit `core.baselines(train_fold, val_fold, M=1, grouped=False)`.
- **Score:** top-10% approval rate on the held-out fold, with fractional ties (`core.metrics_weighted`), averaged over the folds.
- **Rule:** choose the best of drug, disease and combined; if the best two are within 1.0 pp, choose combined.
- **Output:** `e2/strongest_baseline.json` (the choice, the per-fold values, the rule).
- **Commit this file on its own** before step 4 runs, so the git history shows the baseline was chosen before any test result was seen.

### 2. Retrain the logistic-regression comparator (`validation/e2/train_logreg.py`)
- **Features:** the MD feature pipeline exactly as in `repro`: `repro/src/features.py:FeaturePipeline`, with molecule and disease groups and 50 components per group. It is imported read-only and writes nothing into `repro/`.
- **Model:** `StandardScaler` → `LogisticRegression(penalty="l2", solver="lbfgs", class_weight="balanced", max_iter=5000)`.
- **Choosing C:**
  - candidates: {1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100};
  - inner 5-fold `StratifiedGroupKFold` grouped by drug, seed 0, over the 11,497 training programs;
  - the feature pipeline is refit inside each fold;
  - criterion: mean AUROC.
- **Final fit:** the pipeline and the classifier on all 11,497 training programs, then score the test set.
- **Output:** `e2/predictions/logreg_md.parquet`, plus `e2/results/logreg_cv.csv` (AUROC for each C).

### 3. Calibration for the probability metrics (mature test only)
- **Models:** full and MD use their Platt calibrators, refit with `repro/src/calibration.py:fit_calibrator` as `analysis/brier_comparison/run.py` already does (it checks that MD's refit reproduces the shipped calibrator). Molecule-only and disease-only get the same 5-fold out-of-fold Platt fit on training. Logistic regression gets Platt on its own out-of-fold training scores.
- **Historical rates:** their values are already probabilities. For the combined rate, the sigmoid of its logit output is used.

### 4. Shared harness (`validation/harness.py`; reused by E1, E3 and E4)
- **`Scores` table:** one row per `candidate_id`, with `label`, `drug`, `start_year` and one column per method.
  - Asserts there are no NaNs and that every method shares the same candidate set.
- **`topx(y, s, pct)`:** approval rate in the top X% with fractional ties. It wraps `core.metrics_weighted` and `run_selection.curve`, so the numbers are the same as Fig 3.
- **`evaluate(scores, methods, ref, pcts=(5, 10, 20, 50), B=2000, seed=0, mature_probs=None)`:**
  - **levels:** top-X% rates, AUROC and PR-AUC, with drug-cluster bootstrap CIs;
  - **paired differences:** each method vs `ref`, with CIs and two-sided p;
  - **calibration:** Brier, calibration slope and ECE (10 equal-frequency bins) on the mature test, when calibrated probabilities are supplied;
  - **multiplicity:** a Holm-adjusted p within the family passed in;
  - **resampling:** one set of drug resamples (`analysis/common.py` draw logic) shared by every method;
  - `subgroup=` mask: re-ranks within the subgroup (for E4).
- **Harness gate (must pass before step 5):** with B = 1,000, seed 0, and the Fig 3 methods, `evaluate` must reproduce the frozen `fig3 .../data/curves.csv` and `comparisons.csv` at 5, 10, 20 and 50% exactly. That covers 67.0%, 51.2%, 15.8 pp [8.5, 22.0] and the p-values, in both the full test and the 2020–21 cohorts.

### 5. Evaluation (`validation/e2/run.py`)
- **Methods:** full, MD, combined, drug rate, disease rate, logistic regression (MD features), molecule-only XGBoost, disease-only XGBoost, random.
- **Cohorts:** test (2,637), and the mature test (1,486), re-ranked within it.
- **Reference:** the strongest baseline from step 1. Full minus each other method on top-10% in the test set forms the Holm family.
- **Outputs:**
  - `e2/predictions/scores_test.parquet` (every method's score for each `candidate_id`; calibrated columns for the mature test);
  - `e2/results/levels.csv`, `differences.csv` and `curves.csv` (approval rate at 1–100%);
  - `e2/results/calibration.csv`;
  - `e2/README.md` (numbers, interpretation, and the readout category for each claim).

### 6. Figures (`validation/e2/plot.py` → `e2/figures/`)
- **(a) Forest plot:** top-10% approval rate with 95% CI for every method, sorted, the strongest baseline highlighted, random as a dashed line. Test set and mature test side by side.
- **(b) Difference forest:** full and MD minus each comparator (pp, CI). Holm-significant comparisons are marked; zero is a reference line.
- **(c) Selection curves:** approval rate against the top X% (1–100) for every method, with the 5/10/20/50 points marked (extends the Fig 3 curve).
- **(d) Calibration panel (mature test):** Brier with CI for each method, plus reliability curves for full, MD and the strongest baseline.
- **(e) Discrimination:** AUROC and PR-AUC with CIs for each method.
- **Style:** colors are fixed per method in `validation/plot_style.py`.

## Readout (pre-specified; PROTOCOL §1.7)
- **Primary:** full minus the strongest baseline on top-10% in the test set.
- **The manuscript's claim:** +15.8 pp over the drug rate. If the strongest baseline turns out to be the combined rate, the effect is expected to be smaller (the frozen Fig 3 supplement shows combined at 59.4%, a gap of +7.6 pp [0.5, 14.1], p = 0.034 with B = 1,000 and no correction). The claim is then classed by the §1.7 rules.
- **Secondary:** whether the learned comparators (logistic regression, molecule-only, disease-only) come close to full or MD. A disease-only XGBoost near the full model would mean the ranking is mostly driven by the disease.

## Guards and checks
- Step 1 never loads the test set (asserted). The baseline choice is committed before step 5 runs.
- The harness gate (step 4) reproduces Fig 3 exactly.
- Every method's score table covers the same 2,637 `candidate_id`s, with no NaNs.
- Nothing is written into `repro/`: the git status of `repro/` is checked to be empty at the end.

## Run cost
- The baseline CV takes seconds.
- Choosing C for logistic regression takes about 35 fits on 50-dimension features, which is a few minutes.
- Calibrating molecule-only and disease-only takes 10 XGBoost fits, a few minutes.
- The bootstrap (B = 2,000 × 9 methods × 2 cohorts) takes about a minute.

## Deliverables
`validation/e2/{strongest_baseline.py, train_logreg.py, run.py, plot.py, README.md, strongest_baseline.json, predictions/, results/, figures/}` and `validation/harness.py`, in two commits:
1. the strongest-baseline choice, on its own;
2. everything else.
