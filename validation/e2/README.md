# E2: Stronger baselines

**Protocol:** `validation/PROTOCOL.md` §1.2–1.7 and §2 (E2). **Sub-plan:** `validation/plans/E2_stronger_baselines.md`.

**Cohorts:**
- the temporal test set (starts 2020+; 2,637 programs, 1,137 drugs, 624 approved);
- the mature test (starts 2020–21; 1,486 programs, 798 drugs, 210 approved; re-ranked within it).

**Statistics:**
- CIs: 95% drug-cluster bootstrap, B = 2,000, seed 0. One set of resamples is shared by every method, so differences are paired.
- Holm family: full model minus each other method, top 10%, test set.

## Order of operations (audit trail)
1. **Strongest baseline chosen on training-period CV only** (`strongest_baseline.py`; no test data loaded). The CV mean top-10% approval rates were:
   - combined **48.5%**
   - drug rate 40.9%
   - disease rate 34.8%
   
   → **combined rate**. Committed in `1025f2a` before any test metric.
2. **Logistic regression** (`train_logreg.py`): L2, on the released MD features. C was chosen by drug-grouped 5-fold CV; CV AUROC is flat at about 0.60 for every C from 1e-4 to 100, and C = 0.01 was chosen.
3. **Calibrators for molecule-only and disease-only** (`calibrate_xgb.py`): the procedure was first checked by refitting the MD calibrator, which reproduces the shipped probabilities exactly (max |Δ| = 0).
4. **Harness gate** (`run.py:gate`): with the manuscript's settings, `validation/harness.py` reproduces all 1,200 frozen Fig 3 curve points and all 48 comparisons (estimates, CIs and p) **exactly**, in both cohorts.
5. **Evaluation** (`run.py`) and **figures** (`plot.py`).

## Results

### Top-10% approval rate (primary endpoint)
| Method | Test (2020+) | Mature (2020–21) |
|---|---|---|
| Full model | **67.0%** | 49.1% |
| Molecule + disease | 65.9% | **51.8%** |
| Historical combined rate (strongest baseline) | 59.4% | 42.5% |
| Historical drug rate | 51.2% | 35.3% |
| Molecule-only XGBoost | 49.2% | 37.0% |
| Disease-only XGBoost | 44.1% | 33.6% |
| Historical disease rate | 43.4% | 31.6% |
| Logistic regression (L2, MD features) | 40.1% | 28.3% |
| Random | 23.7% | 14.1% |

### Paired differences, top 10% (percentage points)
| Comparison | Test | Mature |
|---|---|---|
| **Full − combined** (primary) | **+7.6 [0.8, 14.4], p = 0.026, Holm p = 0.052** | +6.6 [−4.0, 14.4], p = 0.27 |
| Full − drug rate (manuscript headline) | +15.8 [8.8, 22.4], Holm p < 0.001 | +13.9 [3.7, 21.9], p = 0.010 |
| Full − molecule-only XGBoost | +17.8 [9.8, 24.1], Holm p < 0.001 | +12.1 [2.9, 21.0], p = 0.013 |
| Full − disease-only XGBoost | +22.9 [14.4, 29.7], Holm p < 0.001 | +15.5 [6.6, 26.0], p < 0.001 |
| Full − logistic regression | +26.9 [18.5, 34.5], Holm p < 0.001 | +20.9 [10.2, 31.1], p < 0.001 |
| Full − molecule + disease | +1.1 [−4.8, 5.3], p = 0.98 | −2.7 [−9.0, 3.9], p = 0.48 |
| MD − combined (secondary) | +6.4 [1.1, 13.4], p = 0.018 | +9.3 [−0.8, 16.4], p = 0.087 |

### Secondary metrics
- **Discrimination (test):**
  - ROC-AUC: full 0.771, MD 0.773, combined 0.753. Full − combined +0.019 [−0.002, 0.038], p = 0.065.
  - PR-AUC: full 0.559, combined 0.485. Full − combined +0.074 [0.035, 0.108], p < 0.001.
- **Other budgets (full − combined, test):**
  - top 5%: +14.4 [4.5, 24.6], p = 0.003
  - top 20%: +3.2 [−1.1, 6.9], p = 0.18
  - top 50%: +0.8 [−0.9, 2.3], p = 0.38
- **Brier score (mature cohort):**

  | Method | Brier | Calibration slope | ECE |
  |---|---|---|---|
  | MD | 0.0992 | 1.22 | 0.022 |
  | Full | 0.1013 | 1.00 | 0.023 |
  | Combined | 0.1068 | 0.98 | 0.024 |
  | Drug rate | 0.1175 | — | — |
  | Disease rate | 0.1171 | — | — |

  Against the combined rate:
  - full −0.0055 [−0.0105, 0.0000], p = 0.052;
  - MD −0.0077 [−0.0123, −0.0028], p = 0.003.

## Interpretation
1. **The headline gap shrinks by about half against the strongest prespecified baseline.**
   - Combining the drug and disease historical rates (59.4%) recovers about half of the full model's advantage over the drug rate alone.
   - The full model's remaining advantage, +7.6 pp, is significant before correction but not after Holm correction (p = 0.052). It is not significant in the more mature 2020–21 cohort.
2. **The advantage is concentrated in the very top of the ranking.**
   - At the top 5% the gap over the combined rate is larger (+14.4 pp, p = 0.003).
   - By the top 20% it is not distinguishable from zero.
   - PR-AUC, which weights the top of the ranking, favors the models clearly. ROC-AUC does not.
3. **The learned single-group and linear comparators are all well below the models.**
   - Disease-only XGBoost performs like the disease rate, and molecule-only XGBoost like the drug rate.
   - L2 logistic regression on the same MD features is the weakest method.
   - ⇒ The models' gain comes from combining molecule and disease non-linearly, not from either feature set alone, and not from a linear fit.
4. **Full and MD are indistinguishable** on every endpoint, which is consistent with the manuscript. MD has the best Brier score and is the only model whose Brier advantage over the combined rate is significant.

## Readout for each manuscript claim (PROTOCOL §1.7)
| Claim | Verdict | Reason |
|---|---|---|
| "Top-10% programs: +15.8 pp over historical drug rates (67.0% vs 51.2%)" (Abstract, Results, Fig 1) | **Qualify** | The number reproduces exactly. Against the prespecified strongest baseline (combined rate) the effect is +7.6 pp [0.8, 14.4], less than half of 15.8, and Holm p = 0.052. Not significant in the 2020–21 cohort. |
| "Statistically significant improvements over both [individual] rates at the top 5, 10, 20%" | Supported (as worded) | Holds against the individual rates. Against the combined rate it holds only at 5% and 10%. |
| "Both models more accurate probability estimates than historical approval rates" (Brier) | Supported vs the individual rates; **qualify** vs the combined rate | Full vs combined p = 0.052; MD vs combined p = 0.003. |
| ROC-AUC 0.771 / 0.773 | Supported (reproduced) | Not distinguishable from the combined rate (Δ +0.019, p = 0.065). |
| "Full and MD perform similarly" | Supported | Δ top-10% +1.1 [−4.8, 5.3]. |

**Suggested manuscript change:** report the combined drug + disease historical rate as the main comparator (59.4%). State the effect as +7.6 pp [0.8, 14.4], or 1.13 times the combined rate's approval rate. Report the drug-rate comparison as secondary. Mention that the advantage is largest at the smallest budgets (top 5%) and not significant in the 2020–21 cohort.

## Files
- **`predictions/`:**
  - `scores_test.parquet`: every method's score and calibrated probability for each test program;
  - `logreg_md.parquet`;
  - `xgb_single_group.parquet`.
- **`results/`:**
  - `levels.csv`, `differences.csv` (with the Holm family and `p_holm`), `curves.csv`;
  - `calibration.csv`, `calibration_differences.csv`, `reliability.csv`;
  - `logreg_cv.csv`.
- **`figures/`:**
  - `e2_top10` (a), `e2_differences` (b), `e2_curves` (c), `e2_calibration` (d), `e2_discrimination` (e);
  - each as PNG and PDF.
- **Rerun:**
  ```
  strongest_baseline.py → train_logreg.py → calibrate_xgb.py → run.py → plot.py
  ```
  Each with `PYTHONDONTWRITEBYTECODE=1 uv run python validation/e2/<script>`. The whole chain takes about 10 minutes.
