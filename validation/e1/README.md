# E1: Temporal leakage sensitivity

**Protocol:** `validation/PROTOCOL.md` §2 (E1). **Sub-plan:** `validation/plans/E1_temporal_leakage.md`.

**Question:** if training is limited to programs whose outcome was very likely already settled at the 2019 cutoff, do the models rank 2020+ programs as well as models trained on random training subsets of the same size?

**Primary model:** molecule + disease (MD). The full model is reported alongside.

## What was done
1. **Restricted training sets** (`build_sets.py`):
   - R_T, for T ∈ {2, 3, 5}: training programs whose every trial has an actual completion date (proxy, DEVIATIONS D8) at least T years before 2019-12-31.
   - Controls: 20 random subsets of the full training set per T, matched in size only, as you decided before any result.
2. **Training gate:** the training code (`repro/src/train.py:fit_model`, imported read-only) reproduces the released MD and full predictions **bit for bit** on the original split.
3. **Training** (`fit_models.py`): 126 models (MD and full × (3 restricted + 60 subsamples)), with the fixed config and each training set's own 10% early-stopping slice. Took 0.9 minutes.
4. **Evaluation** (`run.py`):
   - Every model scored the same 2,637 test programs.
   - The combined rate was refit on each restricted set.
   - Paired drug-cluster bootstrap with B = 2,000. The Holm family is restricted model vs the combined rate refit on the same data, for T = 2, 3, 5, per model.

## Training sets
| | Full | T = 2 | T = 3 | T = 5 |
|---|---|---|---|---|
| Programs | 11,497 | 4,611 | 3,760 | 2,304 |
| Approved | 1,845 (16.0%) | 547 (11.9%) | 456 (12.1%) | 284 (12.3%) |
| Median start year | 2014 | 2012 | 2011 | 2010 |

- 3,255 programs have at least one trial without an actual completion date; the rest are removed for finishing too close to the cutoff.
- **Selection is not neutral:** approved programs are excluded more often, because they keep running trials. So the restricted sets have a lower approval rate and are older than the size-matched controls (~16%, median 2014).

## Results: top-10% approval rate, starts 2020+ (2,637 programs)
| | T = 2 | T = 3 | T = 5 |
|---|---|---|---|
| **MD, restricted** | **51.2%** | **42.5%** | **35.5%** |
| MD, size-matched subsamples: mean [2.5–97.5%] | 52.2% [46.3, 57.4] | 49.6% [37.5, 58.8] | 44.0% [33.4, 55.0] |
| Restricted − subsample mean | −1.0 (within) | −7.2 (within) | −8.5 (within) |
| Full, restricted | 42.0% | 41.3% | 33.0% |
| Full, size-matched subsamples: mean [2.5–97.5%] | 54.3% [45.7, 61.3] | 51.5% [42.5, 59.0] | 45.3% [34.6, 52.6] |
| Restricted − subsample mean | −12.3 (**below**) | −10.1 (**below**) | −12.3 (**below**) |
| Combined rate, refit on the restricted set | 44.0% | 42.4% | 41.4% |
| MD restricted − combined (Holm p) | +7.2 [1.1, 14.0] (0.060) | +0.1 [−6.3, 7.0] (0.94) | −5.9 [−14.0, 1.4] (0.24) |
| Full restricted − combined (Holm p) | −2.0 [−8.0, 6.0] (1.00) | −1.1 [−7.6, 6.0] (1.00) | −8.5 [−15.1, −1.3] (0.054) |

**Reference points:** the full-data models reach 65.9% (MD) and 67.0% (full); the combined rate fit on full data reaches 59.4%.

**Secondary results:**
- **ROC-AUC, MD restricted vs the subsample band:** within at T = 2 and 5, below at T = 3 (0.627 vs [0.629, 0.705]).
- **Mature cohort (2020–21):**
  - MD is below the band at T = 2 (top 10%: 32.3% vs [33.0, 40.7]) and within at T = 3 and 5.
  - Full is below at T = 2 and 5.
- Figures: `figures/e1_leakage_test`, `figures/e1_leakage_mature`, `figures/e1_attrition`.

## Interpretation
1. **Primary readout, as prespecified: met.**
   - The restricted MD model falls inside the size-matched band at every buffer on the primary endpoint.
   - So there is no evidence that outcome leakage, beyond the effect of a smaller training set, drives MD's top-10% performance.
2. **But the test is weak, and the direction is consistently unfavorable.**
   - The bands are wide (about ±5–10 pp), and restricted MD sits below the band's mean at every buffer (−1.0, −7.2, −8.5 pp).
   - The full model falls below the band at every buffer (about −10 to −12 pp).
   - Restricted sets also differ from the controls in approval rate (12% vs 16%) and era (median 2010–2012 vs 2014). Any shortfall can therefore come from leakage, from fewer approved examples, or from older data; this design can't separate them.
3. **The models need data volume.**
   - Training-set size alone costs a lot: MD trained on 4,611 random programs averages 52.2%, against 65.9% with all 11,497.
   - On settled-only training data, the models no longer clearly beat the combined historical rate refit on the same data: MD +7.2 pp at T = 2 (Holm p = 0.06), about 0 at T = 3, −5.9 at T = 5.
   - The simple rate degrades much less as the data shrink.
4. **Full vs MD:** the full model loses more under restriction than MD does. That is consistent with MD being the more robust choice when leakage is a concern. The design can't attribute the extra loss to the current-release Open Targets features (D5).

## Readout for each manuscript claim (PROTOCOL §1.7)
| Claim | Verdict | Reason |
|---|---|---|
| Temporal holdout shows generalization to later-started programs (Results; Discussion) | **Qualify** | The prespecified leakage test is passed for MD (within the band at every T), but with consistently lower point estimates and a confounded control. Report E1 as a sensitivity analysis and keep the existing limitation that historical label snapshots aren't reconstructed. |
| Model advantage over historical rates (top 10%) | **Qualify** | When trained only on programs settled before the cutoff, the advantage over the combined rate (refit on the same data) shrinks to ≤ +7 pp and is not Holm-significant at any buffer. |
| "Much of the predictive value is available from molecule + disease" (Discussion) | Supported | MD is the more robust model under restriction. |

**Suggested manuscript text:** "In a sensitivity analysis restricting training to programs whose trials had all completed at least 2, 3 or 5 years before the temporal cutoff, the molecule + disease model performed within the range of models trained on random training subsets of the same size. However, performance was lower than with the full training set, primarily because of the smaller training set, and the advantage over historical approval rates was no longer significant."

## Limitations
- **D2:** post-cutoff approvals with trials completed more than T years earlier can't be excluded (no approval dates).
- **D8:** the actual-completion proxy (terminal status, completion ≤ last update) isn't checked against ClinicalTrials.gov.
- **D9:** completion and last-update dates are 2026 values, not what the registry showed at the time.
- **Control matched on size only** (your decision): the approval-rate and era differences are reported above but not adjusted for.
- **No probability metrics** in E1, by protocol.

## Files
- **`sets/membership.parquet`:** which training program is in which set, plus `all_actual` and `max_completion`.
- **`predictions/`:** 126 files, `{set}_{md|full}.parquet` (raw test scores), plus `progress.log`.
- **`results/`:**
  - `attrition.csv`
  - `levels.csv` (restricted, full-data and combined_R_T, with CIs)
  - `differences.csv` (with the Holm family and `p_holm`)
  - `subsample_band.csv` (all 20 subsample values per cell)
- **`figures/`:** `e1_leakage_test`, `e1_leakage_mature`, `e1_attrition`, each as PNG and PDF.
- **Rerun:**
  ```
  build_sets.py → fit_models.py → run.py → plot.py
  ```
  Each with `PYTHONDONTWRITEBYTECODE=1 uv run python validation/e1/<script>`. The whole chain takes about 2 minutes.
