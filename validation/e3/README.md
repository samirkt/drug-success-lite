# E3: Outcome definition robustness

**Protocol:** `validation/PROTOCOL.md` §2 (E3).

- **Part A (inactivity thresholds of 2, 3 and 5 years): dropped** by the user's decision, before any result. The protocol's gate failed: the 2-year rule, recomputed from the current trial file, does not reproduce the current labels (DEVIATIONS D11).
- **Part B, below:** unresolved programs added back.

## Part B: adding the unresolved 2020–2021 programs

**Question:** the cohort keeps only resolved programs. Because programs that resolve quickly tend to be approvals, the recent years are enriched for approvals. Does the models' ranking still hold when the still-unresolved programs are put back, with the endpoint "approved by May 2026"?

**What was done** (`run.py`):
- **Cohort.** The cohort was rebuilt with repro's own code (`canonical_frame`), with Ongoing programs kept as not approved, so the same structure and ICD-10 filters and the same temporal split apply.
  - Gate: the standard rebuild reproduces the frozen test set exactly (IDs and labels).
- **Scores.** Frozen models, no retraining. The combined, drug and disease rates are refit on the unchanged training data.
  - Gate: on the resolved programs every score equals E2's exactly.
  - The released models score in a batch-dependent way (DEVIATIONS S3-1), so the added programs are scored as a separate batch.
- **Evaluation.** Programs that started in 2020–2021, each cohort ranked on its own. Drug-cluster paired bootstrap, B = 2,000.
  - Holm family (prespecified): full − combined and full − MD, top 10%, expanded cohort.

### Cohorts
| | Programs | Drugs | Approved | Approval rate | Unresolved |
|---|---|---|---|---|---|
| Resolved only | 1,486 | 798 | 210 | 14.1% | 0 |
| With unresolved added | 2,659 | 1,137 | 210 | 7.9% | 1,173 (44%) |
| … started 2020 | 1,345 | 737 | 93 | 6.9% | 554 |
| … started 2021 | 1,314 | 719 | 117 | 8.9% | 619 |

### Results
**Approval rate among the top 10%, and ROC-AUC (95% CI):**

| Method | Top 10%, resolved | Top 10%, with unresolved | Gain over random, resolved → with unresolved | ROC-AUC, resolved | ROC-AUC, with unresolved |
|---|---|---|---|---|---|
| Full model | 49.1% | 27.5% | 3.5× → 3.5× | 0.789 | 0.771 |
| Molecule + disease | 51.8% | 29.0% | 3.7× → 3.7× | 0.798 | 0.774 |
| Combined rate (strongest baseline) | 42.5% | 22.9% | 3.0× → 2.9× | 0.754 | 0.735 |
| Drug rate | 35.3% | 21.3% | 2.5× → 2.7× | 0.718 | 0.709 |
| Disease rate | 31.6% | 15.0% | 2.2× → 1.9× | 0.675 | 0.643 |
| Random | 14.1% | 7.9% | | 0.5 | 0.5 |

**Paired differences:**

| Comparison | Top 10% (pp), resolved | Top 10% (pp), with unresolved | ROC-AUC, resolved | ROC-AUC, with unresolved |
|---|---|---|---|---|
| Full − combined | +6.6 [−4.0, 14.4], p = 0.27 | **+4.5 [−1.5, 9.0], p = 0.22, Holm 0.45** | +0.036 [0.004, 0.065], p = 0.028 | +0.036 [0.007, 0.066], p = 0.021 |
| MD − combined | +9.3 [−0.8, 16.4], p = 0.087 | +6.0 [−0.7, 9.7], p = 0.091 | +0.045, p = 0.006 | +0.039, p = 0.009 |
| Full − MD | −2.7 [−9.0, 3.9], p = 0.48 | **−1.5 [−5.1, 3.2], p = 0.65, Holm 0.65** | −0.009 | −0.003 |

**Unresolved share of each top 10% (266 programs):**
- full 42.9%; MD 43.6%; combined 45.5%; drug rate 39.1%; disease rate 51.9%;
- 44.1% across the whole cohort.

The models do not push unresolved programs out of their top picks. Those programs look like the rest of the cohort to the models.

**Figures:**
- `figures/e3_resolved_vs_expanded`: top 10% and ROC-AUC bars;
- `figures/e3_differences`: paired differences;
- `figures/e3_curves`: approval rate vs top X%.

### Interpretation
1. **Absolute approval rates are much lower once unresolved programs count.**
   - With unresolved programs counted as not approved by May 2026, the full model's top 10% is 27.5% approved, not 49.1%.
   - That is a lower bound: about 43% of the top-ranked programs are still unresolved and some will be approved.
   - The "approval rate among the top-ranked programs" is therefore a rate among resolved programs, and the manuscript should say so wherever absolute rates for recent cohorts are quoted.
2. **Relative enrichment is unchanged.**
   - The top 10% is about 3.5 times the cohort approval rate in both versions (MD 3.7×).
   - ROC-AUC falls only about 0.02 for every method.
   - Restricting the cohort to resolved programs inflates absolute rates, but it does not create the ranking signal.
3. **Advantage over the combined rate:**
   - The ROC-AUC advantage holds (+0.036 in both cohorts, p ≈ 0.02, unadjusted).
   - The top-10% advantage stays positive (+4.5 pp) but is not significant in either cohort.
   - This matches E2's 2020–2021 result (+6.6, not significant).
4. **The full model and MD are indistinguishable** in both cohorts.

### Readout (PROTOCOL §1.7)
| Claim | Verdict | Reason |
|---|---|---|
| Top-ranked programs are enriched for approval (ranking signal) | Supported | The gain over random (about 3.5×) and ROC-AUC (0.77) hold with unresolved programs included. |
| Absolute top-10% approval rates for recent programs | **Qualify** | They are rates among resolved programs. Counting unresolved programs as not approved by May 2026 roughly halves them (2020–21: 49% → 28%). |
| Advantage over historical rates, top 10%, 2020–21 starts | **Qualify** | Positive point estimates in both cohorts; CIs include 0 (as in E2's mature cohort). |
| MD performs as well as the full model | Supported | −1.5 pp [−5.1, 3.2] with unresolved programs added. |

**Suggested text:** "When programs still unresolved in May 2026 were included as not approved, approval rates among the top-ranked 2020–2021 programs fell (top 10%: 49% → 28%), but enrichment over the cohort rate was unchanged (3.5×) and discrimination was similar (ROC-AUC 0.79 → 0.77)."

### Limitations
- **Labels of unresolved programs:** the endpoint is "approved by May 2026". Unresolved programs are not known failures, and their labels come from the same NDC plus LLM check as everywhere else, with no extra audit (D6).
- **Probability metrics** (Brier, calibration) are not reported here. The calibrators were fit on resolved programs, so miscalibration on the expanded cohort is expected by construction.

## Files
- `run.py`: gates, scoring and evaluation. Writes `predictions/scores_test_with_ongoing.parquet` (every test-period program, including all unresolved ones, with a `resolved` flag) and `results/{cohorts,levels,differences,curves,top10_composition}.csv`.
- `plot.py`: figures from the result files.
- **Rerun:** `PYTHONDONTWRITEBYTECODE=1 uv run python validation/e3/run.py && … plot.py`. Takes about 1 minute.
