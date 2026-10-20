# Bilinear drug × disease interaction — interpretation

**Question.** Does explicitly learning drug–disease interactions add predictive
information beyond independently modelling drug and disease features?

**Answer: no — not detectably on this test set.** The pre-registered primary
endpoint (overall ΔROC-AUC, bilinear − additive) is −0.006 [−0.013, +0.001]:
the CI includes 0 and the point estimate is *negative*. No delta in any subset
has a CI excluding 0.

## Setup (see run.py docstring)
Four PyTorch nets on the production abl_md feature blocks (molecule PCA-50,
disease ICD-SVD-50, taken from the saved `runs/abl_md` pipeline), temporal
split (2,637 test rows), stratified 10% inner-val for early stopping, 5 seeds.
For each seed the additive and bilinear nets start from identical weights
(W zero-initialised; asserted) and see identical batches. CIs: drug-cluster
bootstrap, 1,000 replicates, paired across models.

## Results (test, mean over 5 seeds)

| model | ROC-AUC | PR-AUC | within-drug AUC |
|---|---|---|---|
| drug-only | 0.690 ± 0.009 | 0.390 | 0.500 (by construction) |
| disease-only | 0.650 ± 0.005 | 0.349 | 0.661 [0.606, 0.711] |
| additive | 0.706 ± 0.006 | 0.410 | 0.626 [0.544, 0.698] |
| bilinear | 0.699 ± 0.008 | 0.417 | 0.637 [0.589, 0.685] |

Bilinear − additive (paired, 95% CI):

| subset | ΔROC-AUC | ΔPR-AUC | Δwithin-drug AUC |
|---|---|---|---|
| all (2,637 rows; 212 drugs eligible for within-drug) | −0.006 [−0.013, 0.001] | +0.007 [−0.012, 0.022] | +0.012 [−0.033, 0.070] |
| seen drugs (2,270) | −0.007 [−0.016, 0.000] | +0.010 [−0.012, 0.025] | +0.011 [−0.033, 0.064] |
| unseen drugs (367; 8 eligible drugs) | −0.002 [−0.021, 0.018] | −0.009 [−0.038, 0.021] | +0.053 [−0.025, 0.133] |

Full tables: `results.csv`, `deltas.csv`, `results_table.md`; curves:
`roc_pr.png`.

## Reading it
1. **No overall gain.** Bilinear ROC-AUC is slightly lower (2/5 seeds above
   additive); PR-AUC is slightly higher (4/5 seeds). Both deltas are within
   ±0.01 with CIs spanning 0 — a wash.
2. **Within-drug ranking — where a true interaction must show — gains ~+0.01,
   CI [−0.03, +0.07].** Not distinguishable from zero. Notably, neither the
   additive nor the bilinear net beats the *standalone disease-only* net on
   within-drug AUC (0.661), so the interaction term is not even recovering
   the disease-ranking signal a single-block model already has.
3. **Bilinear overfits fastest.** Best early-stopping epoch averages 8.8 for
   bilinear vs 20.4 for additive, with a higher best inner-val loss (1.058 vs
   1.048). The 1,024 extra interaction parameters fit train-set drug–disease
   idiosyncrasies that don't transfer to later trials.
4. **Not a regularisation artefact.** Sensitivity runs with an extra L2
   penalty on W (`--w-l2 1e-3`, `1e-2`; `*_wl2_*` outputs) give the same
   picture: overall ΔROC −0.006 [−0.013, 0.002] and −0.006 [−0.013, 0.001],
   Δwithin-drug +0.012 in both. (These are robustness checks, not a tuned
   alternative; the primary result is the pre-specified w_l2 = 0 run.)
5. **Unseen drugs** (367 rows; 8 eligible drugs / 38 pairs for within-drug) are
   underpowered; the +0.053 within-drug point estimate has a CI from −0.025 to
   +0.133 and should not be read as a signal.

## Consistency with the XGBoost results (reported as-is, not re-run)
`xgb_reference.csv` collects the existing numbers. The tree-model analogue in
`analysis/interaction_test/` (unconstrained vs interaction-constrained XGB, same
feature construction) gave overall ΔROC +0.009 [−0.009, 0.026] and
Δwithin-drug +0.029 [−0.019, 0.085] — the same verdict: no interaction gain
distinguishable from zero. The production XGB models on these exact inputs
remain stronger in absolute terms (abl_md ROC 0.751 [0.728, 0.771], PR 0.517;
abl_molecule 0.721; abl_disease 0.667) than the small NNs here (additive
0.706), so the NN comparison is a controlled *relative* test, not a
competitive model. The same pattern of disease-only beating the combined model
on within-drug AUC appears for XGB too (xgb_dis 0.662 vs xgb_add 0.635;
abl_disease 0.678 vs abl_md 0.677).

## Bottom line
Within the power of a 2,637-row temporal test set (detectable overall ΔROC
≈ ±0.007, within-drug Δ ≈ ±0.05), explicitly learning a drug × disease
interaction adds no statistically meaningful predictive information beyond
additive drug and disease effects — for neural or tree models. Approval in this
data is explained by drug propensity plus disease propensity; any genuine
interaction is too small to estimate here.

## Caveats
- The NNs are deliberately small and use one fixed, untuned training recipe
  (shared by all four models). This keeps the comparison controlled, but means
  the absolute numbers are below XGB.
- 5 seeds vary init and batch order only; features and inner split are fixed
  (seed 0, as in the abl_* runs).
- Within-drug CIs are wide (212 eligible drugs); a within-drug interaction gain
  smaller than about 0.05 cannot be ruled out.
