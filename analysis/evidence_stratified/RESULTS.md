# Model gap by historical disease evidence: results

**Hypothesis:** our approval-trained model beats strongly masked TxGNN by more on diseases with fewer known
therapeutic relationships.

**Result: not supported.** The gap does not grow as evidence falls: Low minus High is -0.086 [-0.394, +0.312], the
opposite direction to the hypothesis. The CI is too wide to rule out an effect in either direction, so this is an
inconclusive test, not evidence that no effect exists.

"Ours" below is the molecule+disease model (`repro/models/molecule_disease.pkl`). The full model is covered in
[its own section](#full-model-molecule-disease-target-pathway-admet).

## Performance by evidence level

Pooled within-drug AUROC with drug-level bootstrap 95% CIs (1,000 replicates, resampled jointly across levels).
Evidence is the number of distinct non-evaluated drugs with a KG indication edge to any of the disease's TxGNN nodes.

| Evidence | Count range | Rows | Disease sets | Eligible drugs | Comparisons | Approval rate |
|---|---|---|---|---|---|---|
| Low | 0 | 322 | 181 | 51 | 247 | 0.34 |
| Medium | 1-4 | 153 | 92 | 23 | 45 | 0.36 |
| High | 5+ | 148 | 82 | 15 | 35 | 0.45 |
| All (no stratifying) | | 623 | 355 | 146 | 785 | 0.37 |

| Evidence | Ours | Masked TxGNN | Disease prior |
|---|---|---|---|
| Low | 0.682 [0.604, 0.783] | 0.640 [0.469, 0.733] | 0.603 [0.476, 0.758] |
| Medium | 0.778 [0.562, 0.920] | 0.489 [0.320, 0.714] | 0.622 [0.479, 0.821] |
| High | 0.686 [0.433, 0.913] | 0.557 [0.355, 0.768] | 0.571 [0.333, 0.786] |
| All | 0.709 [0.644, 0.774] | 0.589 [0.508, 0.660] | 0.641 [0.573, 0.726] |

| Evidence | Ours - TxGNN | Ours - prior | TxGNN - prior |
|---|---|---|---|
| Low | +0.043 [-0.098, +0.272] | +0.079 [-0.049, +0.162] | +0.036 [-0.244, +0.214] |
| Medium | +0.289 [-0.071, +0.512] | +0.156 [-0.133, +0.364] | -0.133 [-0.342, +0.081] |
| High | +0.129 [-0.185, +0.400] | +0.114 [-0.159, +0.439] | -0.014 [-0.294, +0.274] |
| All | +0.120 [+0.003, +0.244] | +0.068 [-0.010, +0.147] | -0.052 [-0.176, +0.068] |

Within-level eligibility keeps only 327 of the 785 comparisons, because a drug needs an approved and a failed row
in the same level. Comparisons that span two levels drop out.

## Does the gap vary across levels?

G is ours minus TxGNN. Tests use 10,000 replicates.

| Test | Estimate | 95% CI | p |
|---|---|---|---|
| **Primary: G(Low) - G(High)** | -0.086 | [-0.394, +0.312] | one-sided 0.66; two-sided 0.68 |
| Any difference across the 3 levels (Wald, df 2) | chi-square 2.38 | | 0.30 |
| Replicates with G(Low) > G(Medium) > G(High) | 4.4% | | |

The one-sided p is for the hypothesised direction. Bootstrap p-values come from the tail shares of the replicate
distribution, so they are approximate.

## Sensitivity

**Using all 785 comparisons.** Each comparison is grouped by how many of its two diseases have any evidence, so no
comparisons are lost:

| Group | Drugs | Comparisons | Ours - TxGNN |
|---|---|---|---|
| Both diseases zero | 51 | 247 | +0.043 [-0.091, +0.258] |
| One disease zero | 106 | 374 | +0.118 [+0.012, +0.227] |
| Neither disease zero | 57 | 164 | +0.241 [+0.042, +0.395] |

- Both zero minus neither zero: -0.198 [-0.392, +0.080], two-sided p = 0.17.
- Gap slope per log1p evidence: +0.069 [-0.048, +0.156]. The hypothesis predicts a negative slope.
  Adjusted for the approved-minus-failed evidence difference: +0.066 [-0.050, +0.153].

This is the best-powered view. It points the opposite way from the hypothesis, though its CIs also include zero.

**Stratified re-runs of Low minus High:**

| Variant | G(Low) - G(High) | 95% CI | Comparisons (L/M/H) |
|---|---|---|---|
| Primary | -0.086 | [-0.394, +0.312] | 247 / 45 / 35 |
| Cuts 0 / 1-3 / 4+ | -0.092 | [-0.369, +0.267] | 247 / 34 / 41 |
| Cuts 0 / 1-7 / 8+ | -0.138 | [-0.436, +0.249] | 247 / 53 / 25 |
| Mean count per node, not union | -0.277 | [-0.580, +0.122] | 247 / 45 / 36 |
| Exact ICD match only | -0.162 | [-0.529, +0.231] | 115 / 19 / 17 |
| Exclude only the 146 eligible drugs' edges | -0.094 | [-0.346, +0.272] | 215 / 66 / 42 |
| Max over nodes for TxGNN score | -0.049 | [-0.420, +0.382] | 247 / 45 / 35 |
| Without dapagliflozin | -0.006 | [-0.336, +0.367] | 184 / 43 / 35 |
| Equal weight per drug | +0.029 | [-0.315, +0.392] | same as primary |
| Single-node rows only | +0.135 | [-0.314, +0.761] | 91 / 8 / 8 |

No variant has a CI that excludes zero. Two estimates are positive, the direction the hypothesis predicts: the
equal-weight one (about zero) and the single-node one (only 8 comparisons each in Medium and High).

The omnibus test was never significant. Its lowest p was 0.056, for TxGNN max over nodes, among 10
omnibus tests with no multiplicity correction.

## Reading these results

- **One drug has a large effect on the Low gap.** Dapagliflozin supplies 26% of Low comparisons, and TxGNN beats our
  model on it (0.762 vs 0.571). Without it the Low gap rises from +0.043 to +0.122, and Low minus High goes to about
  zero. Removing it does not produce the hypothesised pattern. See `influence.csv`.
- **Power is low.** The primary CI spans about 0.7 AUROC units, and Medium and High have 45 and 35 comparisons.
  A real effect of moderate size could easily go undetected.
- **Evidence is linked to approval.** The approval rate rises from 0.34 to 0.45 across levels, and the approved
  disease is the higher-evidence one in 40% of comparisons (the failed one in 26%). The levels therefore differ
  in more than evidence.
- **Zero evidence is ambiguous.** It can mean an under-studied disease, or a disease that is poorly mapped or lacks a
  listed indication. 52% of rows are at zero.
- **Masked TxGNN is a floor.** Strong masking removes edges from a model trained with them. Its prototype step also
  still reads unmasked disease degrees, so evidence is not fully hidden from it.
- **The disease mapping is unvalidated** and has known errors (see `../txgnn_comparison/SUMMARY.md`).

## Deviations and disclosures

- **Levels are not tertiles.** The 33rd percentile of the counts is 0, so tertiles cannot be formed. Low is exactly
  zero; Medium and High split the positive counts at their median (4).
- **The analysis is post hoc, and I saw outcomes before finalising.** While sizing candidate cuts, I saw unadjusted
  AUCs by level, including these three cuts. The primary cut comes from a rule that uses counts only, and the
  alternatives are reported above.
- **Two checks were added after seeing results:** the dapagliflozin removal and the equal-weight analysis, prompted
  by the skewed Low CI. They were not in the approved plan.

## Full model (molecule, disease, target, pathway, ADMET)

**Result: also not supported.** Low minus High is -0.062 [-0.380, +0.319] (one-sided p = 0.63). The full model
performs the same as molecule+disease overall (-0.001 [-0.036, +0.031]), so the conclusion does not change.

Same rows, levels and methods as above; predictions come from `runs_repro/abl_mdtpa`, with no retraining.

| Evidence | Eligible drugs | Comparisons | Full model | Full - TxGNN | Full - prior | Full - molecule+disease |
|---|---|---|---|---|---|---|
| Low (0) | 51 | 247 | 0.678 [0.602, 0.757] | +0.038 [-0.083, +0.216] | +0.075 [-0.083, +0.175] | -0.004 [-0.069, +0.041] |
| Medium (1-4) | 23 | 45 | 0.844 [0.655, 0.951] | +0.356 [+0.062, +0.550] | +0.222 [-0.088, +0.406] | +0.067 [-0.081, +0.245] |
| High (5+) | 15 | 35 | 0.657 [0.409, 0.857] | +0.100 [-0.250, +0.393] | +0.086 [-0.184, +0.371] | -0.029 [-0.214, +0.154] |
| All | 146 | 785 | 0.708 [0.652, 0.766] | +0.118 [+0.013, +0.233] | +0.066 [-0.022, +0.155] | -0.001 [-0.036, +0.031] |

| Test of G = full - TxGNN | Estimate | 95% CI | p |
|---|---|---|---|
| **Primary: G(Low) - G(High)** | -0.062 | [-0.380, +0.319] | one-sided 0.63; two-sided 0.74 |
| Any difference across the 3 levels (Wald, df 2) | chi-square 5.29 | | 0.071 |
| Replicates with G(Low) > G(Medium) > G(High) | 1.8% | | |
| Both diseases zero minus neither zero (all 785) | -0.227 | [-0.404, +0.022] | two-sided 0.073 |
| Gap slope per log1p evidence (all 785) | +0.058 | [-0.047, +0.142] | one-sided 0.86 |

- **Medium stands out, not Low.** Any variation comes from a Medium peak resting on 45 comparisons, and it is not the
  hypothesised trend. Across the sensitivity variants the omnibus p ranges from 0.07 to 0.17, except 0.017 for cuts
  0 / 1-3 / 4+, uncorrected across many tests. That cut's Low minus High is still -0.071 [-0.351, +0.274].
- **Sensitivity variants.** Low minus High stays non-significant in all of them, and its CI always includes zero.
  It is positive only for single-node rows (+0.418 [-0.141, +0.899], 8 comparisons each in Medium and High), equal
  weight per drug (+0.070 [-0.294, +0.445]) and without dapagliflozin (+0.001 [-0.328, +0.362]).
- **Dapagliflozin** again matters: full model 0.619 vs TxGNN 0.762, and the Low gap is +0.101 without it.
- **Alignment control.** `runs_repro/abl_md` through the same alignment gives Spearman 0.999 against the scores used
  above, with AUROC 0.705 vs 0.709. A difference of that size is therefore within alignment and source noise.
- **Duplicate rows.** 11 of the 623 rows have duplicate test records. The first is kept, as `build_pairs.py` does;
  averaging them changes 6 scores and no result.
- **Prediction version.** `runs/abl_mdtpa` and `runs_repro/abl_mdtpa` differ (Spearman 0.94 on test rows). The
  repro version is used because it matches the molecule+disease model's source. The older version gives the same
  primary answer: -0.094 [-0.399, +0.300]; its omnibus p is 0.043. That run was a one-off check and is not saved.

Numbers: `results.csv`, `tests.csv`, `sensitivity.csv`, and `full_model_*.csv` for the full model. Method: `README.md`.
