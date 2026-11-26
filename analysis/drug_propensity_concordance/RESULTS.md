# Does similarity predict same-indication approval beyond a drug's track record?

```
uv run python analysis/drug_propensity_concordance/run.py          # ~52 min: 1,000 draws/replicates; 500 per sensitivity row
uv run python analysis/drug_propensity_concordance/run.py --quick  # ~9 min
uv run python analysis/drug_propensity_concordance/plots.py
```

This is a retrospective association study. It uses no new data, no training and no temporal split. It builds on `analysis/similarity_concordance/` and imports its cohort, pair builder, FE solver and mechanism helpers unchanged.

## Answer

**Yes, with a caveat on strength.** After controlling for both the disease's approval rate and each molecule's approval history in other, non-equivalent diseases, close analogues (T ≥ 0.4) trialled for the same disease still share approval more often than expected.

- **Partner approval.** Given one approved molecule, its analogue is approved 47.1% of the time against 28.7% expected, a **lift of 1.64× [1.13, 2.24]**. Before drug adjustment the lift was 1.82×.
- **Label correlation.** φ excess is **+0.154 [−0.035, +0.325]**, down from +0.177.
- **Calibration rules out drug-level propensity as the full explanation.** Synthetic worlds where only drug-level quality drives outcomes were tuned to have histories like the real data. None of them produces an association this large (fig 4).
- **Strength is modest.** The adjustment removes only 10–15% of the effect. The effect rests on 886 pairs: 609 distinct molecule pairs across 275 diseases. Under the most conservative clustering, φ's CI includes 0 while the lift's does not. The disease-equal estimates point the same way but are inconclusive.

## Method

### Drug-level history
- **Units.** For each (molecule m, disease d) unit, A_md is the number of approvals and N_md the number of indications of m in diseases **not equivalent to d**. Equivalent means sharing ≥ 1 ICD-10 code, taking the union of each disease's codes.
  - Example: "lymphoma" is not history for "lymphoma, follicular".
  - Equivalence removes 3,538 indications from history and affects 20% of cohort units.
- **History pool.** History counts all 13,904 units, single-outcome diseases included.
- **Smoothing.** An empirical-Bayes beta-binomial prior was fitted over molecules' full histories (π = 0.180, κ = 3.87). The smoothed rate is r = (A + κπ) / (N + κ).
- **Coverage.**
  - 9.8% of cohort units have no other-disease history (they get r = π); 75% have N ≥ 3.
  - Mean r is 0.25 for units approved in this disease and 0.15 for failed ones.
  - Close analogues' histories are correlated: corr(r_i, r_j) = 0.22 at T ≥ 0.4, against 0.02 at T < 0.3.

### Three nested nulls
All three are evaluated on the same 204,972 within-disease pairs, which match `similarity_concordance`.

1. **Unadjusted.** Labels are permuted across all cohort units, ignoring disease.
2. **Disease-adjusted.** Labels are permuted within each disease, as in `similarity_concordance`.
3. **Drug + disease-adjusted.** Each disease keeps exactly its a_d approvals, drawn with odds exp(β·logit r + γ·log(1+N)). This is the conditional-logit null (Fisher's noncentral hypergeometric).
   - β is fitted by exact conditional likelihood: β = 0.89 per unit logit r, and γ ≈ 0.02.
   - The log-likelihood rises from −3,797 to −3,403.
   - β re-fitted on 200 resampled disease sets lies in [0.83, 0.96].
   - With β = 0 this null is null 2. That equivalence is asserted in code.

Each null supplies E[y] per unit and E[y_i·y_j] per pair: analytically for nulls 1 and 2, and from 2,000 exact draws for null 3. Every expected statistic is a weighted sum of these values. Observed minus expected is therefore recomputed inside each bootstrap replicate, rather than being an observed CI shifted by a fixed null mean.

### Statistics at T ≥ 0.4, and by similarity bin
- **φ:** label correlation over ordered pairs, observed minus its expectation under the null.
- **P(partner approved | approved anchor):** observed vs expected, reported as a lift.
- **Residual correlation ρₑ:** Σ[(y_i − p_i)(y_j − p_j) − cov₀] / Σ√(v_i v_j). Its expectation is 0 under the null.
- **Similarity trend:** a disease-FE slope of the normalised residual product on T.
- **Concordance and approved-end share:** kept for continuity with `similarity_concordance`, which showed the two cancel each other.

### Inference
- p-values are two-sided and come from 1,000 null draws, with a floor of 0.001.
- **CIs are the union of three cluster bootstraps:** diseases, molecules, and both together (pair weight = disease multiplicity × the two molecules' multiplicities).
- The two-way bootstrap is the widest and sets almost every interval. Both the disease and the molecule are repeated, so this is the honest choice, but it is somewhat conservative.
- **Read the permutation p-values as conditional on the design.** They treat units as exchangeable within a disease, so they ignore the same analogue pair recurring across diseases. Where p and the CI disagree, the CI is the better guide.

## Main table: T ≥ 0.4

There are 886 pairs: 609 distinct molecule pairs, 654 molecules and 275 diseases. Each cell shows the value, its 95% CI (union of the three bootstraps) and the permutation p. "Expected" is under that row's null.

**Pair-weighted**

| Null | φ observed − expected | P(partner approved \| approved): obs / exp | Lift | ρₑ | FE slope on T |
|---|---|---|---|---|---|
| Unadjusted | 0.250 − 0.000 = **+0.251** [0.049, 0.433], p = 0.001 | 0.471 / 0.214 | **2.20** [1.43, 2.85] | +0.348 [0.083, 0.638] | +0.31 [0.03, 0.64] |
| Disease-adjusted | 0.250 − 0.074 = **+0.177** [−0.025, 0.351], p = 0.001 | 0.471 / 0.259 | **1.82** [1.21, 2.52] | +0.297 [0.012, 0.633] | +0.36 [0.07, 0.75] |
| **Drug + disease-adjusted** | 0.250 − 0.097 = **+0.154** [−0.035, 0.325], p = 0.001 | 0.471 / 0.287 | **1.64** [1.13, 2.24] | +0.244 [−0.025, 0.539] | +0.33 [0.06, 0.68] |

**Disease-equal** (each disease weighs the same)

| Null | φ excess | Lift | ρₑ | FE slope on T |
|---|---|---|---|---|
| Unadjusted | −0.036 [−0.61, 0.54], p = 0.85 | 2.04 [0.57, 3.66], p = 0.04 | +0.30 [−0.50, 1.55] | +1.07 [−0.33, 2.40] |
| Disease-adjusted | +0.201 [−0.28, 0.69], p = 0.03 | 1.80 [0.80, 3.03], p = 0.002 | +0.19 [−0.22, 0.63] | +0.38 [−0.48, 1.14] |
| **Drug + disease-adjusted** | +0.145 [−0.32, 0.60], p = 0.08 | 1.52 [0.73, 2.46], p = 0.008 | +0.17 [−0.32, 0.64], p = 0.19 | +0.41 [−0.56, 1.51] |

- **Molecule-cluster bootstrap alone**, a common and less conservative choice: the drug-adjusted pair-weighted φ excess CI is [0.031, 0.31] and the lift CI is [1.31, 2.2]. The `ci_bd_*` / `ci_bm_*` / `ci_b2_*` columns in `headline.csv` carry each interval separately.
- **Concordance excess stays about 0** under every null (−0.011 [−0.10, 0.07] drug-adjusted). As before, the approved-end share excess (+0.084 [0.03, 0.15]) cancels the partner association.
- **Comparison with `similarity_concordance`.** The disease-null point estimates match its headline: φ 0.250 with null 0.074, partner approval 0.471 against 0.259. That analysis reported φ excess +0.175 with CI [0.038, 0.300], from an observed-φ CI shifted by the null mean and a two-bootstrap union. Here the expectation is re-estimated in every replicate and a two-way bootstrap is added, which widens the interval to [−0.025, 0.351].

## Association against similarity level (fig 1, fig 2; `bins.csv`)

- **The adjusted association rises with similarity.** Drug-adjusted pair-weighted φ excess climbs from 0.00 (T < 0.2) through +0.06 ([.2, .3)), +0.07 ([.3, .4)) and +0.13 to +0.18 (T from 0.4 to 1) to +0.37 for identical fingerprints (27 pairs).
- **The trend is positive.** The residual-product FE slope on T is +0.33 [0.06, 0.68].
- **Bins above 0.4 are individually wide.** Each holds 27–492 pairs, so only the pooled T ≥ 0.4 contrast and the slope are informative.
- **The drug null shifts every bin down slightly and uniformly.** It doesn't change the shape.

## Calibration: could drug-level propensity alone produce this? (fig 4; `calibration.csv`)

The adjustment removes little: 13% of φ excess and 18% of ρₑ. That would also happen if the history measure were simply too noisy to capture drug quality. To tell those two apart, 36 synthetic worlds were generated with **no indication-specific term**:

- **Synthetic outcomes.** Each molecule gets a latent quality, the same in every disease and partly shared with its T ≥ 0.4 analogues. Analogue sharing is λ ∈ {1, 0.5}, history noise σ ∈ {0.25 … 3}, with 3 replicates of each setting.
- **Labelling.** In every disease, the a_d highest-scoring units are approved.
- **Measurement.** Each world goes through the identical pipeline: history, β fit, and all three nulls.

Each world is summarised by two features of its history that can also be measured in the real data:
- β, how strongly history predicts outcome;
- corr(r_i, r_j) for analogues.

| | β | corr(r_i, r_j), T ≥ 0.4 | Disease-null φ excess | Drug-null φ excess | Drug-null lift |
|---|---|---|---|---|---|
| **Real data** | 0.89 | 0.22 | **0.177** | **0.154** | **1.64** |
| 11 worlds with matching history (β ± 0.2, corr ± 0.1): mean | 0.94 | 0.19 | 0.053 | 0.046 | 1.12 |
| Same 11 worlds: max | | | 0.113 | 0.109 | 1.26 |
| Worlds reaching the real drug-null φ | ≥ 1.16 | | | 5 of 36 | |
| Worlds reaching the real drug-null lift | ≥ 1.61 | | | | 1 of 36 |

- **No history-matched world comes close.** Drug-quality-only worlds whose histories look like the real data produce about a third of the observed φ excess, and almost none of the partner-approval lift.
- **Reproducing the observed association needs much more predictive histories.** Only worlds with β ≥ 1.4–1.6 get there, and those histories predict outcome far better than the real one does (β = 0.89).
- **What this means.** Under this confounding model, drug-level propensity explains at most roughly a third of the association, and the rest is indication-specific.
- **This also exposes a limitation:** the adjustment by itself is weak. Even in pure-propensity worlds it removes only 0–30% of the spurious association. "Survives adjustment" is therefore not, on its own, evidence of indication-specific signal. The comparison with the calibration worlds is what carries the conclusion.

## Sensitivity (fig 3; `sensitivity.csv`)

The table is pair-weighted and drug + disease-adjusted (500 draws and replicates per row). The β column is shown where the null was re-fitted.

| Setting | Pairs at T ≥ 0.4 (molecule pairs / diseases) | φ excess | Lift | β |
|---|---|---|---|---|
| Primary | 886 (609 / 275) | +0.154 [−0.03, 0.32] | 1.64 [1.16, 2.27] | 0.89 |
| Exclude T = 1 | 859 | +0.147 | 1.63 [1.12, 2.30] | |
| Exclude same-InChIKey-block pairs | 844 | +0.137 [−0.06, 0.32] | 1.60 [1.06, 2.27] | |
| Molecule = InChIKey block | 831 | +0.136 | 1.58 [1.09, 2.15] | 0.89 |
| Specific diseases only | 773 | +0.142 | 1.63 [1.06, 2.30] | 0.92 |
| Exclude 10 largest diseases | 678 | +0.155 | 1.61 [1.17, 2.23] | 0.88 |
| Train split only | 646 | +0.138 | 1.69 [1.08, 2.48] | 0.89 |
| Disease = identical ICD set | 1,029 | +0.146 [−0.02, 0.30] | 1.68 [1.17, 2.23] | 0.98 |
| Equivalence = same disease key only | 886 | +0.148 | 1.60 [1.14, 2.16] | 1.04 |
| Equivalence = shared 3-character ICD | 886 | +0.157 | 1.67 [1.16, 2.27] | 0.83 |
| Propensity = raw-rate strata | 886 | +0.167 | 1.75 [1.21, 2.41] | |
| Propensity = unsmoothed rate | 886 | +0.165 | 1.71 [1.19, 2.37] | |
| Both molecules N_other ≥ 1 | 709 (439 / 258) | +0.169 | 1.63 [1.12, 2.32] | |
| Both molecules N_other ≥ 3 | 509 (266 / 233) | +0.182 [−0.07, 0.41] | 1.65 [1.06, 2.31] | |
| Neither molecule approved elsewhere | 237 (205 / 91) | +0.081 [−0.24, 0.44] | 1.71 [0.0, 4.3] | |

- **Robust to every specified check.** Removing identical or same-parent molecules, nonspecific diseases, the largest indications or test-period rows, and changing the disease or equivalence definition, all move the drug-adjusted lift by less than 0.1.
- **The propensity model form doesn't drive the result.** Non-parametric strata and the unsmoothed rate adjust *less* than the smoothed logit.
- **Deeper history doesn't shrink the effect.** Restricting to pairs where both molecules have rich history (N ≥ 3) leaves it unchanged or slightly larger. This is the subset where the adjustment is most informative, and it argues against "the adjustment failed for molecules without history."
- **The "neither approved elsewhere" subset is uninformative.** The analogous check in `similarity_concordance` dropped φ to +0.03. Here, with ICD-aware "elsewhere" and 237 pairs, the point estimate is +0.08 and the CI spans −0.24 to +0.44.

## Shared targets (`mechanism.csv`)

The subset is pairs where both molecules have target and pathway annotations: 113,929 pairs, 625 of them at T ≥ 0.4.

| Cell (pair-weighted, drug-adjusted) | Pairs | φ excess | Lift |
|---|---|---|---|
| T < 0.4, no shared target | 109,549 | −0.004 [−0.02, 0.02] | 1.00 [0.89, 1.11] |
| T < 0.4, shared target | 3,755 | +0.110 [0.01, 0.21] | 1.51 [1.21, 1.88] |
| T ≥ 0.4, no shared target | 57 (44 molecule pairs, 30 diseases) | +0.28 [−0.38, 0.95] | 2.10 [0, 9.5] |
| T ≥ 0.4, shared target | 568 | +0.180 [−0.06, 0.39] | 1.66 [1.11, 2.32] |

- **Model with similarity and target terms together** (disease FE, drug-adjusted residual): the T slope is +0.27 [−0.13, 0.77], the shared-target coefficient +0.19 [0.04, 0.40], and the shared-pathway coefficient −0.02 [−0.05, 0.02].
- **A shared target carries indication-specific signal independently of chemistry,** and it survives drug adjustment.
- **Similarity's remaining contribution beyond a shared target is not estimable.** Only 57 similar pairs share no target. So this analysis cannot say whether chemistry adds anything beyond target identity. Read "similarity" here as "similarity, largely through shared target".

## Self-tests (`selftest.csv`, asserted)

1. **Exact sampler.** The conditional sampler matches full enumeration (n = 6, a = 2) to within 0.003. With β = 0 it reproduces the permutation null's expected AA share in every bin to within 0.0005.
2. **Injected indication-specific signal is detected.** The signal was a latent per (analogue neighbourhood, disease), added on top of drug quality. Under the drug null, φ excess is +0.33 [0.11, 0.51] and ρₑ +0.24, p = 0.005.
3. **Pure drug-quality signal is only partly absorbed.** The disease null flags it (ρₑ +0.13, p = 0.005). The drug null reduces ρₑ to +0.08, p = 0.025, which is still detectable. This is the weak-adjustment limitation that the calibration quantifies.
4. **Shuffled real labels are not significant** (p = 0.13–0.97).

## Limitations

- **Association only.** Close analogues share target, sponsor, development era and regulatory precedent. "Indication-specific" here means "not explained by the molecule's record elsewhere". It does not mean caused by chemistry.
- **The propensity measure is incomplete.** History is present-day status across other indications, and it predicts outcome only moderately (β = 0.89). The calibration argument depends on the synthetic confounder's structure: molecule-level quality shared across analogues. A drug-level factor that the other-disease record misses entirely, and that is shared by analogues, would not be captured by either the adjustment or the calibration.
- **Small numbers.** 886 similar pairs come from 609 molecule pairs, and most of the 275 diseases contribute one to three. Every disease-equal estimate is inconclusive, and individual similarity bins above 0.4 are wide.
- **The two kinds of inference diverge.** Permutation p-values ignore the same analogue pair recurring across diseases. The two-way cluster CI accounts for it, and is somewhat conservative. Under that CI, φ excess is not distinguishable from 0, while the partner-approval lift is.
- **Labels are current status.** Failure includes censored, still-ongoing programmes. Target annotations are more complete for approved molecules.
- **Linear probability FE slopes** are used because statsmodels isn't available. Their significance comes from the null draws.

## Files

- `cohort.csv`, `propensity.csv`, `units.parquet`: cohort counts, history diagnostics, and per-unit r and null p.
- `headline.csv`: T ≥ 0.4 statistics for every null and weighting, with the three bootstrap CIs and their union.
- `bins.csv`: every similarity bin (`main`, `dec` and `hl` schemes) under every null.
- `sensitivity.csv`, `mechanism.csv`, `selftest.csv`, `calibration.csv`, `beta_boot.csv`.
- `fig1_adjusted_association_by_similarity.png`: φ excess and ρₑ by similarity bin, under the three nulls and both weightings.
- `fig2_partner_approved.png`: P(partner approved | approved), observed against each null's expectation.
- `fig3_sensitivity_forest.png`: the sensitivity analyses.
- `fig4_propensity_calibration.png`: the history distribution by outcome, and real data against the drug-quality-only worlds.
