# Molecular similarity and approval-outcome concordance within a disease

```
uv run python analysis/similarity_concordance/run.py     # ~21 min: 1,000 permutations and bootstraps; 500 per sensitivity row
uv run python analysis/similarity_concordance/run.py --quick
uv run python analysis/similarity_concordance/plots.py
```

This is a retrospective association study. It collects no new data and trains nothing. Every result below is an association, not evidence that similarity causes shared outcomes.

## Question

When two distinct molecules were trialled for the same disease, are chemically similar pairs more likely to share their FDA approval outcome? Does that hold beyond what the disease's own approval rate predicts?

## Setup

- **Data.** `ours_di.parquet` (14,134 rows), with ECFP4 fingerprints from `features/fingerprints.parquet` (radius 2, 2048 bits).
- **Units.**
  - A molecule is its canonical SMILES. The first block of the InChIKey of the largest fragment is used as a sensitivity check.
  - A disease is the `example_id` suffix.
  - Each (molecule, disease) unit counts as approved if any of its rows is approved. 42 of the 13,904 units had conflicting labels.
- **Cohort.**
  - The cohort is the 727 diseases with at least one approved and at least one failed distinct molecule. They hold 2,555 molecules and **204,972 within-disease pairs**: 6,609 AA, 146,027 FF and 52,336 AF.
  - These counts match `within_disease_feasibility/RESULTS.md` (727 diseases and 52,336 AF pairs), and the script asserts that they do.
  - 721 diseases where every molecule has the same outcome are excluded. They hold 8,911 pairs. In those diseases every pair is trivially concordant, and permuting labels within them carries no information.
- **Similarity is sparse.** 99.2% of pairs have T < 0.3. Only **886 pairs (275 diseases) have T ≥ 0.4**, and 27 have T = 1 with distinct SMILES.
- **Null.** Labels are permuted among the molecules of each disease, so each disease keeps its number of approved molecules.
  - Under this null, a pair in disease d shares its outcome with probability p_d = [a(a−1) + f(f−1)] / [n(n−1)], whatever its similarity. Here n is the number of molecules in the disease, a the number approved and f = n − a the number that failed.
  - The script checks that the permutation mean matches this analytic expectation.
  - p-values are two-sided and permutation-based, with a floor of 0.001.
- **Weighting.**
  - *Pair-weighted*: every pair counts once.
  - *Disease-equal*: each pair has weight 1/(number of pairs in its disease), so every disease contributes equally. This stops neoplasms (8.8% of pairs), covid-19 and type 2 diabetes from dominating.
- **CIs.** These are 95% percentile intervals.
  - Two cluster bootstraps are run. One resamples diseases. The other resamples molecules, weighting each pair by the product of its two molecules' resampling counts.
  - **Every CI reported is the wider of the two (their union).**

### Concordance mixes two effects

Concordance = 1 − (AF share). The AF share depends on two things:

- **(i) Approved-end share.** How many of the bin's pair ends are approved. More approved ends push the bin towards a 50/50 mix and *lower* concordance, even with no association between partners.
- **(ii) Partner association.** Whether one end's outcome predicts the other's. This is measured by the label correlation over ordered pairs in the bin, φ = (4·AA·FF − AF²) / ((2AA + AF)(2FF + AF)).
  - φ is 0 under independence, whatever the approved share.
  - Its null baseline comes from the permutations. Pooling diseases with different approval rates makes the baseline slightly positive pair-weighted and negative disease-equal, because small diseases have a φ null of about −1/(n−1).

The analysis plan specified concordance. The data showed that (i) and (ii) cancel, so both are reported separately alongside it.

## Results

### Main contrast: T ≥ 0.4 compared with T < 0.3

Each value is shown with its permutation-null mean or expectation in brackets, then its 95% CI and permutation p-value. Results for every bin are in `bins.csv`, and for the contrasts in `headline.csv`.

| Statistic | Pair-weighted | Disease-equal |
|---|---|---|
| Concordance at T ≥ 0.4, observed − expected | −0.015 [−0.073, 0.045], p = 0.34 | +0.073 [−0.131, 0.278], p = 0.09 |
| Concordance excess, T ≥ 0.4 minus T < 0.3 | −0.015 [−0.074, 0.040], p = 0.30 | +0.074 [−0.133, 0.281], p = 0.09 |
| Disease-FE slope of concordance on T | −0.24 [−0.34, −0.14], p = 0.001 | +0.05 [−0.32, 0.35], p = 0.57 |
| **Approved-end share at T ≥ 0.4** | **0.295 (0.200): +0.095 [0.044, 0.147], p = 0.001** | 0.456 (0.387): +0.069 [−0.037, 0.175], p = 0.001 |
| **φ at T ≥ 0.4** | **0.250 (null 0.074) [0.111, 0.377], p = 0.001** | −0.036 (null −0.243) [−0.475, 0.447], p = 0.016 |
| φ at T < 0.3 | 0.047 (null 0.049), p = 0.001 † | −0.140 (null −0.132), p = 0.002 † |
| P(partner approved \| approved), T ≥ 0.4 | 0.471 (0.259): lift 1.82× [1.41, 2.24], p = 0.001 | 0.437 (0.242): lift 1.80× [1.11, 2.52], p = 0.001 |
| P(partner failed \| failed), T ≥ 0.4 | 0.779 (0.815) | 0.527 (0.521) |

† The φ difference from the null is tiny (−0.002 and −0.008). The bin holds 99% of pairs, so even a sub-percent deviation reaches significance.

**What this shows:**

1. **No support for the concordance hypothesis as stated.**
   - Similar pairs share an outcome no more often than the disease base rate predicts. Pair-weighted, the T ≥ 0.4 excess is −1.5 points, with a CI of ±6 points.
   - The pair-weighted disease-FE slope is significantly *negative*. That slope is driven by the bulk of near-zero-similarity pairs, not by similar ones. The lowest decile (T < 0.036, 20k pairs) shows excess concordance of +0.053 [0.032, 0.072]. These pairs probably set very different kinds of molecule against each other: small or inorganic compounds against peptides and large molecules.
   - Across the deciles from T = 0.06 to 1, the excess is within ±0.015 of zero (`bins.csv`, `scheme == "dec"`).
2. **Similar pairs carry more approved molecules than chance.**
   - Pair-weighted, about 29.5% of the ends of high-similarity pairs are approved, against 20% expected. Approved drugs, in other words, more often have a close analogue trialled for the same disease.
   - This lowers concordance mechanically (fig 2B).
3. **Beyond that, similar partners' outcomes are positively associated.**
   - Pair-weighted, φ at T ≥ 0.4 is 0.25 against a null of 0.07.
   - Given an approved molecule, a close analogue in the same disease is approved about 1.8× as often as the disease rate predicts.
   - This is the part of the data that matches the hypothesis. Concordance hides it, because effect 2 cancels it out.
4. **The disease-equal results point the same way but are inconclusive.** φ is +0.20 above its null, but the CI is [−0.23, +0.69]. Only 886 high-similarity pairs are spread across 275 diseases, most of which contribute one to three pairs.

### Sensitivity (`sensitivity.csv`, fig 5)

These rows use 500 permutations and 500 bootstrap replicates each. Every row below is pair-weighted and shows the φ excess at T ≥ 0.4 over its null mean, with the CI shifted by that null mean.

| Setting | Pairs, T ≥ 0.4 | φ excess | Approved-end share excess | Concordance excess (T ≥ 0.4 minus T < 0.3) |
|---|---|---|---|---|
| Primary | 886 | +0.175 [0.038, 0.300] | +0.094 [0.050, 0.147] | −0.015 [−0.075, 0.038] |
| Exclude T = 1 | 859 | +0.168 [0.036, 0.297] | +0.094 | −0.018 |
| Exclude same-InChIKey-block pairs | 844 | +0.159 [0.028, 0.283] | +0.094 | −0.022 |
| Molecule = InChIKey block | 831 | +0.163 [0.021, 0.279] | +0.093 | −0.020 |
| Specific diseases only (no `NON_SPECIFIC`) | 773 | +0.165 [0.034, 0.309] | +0.095 | −0.023 |
| Exclude the 10 largest diseases | 678 | +0.177 [0.036, 0.308] | +0.105 | −0.008 |
| Train split only | 646 | +0.161 [0.003, 0.299] | +0.103 | −0.035 |
| Disease = identical ICD set | 1,029 | +0.167 [0.048, 0.280] | +0.111 | −0.031 |
| **Exclude molecules approved for another disease** | 182 | **+0.030 [−0.25, 0.27], p = 0.31** | +0.044 [−0.02, 0.13] | −0.040 |

- **Robust to the specified checks.** Removing identical or near-identical molecules, nonspecific disease labels, the largest indications, test-period rows, or switching to another disease definition leaves both the approved-share and φ effects essentially unchanged. The concordance null result is also unchanged.
- **Drug-level propensity is a live alternative explanation.**
  - Drop every molecule that is approved for some other disease, and the φ excess falls from 0.17 to 0.03, which is not significant. This subset removes most approved molecules and keeps only 182 similar pairs, so it is underpowered, not a clean negative.
  - A second check uses each molecule's approval rate in other diseases, r. The pair-level expected concordance from it is q = r_i·r_j + (1 − r_i)(1 − r_j). Adding q to the concordance model on the 158,657 pairs where both molecules appear in another disease shrinks the negative T slope from −0.22 to −0.13 [−0.22, −0.04].
  - q itself is strongly associated with concordance: 0.42 pair-weighted and 0.56 disease-equal, both p = 0.001.
- **What the propensity checks mean.** A meaningful part of "similar drugs share outcomes" may be "the same kinds of drug succeed everywhere": molecules with a good track record in other indications, of which close analogues are often members. This analysis cannot separate chemistry from track record.

### Mechanism (`mechanism.csv`, fig 6)

- **Coverage.** The mechanism subset is the pairs where both molecules have `drug_targets` (UniProt) and `reactome_pathway_ids`: 113,929 pairs, or 56% of the total.
  - Target data is more complete for approved units (85.7%) than for failed ones (80.0%).
  - The two kinds of data overlap heavily. 568 of the 625 covered pairs with T ≥ 0.4 share a target, and 619 share a pathway. T and target Jaccard similarity correlate at 0.39.

Results by target-sharing and similarity cell, pair-weighted:

| Cell | Pairs | P(partner approved \| approved), excess over null | φ (null) |
|---|---|---|---|
| T < 0.4, no shared target | 109,549 | +0.004 [−0.017, 0.024] | 0.040 (0.044) |
| **T < 0.4, shared target** | 3,755 | **+0.144 [0.084, 0.206]** | **0.182 (0.072), p = 0.001** |
| T ≥ 0.4, no shared target | 57 | +0.29 [−0.19, 0.75] | 0.358 (0.045), p = 0.03 |
| T ≥ 0.4, shared target | 568 | +0.246 [0.116, 0.362] | 0.293 (0.081), p = 0.001 |

- **Shared targets carry outcome association independently of chemistry.** Chemically *dissimilar* pairs that share a target show a clear partner-outcome association, about 60% of the size of the effect in the similar shared-target pairs. In the disease-equal analysis the effect in those dissimilar pairs is not significant: +0.057 [−0.07, 0.20].
- **Too few pairs to separate chemistry from target.** There are only 57 similar pairs that share no target, and 6 that share no pathway. So the data cannot tell whether similarity adds anything beyond a shared target.
- **Shared pathways carry little signal.** 62% of covered pairs share at least one Reactome pathway, because the pathway sets are broad. Among dissimilar pairs, φ is 0.056 with a shared pathway against 0.034 without, close to their nulls.
- **Concordance models show nothing.** In the disease-FE concordance models, the T coefficient is −0.04 [−0.16, 0.10] alone and −0.03 [−0.17, 0.12] with shared target and pathway. Neither mechanism term is significant pair-weighted, which is expected given the cancellation described above. Disease-equal, shared pathway is +0.046 [−0.008, 0.088], p = 0.002 by permutation.

### Self-test (`selftest.csv`)

- **Injected structure is detected.** Labels were assigned within each disease from a latent score that is shared across each molecule's T ≥ 0.4 neighbourhood, with disease approval counts preserved. They are detected on every statistic and both weightings, all with p ≤ 0.01. The concordance excess is +0.14 and φ is +0.37 above its null.
- **Shuffled labels show nothing.** Labels shuffled within each disease give p = 0.19–0.71.

## Figures

1. `fig1_concordance_by_similarity.png`: concordance by similarity bin against the permutation-null band, pair-weighted and disease-equal.
2. `fig2_decomposition.png`: the main figure. It shows (A) concordance excess, (B) approved-end share against the null, and (C) φ against the null, by bin, for both weightings.
3. `fig3_partner_outcome.png`: P(partner approved | approved anchor) and P(partner failed | failed anchor) against the null.
4. `fig4_similarity_by_pair_type.png`: the similarity distribution for AA, AF and FF pairs.
5. `fig5_sensitivity_forest.png`: the sensitivity analyses.
6. `fig6_mechanism.png`: the target × similarity cells and the concordance-model coefficients.

## Caveats

- **Association only.** Close analogues share their sponsor, development era, target and mechanism class, and possibly regulatory precedent. Any of these could produce the association.
- **Labels are current status.** There are no approval dates, so "approved" means approved now, and failure includes ongoing censoring of late programmes.
- **The null is per disease.** The permutation breaks each molecule's outcome pattern across diseases, so part of the excess can reflect drug-level propensity (see Sensitivity). The propensity-adjusted model holds q fixed under permutation, which makes it a conditional test.
- **Similar pairs are rare.** There are 886 pairs at T ≥ 0.4, and every disease-equal estimate is wide.
- **Targets are present-day annotations.** They are somewhat more complete for approved molecules, and come from the same ChEMBL/DrugBank sources that tend to annotate approved drugs better. A shared-target effect may partly reflect annotation depth.
- **Linear probability models.** The fixed-effects models are linear probability models (statsmodels is not in the environment). Significance comes from permutation, not model-based standard errors.
