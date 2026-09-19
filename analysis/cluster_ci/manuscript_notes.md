# Manuscript implications — drug-cluster confidence intervals

## 1. Swap Table 2's CIs for the drug-cluster versions (data in `results.csv`)

The published CIs resample the 2,637 held-out drug-indication pairs i.i.d.;
the pairs cluster into 1,137 drugs (mean 2.3, max 32 indications/drug), so the
reviewer's independence objection is correct. Drug-cluster bootstrap CIs
(resample drugs with replacement, n=1000, seed 0, percentile) are 16–49%
wider; point estimates are unchanged:

| model | ROC-AUC [row-iid CI] → [drug-cluster CI] | PR-AUC [row-iid] → [drug-cluster] |
|---|---|---|
| full model | 0.770 [0.747, 0.790] → **[0.742, 0.794]** | 0.555 [0.514, 0.594] → **[0.501, 0.611]** |
| molecule + disease | 0.751 [0.728, 0.771] → [0.724, 0.774] | 0.517 [0.475, 0.556] → [0.462, 0.572] |
| molecule only | 0.721 [0.698, 0.741] → [0.691, 0.747] | 0.418 [0.381, 0.457] → [0.366, 0.471] |
| HINT adapted | 0.619 [0.596, 0.643] → [0.590, 0.647] | 0.334 [0.306, 0.369] → [0.294, 0.379] |
| ChemAP | 0.462 [0.434, 0.488] → [0.425, 0.497] | 0.218 [0.199, 0.240] → [0.191, 0.252] |

Methods sentence:

> Confidence intervals for all test-set metrics are 95% percentile intervals
> from a cluster bootstrap resampling drugs (n = 1,000 replicates): all
> indications of a resampled drug enter together, accounting for the
> non-independence of drug–indication pairs sharing a compound.

## 2. Fix the overlapping-CI sentence

The current sentence interpreting the full-model-vs-molecule+disease gap via
overlapping marginal CIs ("an improvement that lands within the 95%
confidence interval…") is not a valid paired comparison — and it undersells
the result. The paired drug-cluster bootstrap (same drug resample applied to
both models per replicate) shows the difference **excludes zero** on both
metrics:

- ΔROC-AUC (full − molecule+disease) = **0.019 [0.002, 0.034]**
- ΔPR-AUC (full − molecule+disease) = **0.038 [0.008, 0.065]**

Replacement sentence:

> The full model improves on the molecule+disease model by ΔROC-AUC = 0.019
> (95% paired drug-cluster bootstrap CI 0.002–0.034) and ΔPR-AUC = 0.038
> (0.008–0.065) — a modest but consistent gain that holds when uncertainty is
> assessed at the drug level.

All other pairwise gaps vs the full model (molecule-only, HINT, ChemAP) also
exclude zero by wide margins (see `results.csv`, `d_roc_*` / `d_pr_*`
columns), so every ordering statement in the results section survives the
cluster-aware analysis.

## 3. Scope note

A cross-classified drug+disease bootstrap was not run: the drug-cluster
result leaves every conclusion intact, so per the review's own framing the
more complex design is unnecessary.
