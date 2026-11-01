# Lightweight pairwise reranker on `abl_md` — notes

> `rerank_score` is a relative ordering score, **not** a calibrated probability. In
> `predictions.parquet` it is kept separate from `y_proba` (the unchanged `abl_md` probability).

Reproduce: `.venv/bin/python analysis/pairwise_ranking/reranker/run.py` (≈1 min; `--smoke` for a 1-seed check).
Full table and per-seed tuning log: `results_table.md`.

## Setup
`score = logit(abl_md p) + w·z` (baseline coefficient fixed at 1; `w = 0` reproduces `abl_md` exactly, asserted),
`z` = 50 standardized disease-SVD features, `w` fit with an L2-penalized pairwise logistic loss on within-drug
(approved, failed) pairs. Validation drugs (15%) are split off before any base model is fit; reranker-train
scores are 5-fold drug-grouped out-of-fold; validation drugs are scored by a separate base model. λ ∈ {∞, 1e-1…1e-4}
chosen on validation within-drug AUROC; no refit after selection; test labels untouched. Five seeds.

## Result (test, 212 eligible drugs, 1,721 pairs, drug-cluster bootstrap 95% CI)
| metric | abl_md | reranked (mean of 5 seeds) | paired Δ [95% CI] |
|---|---|---|---|
| within-drug AUROC | 0.677 [0.618, 0.738] | 0.670 [0.614, 0.729] | −0.007 [−0.018, +0.005] (0/5 seeds better) |
| top-1 hit rate | 0.580 [0.514, 0.642] | 0.571 [0.509, 0.629] | −0.009 [−0.028, +0.009] |
| ROC-AUC | 0.751 [0.724, 0.774] | 0.746 [0.720, 0.770] | −0.004 [−0.008, −0.001] |

## Assessment
No improvement: the reranker does not beat the classifier on within-drug AUROC or top-1 (CIs span 0, point
estimates slightly negative, 0/5 seeds better), and overall ROC-AUC/PR-AUC drop slightly (CI excludes 0), so the
pre-registered "meaningful, reproducible improvement" rule is not met. Reported as a negative result; no
follow-up variants were run, per the task.

Why it likely doesn't help (observations, not tested):
- Validation is a weak selector. With ~90 mixed-label validation drugs, the base's validation within-drug AUROC
  swings 0.49–0.64 across seeds, so λ selection is mostly noise. λ=∞ (w=0) was chosen in 3/5 seeds, and in the
  2 seeds that picked a nonzero `w` (both at the weakest-penalty grid edge, 1e-4) the validation gain (+0.017,
  +0.028) did not carry to test.
- The out-of-fold base is weaker than the test base (OOF within-drug AUROC 0.52–0.60 vs 0.677 for `abl_md`), so
  `w` is learned against a noisier score than the one it is applied to.
- Only the disease features can reorder indications, and the classifier already uses them.
