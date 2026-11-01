> rerank_score is a relative ordering score, NOT a calibrated probability; y_proba is the unchanged abl_md probability.

Test: 2637 rows; within-drug/top-1 on 212 eligible drugs, 1721 pairs (random top-1 = 0.407). Seeds: 5; folds: 5.

| metric | abl_md | reranked (mean of seeds) | per-seed SD |
|---|---|---|---|
| within_auc | 0.677 [0.618, 0.738] | 0.670 [0.614, 0.729] | 0.0084 |
| top1 | 0.580 [0.514, 0.642] | 0.571 [0.509, 0.629] | 0.0146 |
| roc_auc | 0.751 [0.724, 0.774] | 0.746 [0.720, 0.770] | 0.0055 |
| pr_auc | 0.517 [0.462, 0.572] | 0.508 [0.453, 0.563] | nan |

Paired difference, reranked − abl_md (drug-cluster bootstrap 95% CI):

| metric | Δ [95% CI] | seeds better |
|---|---|---|
| within_auc | -0.0067 [-0.0180, +0.0048] | 0/5 |
| top1 | -0.0094 [-0.0283, +0.0085] |  |
| roc_auc | -0.0044 [-0.0082, -0.0011] |  |
| pr_auc | -0.0087 [-0.0159, -0.0019] |  |

**Verdict (pre-registered rule): NO meaningful/reproducible improvement (negative result)**

Per-seed tuning log:

| seed | lambda | val AUROC (w=0 → chosen) | |w| | nonneg w | OOF base within-AUROC |
|---|---|---|---|---|---|
| 0 | inf | 0.626 → 0.626 | 0.000 | 0 | 0.574 |
| 1 | 0.0001 | 0.637 → 0.665 | 0.503 | 46 | 0.563 |
| 2 | inf | 0.585 → 0.585 | 0.000 | 0 | 0.521 |
| 3 | 0.0001 | 0.602 → 0.619 | 0.465 | 42 | 0.603 |
| 4 | inf | 0.486 → 0.486 | 0.000 | 0 | 0.594 |
