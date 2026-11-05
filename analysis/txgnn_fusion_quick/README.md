# Quick TxGNN feature-fusion check (exploratory)

Does TxGNN add approval signal to our molecule+disease features? No retraining, no extra feature work.

    uv run python analysis/txgnn_fusion_quick/fusion.py     # from repo root, ~90 s

* **A** ours (100 features) · **B** A + TxGNN drug + disease embedding (1,124) · **C** B + drug*disease product (1,636).
  (`xgb_on_embeddings.py` has its own A/B/C, which are embedding-only; these are different.)
* Reuses `txgnn_comparison/xgb_on_embeddings.py` unchanged: covered train rows (7,060), covered test pairs (1,529),
  grouped-CV grid selection on train only, 5-seed XGBoost. Embeddings: `cache/emb_strong.npz`, raw 512-d, no PCA.
* Metrics are on covered (drug, ICD-set) pairs, not the 2,637 test rows. CIs: 1000 paired drug-cluster bootstrap resamples.

## Results (`results_table.md`)

| metric | A baseline | B +embeddings | C +interaction | B - A | C - A |
|---|---|---|---|---|---|
| ROC-AUC | 0.773 [0.740, 0.804] | 0.752 [0.718, 0.783] | 0.748 [0.713, 0.781] | -0.021 [-0.042, -0.001] | -0.025 [-0.047, -0.001] |
| PR-AUC | 0.563 [0.482, 0.636] | 0.537 [0.454, 0.613] | 0.493 [0.412, 0.574] | -0.026 [-0.064, +0.010] | -0.070 [-0.107, -0.029] |
| within-drug AUROC | 0.724 [0.650, 0.799] | 0.728 [0.667, 0.789] | 0.710 [0.654, 0.765] | +0.004 [-0.061, +0.064] | -0.014 [-0.076, +0.046] |
| top-1 hit rate | 0.630 [0.551, 0.711] | 0.603 [0.527, 0.675] | 0.582 [0.503, 0.662] | -0.027 [-0.113, +0.055] | -0.048 [-0.133, +0.039] |

Covered test: 1,529 pairs / 723 drugs / 366 approved; within-drug set 146 drugs / 785 comparisons.

## Checks
* Baseline A reproduces the existing `xgb_own` control (max score diff 3e-8; within-drug AUROC 0.724).
* A, B, C share train rows, test pairs, labels, grid, seeds; selection uses train rows only.

## Reading
Adding TxGNN embeddings does not help: overall AUCs fall slightly (B, C ROC CIs just exclude zero; C PR-AUC clearly
lower), within-drug and top-1 differences span zero. Possible dilution (our 100 features are ~9% of B's columns under
colsample <= 0.6) was not tuned, per the stopping rule. Leakage caveat: the pretrained weights saw all KG drug-disease
edges, so any gain would have been optimistic; there is none to discount.

## Diagnostic (`diagnostic.py`)
Fixed hyperparameters (A's) and Gaussian-noise controls of the same width as B / C. Noise columns hurt far more than the TxGNN embeddings (NB_fix − A: ROC −0.079, within-drug −0.127), and the embeddings beat equal-width noise (B_fix − NB_fix: ROC +0.058, within-drug +0.115). B/C still do not beat A. Full table: `diagnostic_table.md`. A follow-up with PCA-compressed blocks and TxGNN-only baselines is in `../txgnn_compact/`.
