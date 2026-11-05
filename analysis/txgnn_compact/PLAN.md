# Plan: compact features + TxGNN fusion (`analysis/txgnn_compact/`)

## Context
The quick fusion experiment (`analysis/txgnn_fusion_quick/`) found that the raw 512-d TxGNN blocks slightly hurt the model. Its noise-column diagnostic showed this was mostly a dimensionality cost and not harmful content. This experiment controls dimensionality by PCA-reducing each block, then asks three questions:
- **B − A:** does compressing our own features further help?
- **C − B:** does TxGNN add complementary signal once width is controlled?
- **C − A:** does compact fusion beat the current model?

**Key fact (user decision):** the shipped model is already compact. `repro/src/features.py` `FeaturePipeline` with `PCA_COMPONENTS=50` gives ECFP4+MACCS (2,215 bits) → PCA-50 and ICD-ancestor multi-hot → SVD-50, so A is 100-d. B50 therefore equals A and is run as a reproduction check. A reference **A_raw** (uncompressed fingerprints + ICD multi-hot) tests the "overparameterized" question from the other side.

**Stopping rule:** no TxGNN retraining, no new architectures, no feature engineering beyond per-block PCA. Report and stop.

**Caveat (README):** the TxGNN embeddings come from the pretrained checkpoint with inference-time strong masking only. Any C gain would need the leakage-controlled retrain in `analysis/txgnn_combined/PLAN.md` to confirm it.

## Models (all on identical rows)
Train set: 7,060 covered train rows. Test set: 1,529 covered (drug, ICD set) test pairs.

| model | features | width |
|---|---|---|
| A | shipped pipeline (mol PCA-50 + ICD SVD-50), unchanged | 100 |
| A_raw | `FeaturePipeline.fit(..., n_components=None)`: raw FP + ICD multi-hot | ~2.2k + ICD vocab |
| B32 | mol PCA-32 + ICD SVD-32 | 64 |
| B50 | mol PCA-50 + ICD SVD-50, refit; must equal A | 100 |
| C32 | B32 + TxGNN drug PCA-32 + TxGNN disease PCA-32 | 128 |
| C50 | B50 + TxGNN drug PCA-50 + TxGNN disease PCA-50 | 200 |

No drug×disease product: that would be extra feature engineering.

## Implementation
New folder `analysis/txgnn_compact/` with `compact.py`, `README.md`, and a copy of this plan as `PLAN.md`. Nothing existing is edited. Run with `PYTHONPATH=analysis/txgnn_fusion_quick DSM_ARTIFACT=repro/models/molecule_disease.pkl uv run python analysis/txgnn_compact/compact.py`.

1. **Rows.** Reuse `fusion.load()` (`analysis/txgnn_fusion_quick/fusion.py`) to get rows, train and test. Reuse the `ours_di` materialize plus first-test-row mapping from `fusion.blocks()`, copied (~8 lines), because `blocks()` only returns the 100-d A.
2. **Our blocks.**
   - Load `repro/data/train.parquet`, the exact frame the shipped pipeline was fit on: temporal train ≤2019, no validation or test rows.
   - Fit `FeaturePipeline.fit(train_df, ("molecule","disease"), seed=0, n_components=k)` for k ∈ {32, 50, None}, with `repro/src` on `sys.path`.
   - Transform the covered train and test rows (SMILES + `icd_codes`, as in `fusion.blocks`).
   - PCA is never fit on test rows.
3. **TxGNN blocks.**
   - Drug `d` and disease `e` (mean over mapped nodes) come from `analysis/txgnn_comparison/cache/emb_strong.npz`, exactly as `fusion.blocks.tx`.
   - Fit a separate `sklearn.decomposition.PCA(k, random_state=0)` on the 7,060 covered train rows of each block. This is row-level, matching how the pipeline fits its PCA. Apply it to the test rows.
4. **Training.**
   - Every model goes through `xe.select` (`analysis/txgnn_comparison/xgb_on_embeddings.py`: depth {3,6} × colsample {0.2,0.6}, 3-fold drug-grouped CV on train) and then a 5-seed `xe.fit_predict` mean. The grid, seeds and folds are the same for every model.
   - To get in-sample train scores from the same fits, call `fit_predict` with `np.vstack([Xtr, Xte])` and split the output.
5. **Overfitting table.** For each model, report three numbers at the chosen config:
   - train (in-sample) ROC and within-drug AUC
   - grouped-CV score (from `select`'s log, i.e. held-out drugs within train)
   - test ROC and within-drug AUC

   Also report the train−CV gap.
6. **Evaluation.**
   - ROC-AUC, PR-AUC, pooled within-drug AUROC and top-1, via `eligible` and `per_drug_stats` (`analysis/common.py`) and the weighted-metric pattern of `fusion.metrics_weighted` (set `fu.MODELS`, as `diagnostic.py` does).
   - Paired drug-cluster bootstrap: 1000 replicates, seed 0, one drug resample per replicate shared by all models. The bootstrap loop is copied from `analysis/txgnn_fusion_quick/diagnostic.py`.
   - Comparisons:
     - B32−A, C32−B32, C32−A
     - C50−B50 (= C50−A, since B50≡A)
     - A_raw−A
7. **Outputs.** `scores.csv`, `cv.csv`, `overfit.csv`, `results.csv`, and `results_table.md`. The table has levels for all six models plus every difference with 95% CIs, grouped by PCA dimension. The README states the answers to the three questions.

## Time estimate (M3 Max; based on earlier benchmarks of ~1 s/fit at 100 cols and ~5 s at 1.1k cols, 17 fits per model)

| step | estimate |
|---|---|
| Write `compact.py` + README | ~30–40 min |
| Fit pipelines k=32/50/None + TxGNN PCA | <1 min |
| A, B32, B50, C32, C50 (≤200 cols) | ~2–3 min total |
| A_raw (~2–4k sparse-ish cols) | ~3–6 min |
| Bootstrap (6 models, 5 comparisons × 4 metrics) | ~2 min |
| **Compute total** | **~8–12 min** |

## Verification (asserted in code)
1. **A reproduces** `xgb_scores.csv[xgb_own]` (max abs diff < 1e-4, as in `fusion.py`).
2. **B50 ≡ A.** The refit pipeline-50 features match the shipped pipeline's on the same rows (max abs diff < 1e-5), and the B50 scores equal A's. If not, stop and diagnose (seed or solver drift).
3. **Identical setup.** All models share the train row order, the test keys, the label vectors, the grid and the seeds.
4. **No leakage.** The PCA/SVD fit frames contain no test rows (assert that `train.parquet` years are ≤2019 and that none of its keys are in the test pairs). TxGNN PCA is fit on train rows only.
5. **Sanity.** Widths match the table, there are no NaNs, and the explained variance for each PCA block is logged.

## README reading notes
- Within-drug AUROC and top-1 are the primary metrics, since overall ROC mixes in disease base rates.
- A_raw−A > 0 would mean the current compression loses signal, i.e. the model is not overparameterized. B32−A > 0 would mean it is.
- **Embedding identity.** 613 of 723 covered test drugs appear in train, so compact TxGNN drug PCs can still act as drug identifiers.
