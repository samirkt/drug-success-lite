# Compact features + TxGNN fusion

Question: is our approval model overparameterized, and does TxGNN add predictive information once dimensionality is controlled? Original plan: `PLAN.md`.

**Final run (use this):** `compact_fixed.py`. Every model uses A's hyperparameters (depth 6, colsample 0.6, 5 seeds), so there is no per-model selection. Run from the repo root:

    PYTHONPATH=analysis/txgnn_fusion_quick:analysis/txgnn_compact DSM_ARTIFACT=repro/models/molecule_disease.pkl uv run python analysis/txgnn_compact/compact_fixed.py
    (same env) uv run python analysis/txgnn_compact/significance.py

**Superseded first run:** `compact.py` / `results_table.md` / `overfit.csv` selected depth and colsample per model by grouped CV. That made TxGNN models look much worse (C32 chose depth 3: ROC 0.720 against 0.751 at A's settings). It is kept for transparency.

## Models
| model | features | width |
|---|---|---|
| A (= B50) | shipped pipeline: ECFP4+MACCS → PCA-50, ICD-ancestor multi-hot → SVD-50 | 100 |
| B32 | same pipeline refit with PCA/SVD-32 | 64 |
| C32 / C50 | B32 / A + TxGNN drug and disease PCA-32 / PCA-50 | 128 / 200 |
| T32 / T50 | TxGNN-only PCA-32 / PCA-50 | 64 / 100 |
| T_raw / C_raw | TxGNN-only raw 512+512 / A + raw TxGNN | 1024 / 1124 |

The shipped model is already compact, so B50 is identical to A (checked exactly). Our reducers are fit on `repro/data/train.parquet` (start years ≤2019; test pairs start 2020+). TxGNN PCAs are fit on the 7,060 covered train rows. TxGNN embeddings are the strongly masked pretrained ones (`txgnn_comparison/cache/emb_strong.npz`).

## Checks
A reproduces `txgnn_comparison/xgb_scores.csv[xgb_own]` (max diff 3e-8). Refit PCA-50 features equal the shipped ones exactly. Train/test drug and disease IDs map consistently (0 mismatches). C columns start with B's. C_raw reproduces `txgnn_fusion_quick` (ROC 0.753). TxGNN-only ROC is 0.736 with PCA against 0.741 raw.

## Results (covered test pairs; 95% CIs from paired drug-cluster bootstrap)

All models: depth 6, colsample 0.6, 5 seeds. 1529 test pairs / 723 drugs; within-drug set 146 drugs. 95% CIs: 1000 paired drug-cluster bootstrap resamples.

| model | features | ROC-AUC | PR-AUC | within-drug | top-1 | train ROC | CV ROC |
|---|---|---|---|---|---|---|---|
| A | ours, 100 (= B50) | 0.773 [0.740, 0.804] | 0.563 [0.482, 0.636] | 0.724 [0.650, 0.799] | 0.630 [0.551, 0.711] | 0.985 | 0.624 |
| B32 | ours PCA-32, 64 | 0.766 [0.732, 0.796] | 0.562 [0.482, 0.630] | 0.727 [0.658, 0.802] | 0.623 [0.544, 0.697] | 0.978 | 0.615 |
| C32 | B32 + TxGNN PCA-32, 128 | 0.751 [0.717, 0.782] | 0.532 [0.452, 0.605] | 0.705 [0.631, 0.786] | 0.630 [0.551, 0.707] | 0.987 | 0.662 |
| C50 | A + TxGNN PCA-50, 200 | 0.759 [0.726, 0.789] | 0.537 [0.460, 0.607] | 0.721 [0.648, 0.805] | 0.630 [0.551, 0.708] | 0.985 | 0.623 |
| T32 | TxGNN only PCA-32, 64 | 0.736 [0.702, 0.767] | 0.506 [0.425, 0.581] | 0.697 [0.639, 0.759] | 0.603 [0.524, 0.681] | 0.986 | 0.626 |
| T50 | TxGNN only PCA-50, 100 | 0.745 [0.711, 0.775] | 0.532 [0.458, 0.600] | 0.696 [0.638, 0.763] | 0.610 [0.528, 0.693] | 0.995 | 0.632 |
| T_raw | TxGNN only, raw 512+512, 1024 | 0.741 [0.705, 0.774] | 0.527 [0.448, 0.602] | 0.696 [0.643, 0.753] | 0.616 [0.536, 0.693] | 0.991 | 0.663 |
| C_raw | A + TxGNN raw, 1124 | 0.753 [0.718, 0.784] | 0.533 [0.455, 0.606] | 0.713 [0.649, 0.775] | 0.596 [0.520, 0.676] | 0.993 | 0.637 |

| difference | ROC-AUC | PR-AUC | within-drug | top-1 |
|---|---|---|---|---|
| B32 - A | -0.007 [-0.018, +0.004] | -0.002 [-0.021, +0.019] | +0.003 [-0.033, +0.039] | -0.007 [-0.063, +0.052] |
| C32 - B32 | -0.014 [-0.030, +0.001] | -0.029 [-0.054, -0.002] | -0.022 [-0.068, +0.032] | +0.007 [-0.058, +0.074] |
| C32 - A | -0.021 [-0.037, -0.005] | -0.031 [-0.056, -0.003] | -0.019 [-0.058, +0.029] | +0.000 [-0.067, +0.069] |
| C50 - A | -0.014 [-0.029, +0.001] | -0.026 [-0.049, -0.001] | -0.003 [-0.039, +0.043] | +0.000 [-0.075, +0.076] |
| T32 - B32 | -0.030 [-0.052, -0.009] | -0.056 [-0.090, -0.020] | -0.029 [-0.094, +0.031] | -0.021 [-0.099, +0.056] |
| T50 - A | -0.027 [-0.050, -0.006] | -0.031 [-0.065, +0.005] | -0.028 [-0.091, +0.037] | -0.021 [-0.105, +0.062] |
| C32 - T32 | +0.015 [+0.003, +0.029] | +0.027 [+0.010, +0.045] | +0.008 [-0.044, +0.059] | +0.027 [-0.035, +0.092] |
| C50 - T50 | +0.014 [+0.000, +0.029] | +0.005 [-0.015, +0.026] | +0.025 [-0.016, +0.068] | +0.021 [-0.039, +0.081] |
| T_raw - T50 | -0.004 [-0.017, +0.010] | -0.005 [-0.026, +0.015] | +0.000 [-0.046, +0.039] | +0.007 [-0.058, +0.066] |
| C_raw - A | -0.020 [-0.042, +0.000] | -0.030 [-0.066, +0.003] | -0.011 [-0.074, +0.046] | -0.034 [-0.114, +0.054] |
| C_raw - T_raw | +0.011 [+0.002, +0.021] | +0.006 [-0.006, +0.019] | +0.017 [-0.012, +0.041] | -0.021 [-0.077, +0.037] |

## Significance of each model against A

Paired drug-cluster bootstrap p-values, raw and Holm-adjusted over all 28 tests. Only T32 on ROC survives (adjusted p = 0.034). No model is better than A on any metric. Within-drug AUROC and top-1 are underpowered (CI ±0.07). See `significance.md`.

Gap to baseline A (model - A). Paired drug-cluster bootstrap, 5000 resamples. Each cell: diff [95% CI], raw p / Holm p (Holm over all 28 tests). * = Holm p < 0.05.

| model | ROC-AUC | PR-AUC | within-drug | top-1 |
|---|---|---|---|---|
| B32 | -0.007 [-0.018, +0.004] p=0.202 / 1.000 | -0.002 [-0.022, +0.019] p=0.873 / 1.000 | +0.003 [-0.034, +0.039] p=0.933 / 1.000 | -0.007 [-0.065, +0.051] p=0.895 / 1.000 |
| C32 | -0.021 [-0.038, -0.005] p=0.014 / 0.340 | -0.031 [-0.057, -0.003] p=0.032 / 0.736 | -0.019 [-0.058, +0.026] p=0.391 / 1.000 | +0.000 [-0.069, +0.069] p=1.000 / 1.000 |
| C50 | -0.014 [-0.030, +0.001] p=0.075 / 1.000 | -0.026 [-0.049, -0.001] p=0.041 / 0.897 | -0.003 [-0.041, +0.039] p=0.915 / 1.000 | +0.000 [-0.074, +0.076] p=1.000 / 1.000 |
| T32 | -0.037 [-0.061, -0.014] p=0.001 / 0.034* | -0.058 [-0.093, -0.023] p=0.004 / 0.108 | -0.027 [-0.093, +0.035] p=0.405 / 1.000 | -0.027 [-0.108, +0.051] p=0.553 / 1.000 |
| T50 | -0.027 [-0.051, -0.005] p=0.020 / 0.470 | -0.031 [-0.065, +0.004] p=0.084 / 1.000 | -0.028 [-0.089, +0.037] p=0.409 / 1.000 | -0.021 [-0.103, +0.063] p=0.680 / 1.000 |
| T_raw | -0.031 [-0.056, -0.007] p=0.010 / 0.270 | -0.036 [-0.074, +0.000] p=0.051 / 1.000 | -0.028 [-0.096, +0.036] p=0.412 / 1.000 | -0.014 [-0.106, +0.077] p=0.809 / 1.000 |
| C_raw | -0.020 [-0.042, +0.001] p=0.057 / 1.000 | -0.030 [-0.065, +0.004] p=0.075 / 1.000 | -0.011 [-0.074, +0.043] p=0.719 / 1.000 | -0.034 [-0.117, +0.053] p=0.472 / 1.000 |

## Reading
- **Overparameterization:** no evidence. PCA-32 matches PCA-50; the uncompressed variant (first run) lost overall ROC/PR.
- **TxGNN alone has signal** (ROC about 0.74, within-drug about 0.70, no trial data), and PCA does not change it.
- **Adding TxGNN does not help.** C and C_raw sit between TxGNN-only and A on ROC and are about 0.01–0.02 below A. Overall-ROC upper CI bounds are about 0, so a gain is excluded. Small within-drug gains (≤0.03–0.04) are not excluded.
- **Unexplained:** grouped CV favours TxGNN (C32 CV ROC 0.662 against 0.615 for B32) while the temporal test does not. The drug-overlap explanation was checked and rejected (unseen-drug test ROC equals seen). Not resolved; a time-forward split inside training is the natural test.

## Limitations
The pretrained weights saw every KG drug–disease edge (only inference-time masking), so any TxGNN gain would need the leakage-controlled retrain (`../txgnn_combined/PLAN.md`). One temporal split; 1,529 test pairs, 146 drugs / 785 comparisons for within-drug metrics. A's hyperparameters were adopted for all models after seeing the first run. P-values are descriptive, not pre-registered. 61% of rows are TxGNN-covered.

Files: `compact_fixed.py` (final), `significance.py`, `scores_fixed.csv`, `results_fixed.md`, `significance.{csv,md}`, `run_fixed.log`; first run: `compact.py`, `scores.csv`, `cv.csv`, `overfit.csv`, `results.csv`, `results_table.md`, `run.log`.
