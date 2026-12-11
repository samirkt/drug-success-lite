# Plan: leakage-controlled TxGNN features + our approval model (A / B / C)

## Context
Earlier TxGNN analyses (`analysis/txgnn_comparison/`) used the released Explorer checkpoint. That checkpoint was trained on every KG drug–disease edge, including edges for our modelling pairs. Edge masking at inference only partly fixed this: the weights and prototype statistics still carried the leak. This analysis retrains TxGNN from scratch on a graph with all modelling-pair edges removed. It then asks whether TxGNN drug/disease embeddings and their interaction add to our molecule+disease XGBoost on the temporal test set.

Everything lives in a new, isolated folder, **`analysis/txgnn_combined/`**. The existing pipelines (`dsm/`, `repro/`, `txgnn/`, `txgnn_comparison/`) are imported, never edited. All generated graph files and checkpoints go to `analysis/txgnn_combined/cache/`, which is git-ignored like the other analyses' caches.

## Feasibility (measured on this M3 Max, CPU; DGL has no MPS)
- Loading the graph takes 12 s. Model init, including the prototype similarity matrix, takes 2 s. Memory is fine.
- **Fine-tune:** 6.8 s per full-graph epoch. 500 epochs plus validation every 20 comes to **~1 h**.
- **Pre-train:** a 2-hop full-neighbour block covers about 83% of the 129k nodes even at batch 8192. So the cost per step barely depends on batch size: 5.2 s at bs 1024, 6.7 s at bs 8192.
- **Chosen recipe: bs 8192, 2 epochs, lr 1e-3.** That is 940 steps per epoch, **~3.5 h**. The official bs 1024 would take ~22 h.
- **Total wall time ≈ 5 h**, almost all of it unattended background training. The XGBoost and bootstrap stages take minutes.
- Config is copied from the released `txgnn/model_ckpt/config.pkl`: 512-d, proto=True, proto_num=3, all_nodes_profile, rarity. Fine-tune follows the README: 500 epochs, lr 5e-4, valid_per_n=20.

## Stages (scripts in `analysis/txgnn_combined/`)

**1. `removal.py`** (root env, `uv run`)
- Map every `ours_di` row (train + test, approved + failed) to TxGNN nodes, reusing `txgnn_maps()` / `map_disease()` from `analysis/txgnn_comparison/build_pairs.py`.
- Drugs: match by DrugBank id, plus exact case-insensitive name match against TxGNN drug names. The name match also catches rows without a DrugBank id.
- Diseases: the **union of all tiers** (exact, 5-char, 3-char), expanded to every node sharing a MONDO id.
- Output `cache/removal.csv` with columns (tx_drug_id, tx_disease_id, n_rows, any_test, any_approved).
- Also output `cache/rows.csv`, one line per dataset row: drug, ICD key, tx_drug, the most-specific tier `tx_nodes` used for features (same rule as `xgb_prep.py`), and the covered flag.

**2. `train_txgnn.py --stage {filter,pretrain,finetune}`** (`txgnn/.venv`, run in background, logs to `cache/train.log`)
- `filter`:
  - Build `cache/graph/`: symlink `kg.csv`, `node.csv`, `edges.csv` and `kg_directed.csv` from `txgnn/data/`. The full `kg_directed.csv` is kept so node indices stay identical.
  - Write `full_graph_1/{train,valid,test}.csv` by dropping every indication, contraindication and off-label edge, and its `rev_` edge, for any (drug, disease) in `removal.csv`. The sources are the existing `txgnn/data/full_graph_1/` splits, so the original 95/5 random split is kept. Valid is filtered too, because it drives best-model selection.
  - Print the removed edges per relation and per split.
- `pretrain`:
  - `TxData(cache/graph).prepare_split('full_graph', seed=1)`, then `model_initialize(**config)`, then `pretrain(n_epoch=2, lr=1e-3, batch_size=8192)`.
  - Save the checkpoint to `cache/ckpt_pretrain/`. Also save the regenerated input node embeddings (`inp.pt`) and copy `name_mapping.pkl`, so a reload can assert identical inputs.
- `finetune`: load the pretrain checkpoint, `finetune(500, 5e-4, valid_per_n=20)`, then save `cache/ckpt/` the same way. The decoder is re-initialised by TxGNN's own code.
- Fidelity check: compare the macro AUROC on the filtered valid edges against the released checkpoint evaluated on the same edges (`evaluate_fb`).

**3. `embed.py`** (`txgnn/.venv`)
- `Predictor(data_dir=cache/graph, ckpt_dir=cache/ckpt)` from `txgnn/txgnn_infer.py`, with the `mapping_check == "ok"` and `inp` equality asserts.
- `head_inputs()` from `analysis/txgnn_comparison/export_head.py` returns h_drug and the post-prototype z_disease. Message passing and the prototype step both run on the filtered graph.
- **Weak masking holds by construction:** every modelling pair's edges are already absent from G, and all other edges stay. This is asserted per evaluated pair.
- Output `cache/emb.npz`: drug ids/embeddings and disease node ids/z.

**4. `run.py`** (root env; if baseline reproduction fails, `uv run --project repro`)
- Load `repro/data/{train,validation,test}.parquet`. Join them 1:1 to `ours_di` on (indication slug, drug_name_raw, earliest_start_date). I verified this join: 14,134/14,134 rows, 0 label mismatches, splits consistent. The join gives the DrugBank id and the TxGNN mapping.
- Features:
  - **A:** `repro/src/features.FeaturePipeline` (100-d: PCA-50 molecule + SVD-50 ICD).
  - **B:** A + PCA-50(h_drug) + PCA-50(mean z over the ICD set's nodes).
  - **C:** B + PCA-50(h_drug ⊙ z_disease).
  - The PCAs are fit on covered **train** rows only. Uncovered rows get NaN, which XGBoost handles natively. A, B and C therefore train on identical rows.
- Training mirrors `repro/src/train.fit_model` exactly: pipeline fit on train, fixed XGB defaults, `scale_pos_weight`, early stopping on `validation.parquet`, seed 0. The existing pipeline has no hyperparameter search; its fixed settings are its selection, so the test set never enters training or selection. Seeds 1–4 are added as a stability check.
- Evaluation on the 2,637 test rows:
  - Overall ROC-AUC / PR-AUC on the **full test set** and on the **covered subset**, which is the primary comparison.
  - Within-drug pooled AUROC and top-1 hit rate (`per_drug_stats`, `pooled_auc`, `eligible` in `analysis/common.py`). One row per (drug, ICD set), as in `build_pairs.py`.
  - Paired drug-cluster bootstrap (1000 reps, seed 0) of B−A and C−A: `cluster_bootstrap_rows` for ROC/PR and `cluster_bootstrap` for within-drug metrics. Clusters are the drug key from `candidate_id`.
  - Coverage table: rows, drugs, positives, and eligible drugs/comparisons for full vs covered.
- Outputs: `results.csv`, `results_table.md`, `predictions.parquet`.

**5. `README.md`**
- Run order with timings, the leakage controls, the results table, the verification outputs, and the limitation below.

## Verification (asserted in code, printed in the README)
1. After `filter`, no (drug, disease) in `removal.csv` has any indication, contraindication or off-label edge, or reverse, in the train, valid or test CSVs, or in the DGL graph `G`. The reported counts should be non-zero.
2. The model is initialised from scratch (no `load_pretrained` before pretraining). `embed.py` loads only `cache/ckpt`. The prototype key set and rarity degrees come from the filtered `G`; assert that the indication in-degrees of `G` equal the counts recomputed from the filtered CSV.
3. TxGNN sees no approval labels. XGB and PCA see only train/validation rows; this is asserted by the row-split check on every fit.
4. Baseline A reproduces `repro/results/molecule_disease_metrics.json`: ROC 0.7734, PR 0.5500, n=2637, within 1e-4. The check is on AUC, because the released model is Platt-calibrated, which is monotone.
5. A smoke run of `run.py` on the old `txgnn_comparison/cache/emb_strong.npz`, before TxGNN training finishes, to debug stage 4 while stage 2 runs.

## Limitation (reported verbatim)
- TxGNN's KG has no reliable relationship dates. This removes direct modelling-pair leakage, including mapped-equivalent disease nodes and reverse edges. It does not guarantee that the remaining graph information (other drug–disease edges, disease–protein links, etc.) existed before each program started. It is therefore **not** a fully leakage-free temporal evaluation.
- Other caveats: one TxGNN training run; pre-training used bs 8192 instead of 1024; CIs resample test drugs and do not capture retraining variance.
