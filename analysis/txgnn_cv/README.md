# TxGNN comparison, 10-fold cross-validation

**Question.** On the temporal test set (`../txgnn_comparison/`), our model beat TxGNN (weak mask) on single-node diseases: 0.803 vs 0.689, TxGNN − ours −0.114 [−0.287, +0.046]. That estimate rests on only 63 drugs and 198 comparisons. Is the gap real, or noise?

**Answer: noise.** Once every pair in the dataset is scored out of fold, the two models are indistinguishable on single-node diseases. The CIs are about 3× narrower than the original (±0.05 vs ±0.17), so this is a confident "no difference", not "still too noisy". Neither model clearly beats the disease prior.

## Run

    uv run python analysis/txgnn_cv/build_pairs.py                     # stage 1: pool, pairs, folds (~15 s)
    txgnn/.venv/bin/python analysis/txgnn_cv/score_txgnn_cv.py --check # TxGNN reproduction check + timing
    txgnn/.venv/bin/python analysis/txgnn_cv/score_txgnn_cv.py         # stage 2: 100 masked passes (~10 min)
    uv run python analysis/txgnn_cv/run.py [--smoke]                   # stage 3: CV of ours + prior, bootstrap (~5 min)
    uv run python analysis/plot_all.py --only txgnn_cv                 # figure

## Design

- **Pairs:** every (DrugBank drug, ICD set) in the 14,134-row modelling set: 12,201 pairs. 43 pairs with conflicting duplicate labels are left out of evaluation but kept in training. Pairs map to TxGNN nodes exactly as in `txgnn_comparison`.
- **Ours:** the served molecule+disease recipe, refit on each training fold. It is checked to reproduce `repro/models/molecule_disease.pkl` exactly.
- **Prior:** the ICD set's approval rate in the training fold.
- **TxGNN:** the released checkpoint, with **no retraining**. TxGNN never sees our approval labels, so it needs no CV. For each fold, the held-out pairs' own KG edges (indication, contraindication and off-label, plus their reverses) are removed before scoring. This is the same weak mask as `txgnn_comparison`, which is reproduced to 1.8e-6.
- **Two fold designs, each 10 folds × 5 repeats:**
  - **Unseen drugs (`drug`):** whole drugs are held out.
  - **Seen drugs (`split`):** each drug's indications are split into two halves, held out in different folds, and comparisons are made only within a half. Plain pair-level folds were tried first and rejected. Holding out one approved indication leaves relatively more of that drug's failures in training, and the reverse happens for a failed indication. That biased cross-fold comparisons against our model (single-node: 0.61 cross-fold vs 0.69 same-fold).
- **Statistic:** pooled within-drug AUROC with a paired drug-cluster bootstrap (1,000 resamples). The tables report the median over repeats, the median of the per-repeat CIs, and k/5, the number of repeats whose CI excludes 0.

## Results (TxGNN − ours; full table in `results_table_full.md`)

| subset | seen drugs (split) | unseen drugs (drug) | original test set |
|---|---|---|---|
| all covered | +0.013 [−0.027, +0.047] (439 drugs) | +0.034 [−0.002, +0.064] (512) | −0.022 [−0.134, +0.072] (146) |
| **single node** | **+0.001 [−0.047, +0.048]** (240) | +0.025 [−0.024, +0.068] (308) | −0.114 [−0.287, +0.046] (63) |
| single node, no KG edge | −0.017 [−0.079, +0.040] (194) | −0.017 [−0.068, +0.034] (250) | −0.105 [−0.298, +0.073] (50) |
| single node, no direct/sibling edge | −0.009 [−0.090, +0.058] (160) | −0.018 [−0.080, +0.036] (202) | −0.107 [−0.308, +0.056] (42) |

None of the 5 repeats has a single-node CI that excludes 0, in either design.

**Single node, seen drugs:** ours 0.687, TxGNN 0.685, prior 0.667.

**Why the test set looked different.** On single-node pairs from the test period only (36–56 drugs), ours is still ahead (TxGNN − ours ≈ −0.08 to −0.12, CIs touching 0). There, the disease prior alone scores about 0.80, so the test-period gap mostly reflects an unusually easy, prior-driven slice. It does not hold on the older pairs. On older pairs TxGNN is slightly ahead (unseen-drug +0.061 [+0.011, +0.113], CI > 0 in 4 of 5 repeats). That lead disappears once its KG edges are removed (next section).

## Leakage (`leakage_full.csv`)

The checkpoint was trained on every KG edge. Approved pairs are much more often KG indication edges than failed ones: 23.6% vs 3.0% for older covered pairs, and 13.0% vs 1.1% for test-period pairs. The weak mask removes those edges at inference, but it cannot remove what the weights learned from them.

The **no-KG-edge subsets are therefore the leakage-robust result**. In both designs they show no difference between the models (−0.017, CI ±0.05–0.06).

## Limits

- CV mixes time periods: a pair can be scored by a model trained on later programs. The same is true for TxGNN's KG.
- The released TxGNN checkpoint is not leakage-free, even with masking (see above).
- The seen-drug design scores about half of all comparisons in each repeat; the others fall across the two halves.
- The CIs resample drugs within one repeat. Variation across repeats is shown separately by min/max and k/5 in `summary_full.csv`.

Outputs: `results_full.csv` (per repeat), `summary_full.csv`, `results_table_full.md`, `leakage_full.csv`, `run_full.log`. `oof_full.parquet` and `cache/` are git-ignored.
