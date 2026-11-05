# TxGNN vs our model on our test set: summary

> **Counting note.** In `results.csv` and the tables, "pairs" means approved-vs-failed *comparisons* within a drug (the unit the AUROC is computed over), not drug-indication rows. E.g. the covered set is 146 drugs / 623 drug-indication rows / 785 comparisons. Row counts: 2,458 test pairs, 1,529 covered, of which 119 have a direct KG edge.


## The question
Does a model of therapeutic compatibility (TxGNN) generalize to FDA approval prediction, or does approval need
outcome information? Metric: **pooled within-drug AUROC** (approved vs failed indications of the same drug;
pair-weighted, ties count half, drug-level cluster bootstrap 95% CIs). Not the standard all-pairs AUROC: always
state "within-drug" and the TxGNN version and subset. Our model scores 0.713 on all 208 eligible drugs (1,644 pairs).

## What is built (`analysis/txgnn_comparison/`; TxGNN setup lives in `txgnn/`)
* **TxGNN setup:** pretrained checkpoint, CPU. DGL 0.5.2 has no Mac ARM build; DGL 0.9.1 runs with no source changes.
  Embeddings match the authors' saved ones to float precision.
* **Comparison pipeline:** test pairs mapped to TxGNN (DrugBank id; ICD-10 -> MONDO -> disease nodes). 1,529 of 2,458
  pairs are scoreable, giving **146 drugs / 623 drug-indication pairs (785 approved-vs-failed comparisons)** for the comparison.
* **Leakage controls:** inference-time edge masking, weak (the pair's own edges) and strong (all drug-disease edges of
  the evaluated drugs); cross-check subsets without direct or adjacent-disease KG edges.
* **XGBoost on TxGNN embeddings**, plus a control with the same learner on our own features.

## Results (covered set, 146 drugs / 623 pairs / 785 comparisons)

| Model | AUROC [95% CI] |
|---|---|
| Ours | 0.709 [0.644, 0.774] |
| Disease approval-rate prior | 0.641 [0.573, 0.726] |
| TxGNN as released | 0.696 [0.612, 0.757] |
| TxGNN, pair's own edge removed | 0.687 [0.603, 0.749] |
| TxGNN, all drug-disease edges removed | 0.589 [0.508, 0.660] |
| XGB on masked TxGNN embeddings | 0.701 [0.638, 0.756] |
| XGB on unmasked embeddings | 0.705 [0.627, 0.783] |
| Same XGBoost on our features (control) | 0.724 [0.652, 0.792] |
| Fine-tuned TxGNN head, masked embeddings | 0.662 [0.580, 0.738] |
| TxGNN zero-shot on the same masked embeddings | 0.578 [0.485, 0.665] |
| TxGNN disease-only component | 0.449 [0.338, 0.551] |

## What the results show
1. TxGNN as released is indistinguishable from our model (-0.013 [-0.120, +0.080]).
2. Direct-edge leakage is small: removing the pair's own edge changes almost nothing (-0.009).
3. Removing all of a drug's known indications costs ~0.11 (0.696 -> 0.589). That mixes leakage with the model being
   used on input it was not trained for, so it is a floor, not a clean leakage estimate.
4. Adding approval labels recovers the loss: XGB on masked embeddings reaches 0.701 (+0.112 over the raw masked score,
   CI just excludes zero). It does not beat our model or the same learner on our features.
5. TxGNN's disease component carries no detectable approval signal (~0.45, CI includes 0.5); the approval prior gets 0.64.
6. Fine-tuning only TxGNN's linear DistMult head (encoder frozen, masked embeddings) gives +0.084 [-0.069, +0.232] over
   zero-shot on the same embeddings, not significant. A head trained from scratch does as well (-0.004), so the pretrained
   relation vector adds nothing. Encoder fine-tuning was not pursued (pre-set stopping rule). See README.

7. **Compatibility vs. approval supervision** uses identical linear heads on the same masked embeddings and drugs,
   with only the labels changed (`compat_vs_approval.py`). The compatibility head (TxGNN's indication task, sampled
   unknown negatives, test relationships excluded) validates well on held-out compatibility labels (0.83–0.85).
   On FDA approval, approval − compatibility is −0.013 (median over 10 negative draws, range −0.032 to +0.013),
   and no CI excludes 0. A size, balance and drug-matched control gives the same result (−0.010). On these
   embeddings, approval supervision adds no detectable value over compatibility. See README.

## Where this leaves the argument
"Approval information improves disease selection over compatibility alone" is **directionally supported but not
robust**: it holds against masked TxGNN (about +0.11 to +0.12, CIs only just excluding zero) and shows no detectable
gain against TxGNN as released. In the controlled comparison, with the same embeddings, head and drugs and only
the labels swapped, approval labels do no better than compatibility labels (item 7). So the gain over masked
TxGNN comes from supervising a head at all, not from approval-specific supervision.

## Open caveats
* Disease mapping is unvalidated and has known errors (e.g. cytomegalovirus -> Burkitt lymphoma).
* Leakage is bounded, not resolved: weights were trained on those edges, and `approval_date` is empty, so no temporal split.
* Wide CIs (about +/-0.07 to 0.1) from a 146-drug sample.
* Many comparisons, one hypothesis: only XGB-B (strong) vs ours was named in advance; the rest is exploratory.
* 613 of 723 covered test drugs also appear in training (other indications).

## Possible next steps
* "Compatible-but-failed" lift analysis, and a test of whether TxGNN adds anything beyond the disease prior.
* Positive control: does masked TxGNN still rank known indications highly?
* Add the standard all-pairs AUROC and a macro-averaged variant to `run.py`.
* Validate the disease mapping on a manually checked sample.

Details, run order and per-subset tables: `README.md`; numbers: `results.csv`.
