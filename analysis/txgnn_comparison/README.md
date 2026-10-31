# TxGNN vs our model — pooled within-drug AUC on the same test set

Question: for drugs with both an approved and a failed indication in the held-out test set, how often does
the pretrained TxGNN score the approved indication higher — compared with our molecule+disease model on
the *same* pairs? Metric is the pooled pair-weighted concordance AUC from `drug_disease_scan.py` /
Table S7; CIs are the drug-level cluster bootstrap from `analysis/common.py` (n_boot=1000, seed=0).

## Run

    uv run python analysis/txgnn_comparison/build_pairs.py                 # 1. pairs + our scores + TxGNN mapping
    txgnn/.venv/bin/python analysis/txgnn_comparison/score_txgnn.py        # 2. TxGNN scores (isolated env, CPU)
    txgnn/.venv/bin/python analysis/txgnn_comparison/score_txgnn_masked.py # 2b. edge-masked scores + disease means (~10 min)
    uv run python analysis/txgnn_comparison/xgb_prep.py                    # 4a. map all dataset rows to TxGNN nodes
    txgnn/.venv/bin/python analysis/txgnn_comparison/embed_txgnn.py        # 4b. TxGNN node embeddings (ctrl + strong-masked)
    uv run python analysis/txgnn_comparison/xgb_on_embeddings.py           # 4c. XGBoost on embeddings + own-feature control
    uv run python analysis/txgnn_comparison/run.py                         # 3. AUCs + bootstrap -> results.csv (run last)

Stage 2 needs the TxGNN setup in `txgnn/` (`txgnn/setup.sh`, see `txgnn/README.md`). Stage 1 asserts it
reproduces the scan basis (0.713, 208 drugs, 1,644 pairs) before writing anything.

## Setup

* **Our model:** `repro/models/molecule_disease.pkl` (byte-identical to `drug-approval-forecasting/models/`).
* **Pairs:** held-out test rows, one per (DrugBank drug, ICD-code set) — the Table S7 basis.
* **TxGNN score:** raw `indication` logit of the pretrained Explorer checkpoint (`full_graph`, CPU, no
  training). Drugs map by exact DrugBank id. Diseases map ICD-10 -> MONDO (TxGNN's own `mondo_references.csv`)
  -> TxGNN disease node(s): exact code, else code cut to 5 chars, else to 3 chars. TxGNN scores one disease
  node at a time, so an ICD set that maps to several nodes needs a rule: **mean** over its nodes (primary),
  or **max** (sensitivity; optimistic — more nodes means a higher best score by chance). Our model needs no
  such rule: it encodes the whole ICD set at once into one multi-hot vector. Pairs mapping to exactly one
  node need no rule at all and are reported separately (`covered_single_node`).
* **prior:** train-set approval rate of the ICD set, no drug information. A within-drug AUC above 0.5 for
  it means a drug's approved indications tend to be the historically easier diseases.
* Every subset re-applies the eligibility rule (>=1 approved and >=1 failed indication among its pairs).

## Results (`results.csv`)

Pooled within-drug AUC; TxGNN column = mean over mapped nodes (primary), max in brackets.

| subset | drugs / pairs | ours | prior | TxGNN mean [max] | TxGNN(mean)−ours (95% CI) |
|---|---|---|---|---|---|
| all scan pairs | 208 / 1,644 | 0.713 | 0.649 | n/a | n/a |
| covered (drug and disease map) | 146 / 785 | 0.709 | 0.641 | 0.696 [0.715] | −0.013 [−0.120, +0.080] |
| covered, no KG drug-disease edge | 123 / 635 | 0.667 | 0.609 | 0.650 [0.673] | −0.017 [−0.163, +0.092] |
| **single-node only** (no aggregation) | 63 / 198 | **0.803** | 0.644 | 0.699 | **−0.104 [−0.278, +0.055]** |
| single-node, no KG edge | 50 / 166 | 0.789 | 0.627 | 0.678 | −0.111 [−0.306, +0.073] |

By ICD-match tier (covered, max aggregation, from an earlier run): exact 91 drugs / 352 pairs, 5-char 16 / 47,
3-char 6 / 8 — all differences' CIs span zero (the last two are tiny); see `results.csv`.

**Reading.**
* Over all covered pairs TxGNN (mean) is statistically indistinguishable from our model (−0.013, CI ±0.1).
* On pairs that map to one TxGNN node — where no aggregation choice exists and the mapping is most
  specific — our model is ahead by about 0.10, driven by our model doing *better* there (0.803 vs 0.709
  overall) while TxGNN stays ~0.70. The CI still includes zero (63 drugs), so this is suggestive, not
  established. Single-node pairs are a selected subset (specific, well-mapped diseases), so it does not
  generalize automatically to the full set.
* Both are only modestly above the disease-prior baseline on the covered set (ours−prior +0.068, CI touches
  zero; TxGNN−prior +0.055, CI spans zero). On single-node pairs our model clearly beats the prior
  (+0.159, CI +0.07 to +0.26); TxGNN does not (+0.056, CI spans zero).

## Leakage test (`score_txgnn_masked.py`)

The checkpoint was fit on every KG drug-disease edge. Among covered pairs, a direct KG edge exists for 15.3% of
approved vs 1.2% of failed pairs (any relation: 16.9% vs 4.9%); among pairs with no direct edge, an
adjacent-disease (`disease_disease`) edge for the same drug exists for 14.8% of approved vs 2.5% of failed. So
leakage favours the approved side. Weights are untouched; edges are removed from an in-memory graph:

* **weak**: the scored pair's own indication / contraindication / off-label edges (89 + 38 + 12, plus reverses).
* **strong**: every drug-disease edge of all 723 evaluated drugs (3,550 + 10,482 + 1,245, plus reverses).

Only message passing sees the masked graph. TxGNN's prototype step reads per-disease degrees and a key set
against a similarity matrix precomputed on the original graph (masking it breaks the index), so the *number*
of drugs per disease stays visible. Checks: the unmasked control matches stage 2 (max diff 1.8e-6); pairs that
had a direct edge drop by 1.5 logits under weak masking.

Covered set (146 drugs / 785 pairs), pooled within-drug AUC:

| score | AUC | vs unmasked TxGNN |
|---|---|---|
| ours | 0.709 | |
| prior (disease approval rate) | 0.641 | |
| TxGNN, unmasked | 0.696 | |
| TxGNN, weak mask | 0.687 | −0.009 [−0.026, +0.003] |
| TxGNN, strong mask | 0.589 | −0.107 [−0.192, −0.023] |
| TxGNN disease-only (mean over evaluated drugs), unmasked / strong | 0.449 / 0.483 | |
| TxGNN − its disease mean (drug-specific part), unmasked / strong | 0.720 / 0.673 | |

* Strong-masked TxGNN − ours: −0.120 [−0.244, −0.003]; strong-masked TxGNN − prior: −0.052 [−0.176, +0.068].
* Cross-checks that need no masking (unmasked scores): dropping pairs with a direct or adjacent-disease edge
  (103 drugs / 461 pairs) gives ours 0.674, TxGNN 0.659 (strong 0.590). Drugs with no KG drug-disease edge
  at all: only 14 drugs / 34 pairs, ours 0.735, TxGNN 0.721, too small to conclude anything.
* Single-node pairs (63 drugs): ours 0.803, TxGNN 0.699 → weak 0.689 → strong 0.629; strong-masked TxGNN − ours
  −0.174 [−0.342, −0.035].

**Reading.**
* Removing the pair's own edge changes almost nothing, so direct edge leakage is not what drives TxGNN's score.
* The strong mask costs ~0.11 AUC, and the pair-exclusion cross-check agrees in direction only (−0.04). Strong
  masking also puts every drug off-distribution (pairs without edges shift by +3.9 logits on average), so the
  drop mixes leakage with TxGNN not being built for drugs with no known indications. It is a floor, not
  an estimate of the leak.
* TxGNN's unmasked score is not driven by disease identity: its disease-only baseline is 0.449 [0.338, 0.551],
  indistinguishable from chance (not significantly below it), unlike the prior (0.641); our model beats it by
  +0.180 [+0.035, +0.331]. Removing that disease component raises
  AUC to 0.720 (unmasked) / 0.673 (strong). The disease means use no labels, but this residual is a
  post-processed TxGNN score, not TxGNN's own output.

## XGBoost on TxGNN embeddings (`xgb_on_embeddings.py`)

Can supervised training on our labels extract more from TxGNN's representation than its zero-shot score does?
Final-layer 512-d node embeddings (match the authors' `node_emb.pkl` to 1.4e-5) feed an XGBoost trained on the
7,060 covered training rows (1,542 drugs); tested on the same 785-pair covered set. Disease = mean embedding of
the ICD set's mapped nodes. **Strong-masked** embeddings (all drug-disease edges of all 1,749 dataset drugs
that are in TxGNN removed) are the headline; unmasked are an upper bound. Hyper-parameters (depth x
colsample) come from 3-fold drug-grouped CV on training rows; scores are 5-seed means. Primary comparison,
named in advance: **B, strong-masked, vs ours, covered set**; the rest is exploratory.

| Model (covered, 146 drugs / 785 pairs) | AUC [95% CI] |
|---|---|
| ours | 0.709 [0.644, 0.774] |
| prior | 0.641 [0.573, 0.726] |
| TxGNN raw score, strong-masked | 0.589 [0.508, 0.660] |
| **XGB-B** [drug, disease, drug*disease], strong | **0.701 [0.638, 0.756]** |
| XGB-A [drug, disease], strong | 0.700 [0.636, 0.764] |
| XGB-C [disease only], strong | 0.625 [0.546, 0.708] |
| XGB-B, unmasked | 0.705 [0.627, 0.783] |
| XGB-A / XGB-C, unmasked | 0.723 [0.657, 0.797] / 0.646 [0.569, 0.725] |
| control: same XGBoost on our 100 features, covered train rows | 0.724 [0.652, 0.792] |

Differences: XGB-B(strong) − ours −0.008 [−0.076, +0.050]; − TxGNN raw (strong) +0.112 [+0.016, +0.221];
− prior +0.060 [−0.046, +0.153]; − XGB-C +0.076 [−0.015, +0.166]; − control −0.023 [−0.098, +0.044].
Unmasked − strong (XGB-B) +0.004 [−0.065, +0.082]. Single-node pairs (63 drugs): XGB-B(strong) 0.730 vs ours
0.803 (−0.073 [−0.194, +0.031]); control 0.808.

* Supervision recovers about 0.11 AUC over TxGNN's raw masked score, bringing it level with our model; it does
  not beat it. It also does not beat the same learner on our features trained on the same rows.
* Masking makes no difference once a model is trained on top (+0.004), unlike the raw score (−0.107).
* Disease embedding alone is about at the prior (0.625 vs 0.641); the drug-disease interaction adds +0.076, CI
  spanning zero, so it is not established that the embeddings carry drug-specific approval signal.
* Caveats: 613 of 723 covered test drugs also appear in training (other indications), so a drug embedding can
  act as a drug identifier; our model has the same property. CIs resample test drugs only, not retraining.
  Embeddings are from one checkpoint; training sees only covered rows (61% of the data).

## Caveats

* **Coverage.** 1,529 of 2,458 pairs (62%) have both a drug and a disease in TxGNN; after eligibility that is 146
  of 208 drugs. TxGNN is not evaluated on the rest, so the covered-subset comparison is the fair one; the
  208-drug 0.713 is our model only.
* **Disease mapping is noisy.** A spot audit found clear errors even at the exact tier (e.g. cytomegalovirus
  -> Burkitt lymphoma, pain -> dyspepsia, type 2 diabetes -> type 1 diabetes at the 3-char tier). A crude
  lexical check (a mapped node name shares a content word with the indication) passes 83% of pairs
  (exact 87%, 5-char 71%, 3-char 81%). Restricting to the passing pairs (107 drugs / 510 pairs) gives
  ours 0.719, TxGNN 0.706 (mean) / 0.735 (max) — same picture. That check was run ad hoc and is not part
  of `run.py`.
* **Leakage.** See the leakage test above. Not resolved: `approval_date` is empty, so I cannot tell whether a
  KG edge predates an approval, and an ICD-to-node mapping miss can hide the node that carries the edge from the
  weak mask and the pair-exclusion subsets (the strong mask covers it for evaluated drugs).
* **Different targets.** TxGNN scores "is the drug indicated for the disease"; our labels are trial
  approval vs failure. Public issues (mims-harvard/TxGNN #25, #29) report the released checkpoints
  underperforming the paper.
* Fidelity: the CPU/DGL 0.9.1 setup reproduces the authors' saved node embeddings to float precision
  (`txgnn/README.md`).
