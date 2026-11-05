# TxGNN vs our model — pooled within-drug AUC on the same test set

> **Counting note.** In `results.csv` and the tables, "pairs" means approved-vs-failed *comparisons* within a drug (the unit the AUROC is computed over), not drug-indication rows. E.g. the covered set is 146 drugs / 623 drug-indication rows / 785 comparisons. Row counts: 2,458 test pairs, 1,529 covered, of which 119 have a direct KG edge.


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
    txgnn/.venv/bin/python analysis/txgnn_comparison/export_head.py        # 4d. DistMult head inputs (post-prototype), ~40 s
    uv run python analysis/txgnn_comparison/finetune_head.py               # 4e. fine-tune the head on our labels, ~20 s
    uv run python analysis/txgnn_comparison/compat_vs_approval.py          # 5. compatibility vs approval heads, ~4 min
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

## Fine-tuned DistMult head (`export_head.py`, `finetune_head.py`)

Does supervision help when it goes through **TxGNN's own scoring function**? TxGNN's indication score is
`(h_drug ⊙ z_disease) · w0`, where `z_disease` is the disease embedding *after* the prototype step and `w0` is the
`rev_indication` row of `w_rels`. With the encoder frozen, fine-tuning that head is logistic regression on the 512
features `x = h_drug ⊙ mean_nodes(z)`: `logit = x·w + b`, class-weighted BCE + `λ/2·||w − w_ref||²`, L-BFGS.
That is 513 parameters, so the whole stage takes about 1 min on a laptop CPU (export 40 s, fit 20 s).
* Variants:
  * `head_strong` (primary): strong-masked embeddings, initialized at and pulled toward `w0`.
  * `head_ctrl`: the same on unmasked embeddings.
  * `head_scratch_strong`: strong-masked embeddings, initialized at and pulled toward 0.
* All three share the same frozen pretrained encoder, so pretrained vs scratch tests the **pretrained scoring
  vector `w0`, not encoder pretraining**.
* Zero-shot baselines (`txgnn_w0_*`) are `w = w0` on the **exact same** embeddings. The strong mask removes all
  drug-disease edges of all 1,749 dataset drugs, as in the XGB analysis. That differs from the
  evaluated-drugs-only mask behind `txgnn_strong` (0.589), so the fine-tuning lift is measured against
  `txgnn_w0_strong`.
* λ (1e-4…1e2) is picked per variant by 3-fold drug-grouped CV on training rows. The folds hold 157 / 145 / 144
  eligible drugs (3,270 / 2,503 / 3,149 comparisons; at least 50 is asserted). `w = w0` is scored on the same folds.
* Checks:
  * The ctrl reconstruction matches `txgnn_scores.csv` (max diff 1.1e-5) and `txgnn_w0_ctrl` equals `txgnn_mean`.
  * Strong drug embeddings equal `emb_strong.npz`.

| Covered set (146 drugs / 785 comparisons) | AUC [95% CI] |
|---|---|
| ours | 0.709 [0.644, 0.774] |
| TxGNN zero-shot, unmasked (`txgnn_w0_ctrl`) | 0.696 [0.612, 0.757] |
| TxGNN zero-shot, strong (`txgnn_w0_strong`) | 0.578 [0.485, 0.665] |
| **head_strong** (λ=0.01, cos(w, w0)=0.42) | **0.662 [0.580, 0.738]** |
| head_scratch_strong (λ=0.01) | 0.666 [0.591, 0.734] |
| head_ctrl (CV chose λ=100, i.e. w ≈ w0) | 0.705 [0.619, 0.768] |
| leakage diagnostic: original indication degree alone | 0.580 [0.513, 0.646] |

Differences:
* Fine-tuning lift, **head_strong − txgnn_w0_strong: +0.084 [−0.069, +0.232]** (primary).
* head_strong − head_scratch_strong: −0.004 [−0.017, +0.013].
* head_ctrl − txgnn_w0_ctrl: +0.009 [−0.002, +0.019].
* head_strong − ours: −0.047 [−0.106, +0.025].
* head_strong − xgb_B_strong: −0.039 [−0.118, +0.046].

On pairs with no direct or adjacent-disease edge (103 drugs), the lift is +0.000 [−0.142, +0.138]. On single-node
pairs (63 drugs) it is +0.116 [−0.061, +0.308].

**Reading.**
* Retraining the head on masked embeddings moves the CV score from 0.555 (w0) to 0.619 and the test score from
  0.578 to 0.662, but the test CI spans zero. On the cleanest subset the gain is nil.
* The pretrained `w0` contributes nothing once the head is fit. The scratch head is indistinguishable, and the
  chosen head is far from `w0` (|w − w0| / |w0| = 1.11). The masked embeddings carry some label-relevant signal
  that a linear head can pick up, but TxGNN's learned relation vector is not what holds it.
* Unmasked, CV keeps the head at `w0`: there is nothing to gain over the released head.
* A linear head stays below our model and below XGB-B on the same embeddings (both CIs span zero).

**Prototype-step leakage.** Message passing runs on the masked graph: 0 drug-disease edges of masked drugs remain
(asserted). The prototype similarity profiles use only `disease_disease` and `rev_disease_protein` edges, which the
mask leaves byte-identical (asserted), so the similarity matrix cannot carry masked edges. Prototype keys are taken
from the masked `h`. Two channels stay open:
1. **Disease degree.** The key set and the rarity coefficient read each disease's indication degree from the
   original graph. Taken alone, that degree scores 0.580 within-drug, the same as `txgnn_w0_strong` (0.578;
   difference −0.002 [−0.134, +0.117]). So the zero-shot masked score is no better than this residual
   disease-popularity channel. It is a count, not drug identity.
2. **Weights.** Layer weights, `w0` and the input embeddings were trained on the full KG, including the masked edges.
   No inference-time mask removes that, and it applies to every strong-masked number in this README.

Further caveat: 613 of 723 covered test drugs also appear in training (other indications).

**Stopping rule (pre-set).** Full encoder fine-tuning would be considered only if `head_strong` beat
`txgnn_w0_strong` with a CI excluding zero while still trailing ours / `xgb_own`. The CI spans zero, so it is not
pursued.

## Compatibility vs. approval supervision (`compat_vs_approval.py`)

Does training on FDA approval outcomes capture anything that training on therapeutic compatibility does not? Two
identical heads are trained, differing **only in their labels**:
* **Inputs:** the same frozen strong-masked TxGNN embeddings (`head_strong.npz`).
* **Head:** the same linear DistMult head (`finetune_head.fit`), with scratch init `w_ref = 0`, not TxGNN's `w0`,
  which is itself compatibility-trained.
* **Training:** the same class weighting and the same λ grid, chosen by 3-fold drug-grouped CV on each model's
  own labels.
* **Drugs:** the same 1,542 covered training drugs.

The two label sets:
* **B (approval)** uses our covered training rows, FDA approved vs. not. It reproduces `head_scratch_strong`
  exactly (max diff 4e-16).
* **A (compatibility)** follows TxGNN's own indication task:
  * Positives are KG `indication` edges.
  * Each positive gets one negative from the same drug: an *unknown* pair drawn uniformly from TxGNN's `fix_dst`
    pool (the 1,339 diseases with ≥ 1 indication edge in its graph). Every disease the drug has any KG edge to
    is removed from the pool first.
  * There are 10 independent negative draws, each fitted and evaluated separately and never averaged.
* **A_matched** subsamples A toward B's per-drug row count and positive rate (details below).

**Leakage.** For every test row of a TxGNN drug, the following are removed from that drug's positives and from its
negative pool, under any relation (indication, contraindication or off-label):
* the pair's mapped nodes;
* their `disease_disease` neighbours;
* every node that any of its ICD codes reaches at any mapping tier.

That is 25,434 (drug, node) exclusions on 822 drugs. They remove 209 of 6,060 indication edges. Another 14 edges
point to diseases that are not in TxGNN's graph and are dropped, which leaves 5,837 positives on 918 drugs. Asserts
check that no excluded or known pair is in A's training set. The strong mask keeps all of these drugs' drug-disease
edges out of message passing, so A cannot read its own labels from the graph. Not removable: the encoder weights,
input embeddings and prototype degree counts were fit on the full KG, including the test edges. This applies to A
and B equally.

**Training data (`compat_labels_summary.csv`, draw 0)**

| | rows | drugs | positives (rate) | drugs with both classes | within-drug comparisons | distinct disease nodes | ICD-letter TVD vs B |
|---|---|---|---|---|---|---|---|
| B approval | 7,060 | 1,542 | 1,181 (16.7%) | 446 | 8,922 | 2,840 | 0 |
| A compatibility | 11,674 | 918 | 5,837 (50%) | 918 | 191,931 | 1,336 | 0.25 |
| A_matched | 6,676 | 1,487 | 797 (11.9%) | 349 | 6,671 | 1,053 | 0.06 |

A differs from B in size (1.7× the rows, 21× the within-drug comparisons) and in balance, and covers only drugs
that have KG indications. Its disease mix also differs: total variation 0.25 over ICD letters. 32% of A's
positive rows use a disease node that is also a mapped test node of *some other* drug, which is allowed because
same-drug pairs are excluded.

**Matched sample (`compat_matching.csv`).** Each B drug gets B's negative count; negatives are drawn preferring a
node whose ICD letter matches the corresponding B row (achieved in 100% of rows). Positives are min(B's
positives, available KG indications), chosen by ICD letter where possible (achieved in 64%). All 1,542 drugs are
kept and reported:

| status | drugs | target rows / pos | achieved rows / pos |
|---|---|---|---|
| matched | 1,331 | 5,577 / 685 | 5,577 / 685 |
| partial (too few KG indications) | 59 | 567 / 229 | 450 / 112 |
| unmatchable (no KG indications) | 152 | 916 / 267 | 649 / 0 |

55 of the 152 unmatchable drugs have only approved rows in B, so they get no A_matched rows at all. Matching
reaches B's size (95% of rows) and drug distribution. Its positive rate is lower (11.9% vs 16.7%), because the
drugs that are hardest to match are approved drugs with no KG indication. The test cohort is unchanged.

**Validation of A (`compat_validation.csv`).** 20% of A's drugs were held out (184 drugs, 22,713 comparisons), with
λ chosen by CV on the rest. On held-out compatibility labels, A scores a within-drug AUROC of
**0.825–0.851 across draws**. The lowest CI lower bound is 0.688, so the requirement (lower bound > 0.5) holds in
all 10 draws. All-pairs AUROC is 0.846–0.862. TxGNN's `w0` on the same embeddings and labels scores 0.604–0.649.
So A learns compatibility well from these embeddings.

**Results, covered set (146 drugs / 785 comparisons), FDA approval labels (`compat_draws.csv`, `results.csv`)**

| model | within-drug AUROC [95% CI] |
|---|---|
| ours | 0.709 [0.644, 0.774] |
| prior | 0.641 [0.573, 0.726] |
| TxGNN zero-shot, same embeddings (`txgnn_w0_strong`) | 0.578 [0.485, 0.665] |
| **B approval** | **0.666 [0.591, 0.734]** |
| **A compatibility**, 10 draws | 0.653–0.697 (median 0.678) |
| A_matched, 10 draws | 0.657–0.691 (median 0.675) |

| draw | B − A [95% CI] | B − A_matched [95% CI] |
|---|---|---|
| 0 | −0.014 [−0.065, +0.051] | −0.009 [−0.093, +0.087] |
| 1 | −0.020 [−0.075, +0.043] | −0.014 [−0.072, +0.054] |
| 2 | −0.032 [−0.099, +0.046] | −0.009 [−0.089, +0.076] |
| 3 | +0.001 [−0.051, +0.058] | −0.006 [−0.086, +0.079] |
| 4 | −0.011 [−0.068, +0.055] | −0.023 [−0.104, +0.065] |
| 5 | −0.028 [−0.097, +0.053] | −0.025 [−0.101, +0.057] |
| 6 | +0.006 [−0.049, +0.072] | −0.022 [−0.100, +0.062] |
| 7 | +0.013 [−0.040, +0.077] | +0.009 [−0.053, +0.081] |
| 8 | +0.004 [−0.048, +0.066] | −0.010 [−0.066, +0.055] |
| 9 | −0.024 [−0.092, +0.048] | −0.009 [−0.080, +0.072] |
| **summary** | median −0.013, range [−0.032, +0.013]; CI excludes 0 in **0/10** | median −0.010, range [−0.025, +0.009]; **0/10** |

Other subsets (B − A median and range; no CI excludes 0 in any draw):
* no direct or sibling KG edge (103 drugs): −0.008 [−0.035, +0.004]; vs A_matched −0.008 [−0.030, +0.013]
* single-node (63 drugs): −0.033 [−0.066, +0.015]; vs A_matched +0.013 [−0.010, +0.030]

A − `txgnn_w0_strong` is +0.075 to +0.120 on the covered set (CI excludes 0 in 3 of 10 draws). A − prior is +0.011
to +0.056, CI spanning 0 in every draw.

**Reading.**
* Pre-set rule: approval supervision adds value only if B − A is positive with a CI excluding 0 in at least 8 of
  10 draws, and B − A_matched agrees in sign. It does not: B − A is centred slightly *below* zero
  (median −0.013), every CI spans 0, and the matched control agrees (median −0.010).
* The conclusion does not depend on which negatives were sampled. Across draws, B − A stays within ±0.03, and
  the sign changes only inside the noise.
* On these frozen embeddings, a linear head trained on compatibility ranks a drug's approved indications above
  its failed ones about as well as one trained on approvals. Both are below our model and near the prior.
* This is a null result with CIs of about ±0.06–0.09, not evidence that the two kinds of supervision are
  equivalent. It also holds only for a linear head on masked embeddings: a more flexible head or encoder
  fine-tuning (not run) could separate them.
* Not run: indication-vs-contraindication labels for A, off-label positives, and pulling B toward A's vector.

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
* **Different targets.** TxGNN scores "is the drug indicated for the disease"; our labels are FDA
  approval vs no FDA approval of the specific drug-indication pair. TxGNN's indication / off-label edges come from
  broader sources (other countries, other formulations, established off-label use), and this analysis matches
  drugs by DrugBank id, which collapses product-level formulations in our rows. Of 1,163 covered no-approval
  pairs, 14 are direct KG indication edges (e.g. itraconazole / coccidioidomycosis, AmBisome / leishmaniasis);
  some are formulation or mapping mismatches, not necessarily true compatible-but-unapproved pairs. Public issues (mims-harvard/TxGNN #25, #29) report the released checkpoints
  underperforming the paper.
* Fidelity: the CPU/DGL 0.9.1 setup reproduces the authors' saved node embeddings to float precision
  (`txgnn/README.md`).
