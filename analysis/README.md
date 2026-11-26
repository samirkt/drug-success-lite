# Post-hoc disease-selection analyses

Read-only analyses over the saved per-example predictions in
`runs/<exp>/predictions.parquet` (plus `data/datasets/ours_di.parquet` for the
seen/unseen lookup). Nothing here trains models or writes outside `analysis/`.
Each experiment directory holds its script and its raw `results.csv`; every
`run.py` opens with a hard-coded config block (model run names) you can edit to
re-run on different ablations — any run with a `predictions.parquet` on the
same 2,637-row test set drops in.

All confidence intervals are **drug-level (cluster) bootstrap** percentile CIs
(resample eligible drugs with replacement, n_boot=1000, seed=0, 95%), computed
from per-drug sufficient statistics in `common.py`. One resample serves every
model column, so between-model deltas are paired.

## Main-result figures (`plot_all.py`)

    uv run python analysis/plot_all.py                 # every plugin, then opens the combined PDF
    uv run python analysis/plot_all.py --only clinvec,cluster_ci --no-open

Each analysis directory with saved results has a `plot_results.py` plotting plugin. The plugin draws the headline
result from the files already in that directory and never re-runs the analysis. The plots are mostly bar charts
with 95% CI error bars and a short caption. `plot_all.py` finds and runs every plugin. It writes
`<dir>/main_results.png` and `figures/<dir>.png`, plus `figures/all_analyses.pdf` (an index page, then one page per
analysis), and opens the PDF. To run one plugin on its own, use `uv run python analysis/<dir>/plot_results.py`.

A plugin defines `TITLE`, `DESCRIPTION` and `plot() -> Figure`. Shared styling and helpers (`bar_ci`,
`grouped_bar_ci`, `legend`, `finish`, `row`, `parse_ci`, `wilson`) are in `plotkit.py`. `significance/`,
`repurposedrugs/` and `txgnn_combined/` have no saved results, so they have no plugin.

## Data basis (read before comparing to Table S7)

These analyses recompute within-drug AUC directly from the run predictions,
keying drugs by the `example_id` prefix (`db:<DrugBankID>`), which yields
**212 eligible mixed-outcome drugs / 1,721 pairs**. Published Table S7
(208 drugs / 1,644 pairs, pooled AUC 0.675) was computed from the served
molecule+disease model's scan CSV with drug-*name* keying — a sibling basis,
not the same numbers. Eligibility rule is identical: ≥1 approved AND ≥1 failed
indication in the test set. Pooled AUC is pair-weighted:
`(Σconc + 0.5·Σtie) / Σpairs` across eligible drugs.

## A. `conditional_ablation/` — is disease selection more than molecule quality or disease propensity?

    uv run python analysis/conditional_ablation/run.py

Within-drug AUC for molecule-only / disease-only / molecule+disease / full
model, with paired deltas vs the full model.

Interpretive note: **molecule-only is 0.5 by construction** — a molecule-only
model assigns the same score to every indication of a drug (verified: 0 of
1,137 test drugs have >1 distinct score), so all within-drug pairs are ties.
Its row is the floor, not a fitted result.

## B. `novel_molecule_slice/` — does the signal generalize to unseen molecules?

    uv run python analysis/novel_molecule_slice/run.py

Full-model within-drug AUC for seen vs unseen drugs (membership via
`dsm.stratify.seen_lookup`, reproducing the published 2,270/367 row split),
plus the seen−unseen delta. Caveat: only **8 eligible unseen drugs / 38
pairs** — the unseen estimate is severely underpowered; treat its CI, not its
point estimate, as the result. `novel_molecule_lodo/` re-runs it as leave-one-drug-out CV over all 711
mixed-outcome drugs.

## C. `selection_simulation/` — does the signal improve the actual decision?

    uv run python analysis/selection_simulation/run.py

Per eligible drug, each selector picks its top-scored indication; hit = that
indication was approved. Selectors: full model, disease-only model, and an
analytic random baseline (per-drug `n_approved / n_indications`, no sampling
noise). The disease-only baseline deliberately uses the disease-only *model's*
scores rather than historical per-disease base rates, which are computed over
all splits and could leak test labels.

## D. Cluster bootstrap

Not a separate directory — `common.cluster_bootstrap`, used by A–C.

## `outcome_maturity/` — is performance robust to outcome maturity / censoring?

    uv run python analysis/outcome_maturity/run.py

Reviewer response: test-set label counts and Ongoing-exclusions by
program-start year (`counts_by_year.csv`), plus main ROC/PR recomputed on
cumulatively mature test subsets (start year ≤ 2021…2024 vs full), with
drug-cluster bootstrap CIs (`results.csv`). Outcomes observed through
2026-05-07 (max registry update). Headline: ROC-AUC is stable-or-higher on
mature subsets with ranking preserved; PR-AUC declines track the base rate
(23.7% → 14.1%), not discrimination. Manuscript prose in
`manuscript_notes.md`.

## `cluster_ci/` — main-table CIs with drug-level clustering

    uv run python analysis/cluster_ci/run.py

Reviewer response: Table-2 ROC/PR CIs recomputed with a drug-cluster
bootstrap (resample drugs, not rows; `common.cluster_bootstrap_rows`), side
by side with the published row-iid CIs, plus **paired** cluster deltas vs the
full model. Cluster CIs are 16–49% wider; all pairwise orderings still hold
(full − molecule+disease ΔROC 0.019 [0.002, 0.034]). Replacement wording for
the overlapping-CI sentence in `manuscript_notes.md`.

## `interaction_test/` — drug × disease interaction vs additive models

    uv run python analysis/interaction_test/run.py [--smoke]

Tests whether models learn *which diseases* a drug succeeds in, or only
general drug/disease propensity. Identical features (molecule PCA-50 +
ICD-SVD-50) and splits for an **additive** model (XGB with
`interaction_constraints` separating the blocks; logistic regression) and an
**interactive** one (unconstrained XGB; logreg + 20×20 cross-features).
Unlike the other analyses this **trains models**. Evaluated on the temporal
split (seen drugs) and drug-grouped 5-fold CV ×3 (unseen drugs), reporting
overall AUC vs within-drug AUC with drug-cluster bootstrap CIs on the
interactive − additive delta (`results.csv`, `deltas.csv`). Includes an
additivity check and a within-drug label-permutation null. Criterion
(pre-registered): within-drug Δ ≥ ~0.03 with CI excluding 0 while overall Δ <
~0.01.

## `bilinear_interaction/` — neural additive vs bilinear drug × disease model

    uv sync --group analysis   # torch, analysis-only dependency group
    uv run --group analysis python analysis/bilinear_interaction/run.py [--smoke] [--w-l2 1e-2 --tag wl2_1e-2]

**Trains models.** Four small PyTorch nets (drug-only, disease-only, additive
`f_d + f_s`, bilinear `f_d + f_s + z_dᵀWz_s`) on the abl_md 50-d molecule /
disease blocks (loaded from the saved `runs/abl_md` pipeline). The temporal
split, stratified inner-val early stopping, and 5 seeds are shared by all
models. Additive and bilinear share identical init and batches per seed, so
the interaction term is the only difference. The script reports ROC/PR,
within-drug AUC, and seen/unseen results, plus paired drug-cluster bootstrap
CIs on bilinear − additive. It also writes `xgb_reference.csv`, which holds
existing XGB numbers only (nothing is re-run). Result: ΔROC −0.006 [−0.013,
0.001] and Δwithin-drug +0.012 [−0.033, 0.070], so there is no detectable
interaction gain, which matches the XGB `interaction_test/`. See `notes.md`.

## `novelty_value/` - do biological features matter more for novel drugs?

Post-hoc over the saved `abl_*` predictions (no training). Novelty = max ECFP4 Tanimoto to any other train+valid drug; AUC per model x novelty tertile (all test drugs and unseen-only), paired drug-cluster bootstrap deltas, and the low-minus-high similarity contrast for (full - molecule) and (md+X - md), X in {target, pathway, ADMET}. `uv run python analysis/novelty_value/run.py` -> `results_auc.csv`, `results_delta.csv`; write-up in `manuscript_notes.md`.

## `unseen_drug_cv/` - within-drug disease selection on unseen drugs

    uv run python analysis/unseen_drug_cv/run.py

The temporal test set has only 7 unseen drugs with mixed outcomes. This analysis runs a drug-grouped 5-fold CV
(10 repeats) of the served molecule+disease recipe over all 14,134 rows, which gives 711 mixed-outcome drugs. It
has a paired seen-drug control and disease-only / prior baselines.
* Unseen drugs: pooled within-drug AUROC 0.622, vs disease prior 0.651.
* Seen drugs on identical comparisons: 0.697. Seen − unseen +0.073, CI > 0 in 10/10 repeats.
* Full model (adds target / pathway / ADMET): unseen 0.637 (≈ prior), seen 0.708, gap +0.070 (10/10).

See `unseen_drug_cv/README.md`.

## `novel_molecule_lodo/` - novel-molecule slice as leave-one-drug-out CV

    uv run python analysis/novel_molecule_lodo/run.py      # ~85 min on 14 cores, resumable

**Trains models.** This repeats `novel_molecule_slice/` over all 14,134 repro rows (711 mixed-outcome drugs).
* Unseen = leave-one-drug-out. Seen = leave-one-pair-out: the two compared rows are held out and the drug's other
  rows stay in training. Both arms score identical comparisons (636 drugs / 28,630 pairs).
* Full model, unseen: 0.659 [0.626, 0.691], vs 0.632 [0.50, 0.94] in the 8-drug slice. That equals the disease
  prior (0.658).
* Seen − unseen (paired, pooled): full +0.060 [+0.031, +0.097], molecule+disease +0.075 [+0.040, +0.112]. Drug-macro
  it is +0.010 [−0.009, +0.028].

See `novel_molecule_lodo/README.md`.

## `evidence_stratified/` - does the gap to masked TxGNN grow as disease evidence falls?

    uv run python analysis/evidence_stratified/run.py

Post-hoc over the `txgnn_comparison/` scores (no training). Stratifies by the number of non-evaluated drugs with a KG indication edge to the disease (0 / 1-4 / 5+).
* Ours - masked TxGNN: Low +0.043, Medium +0.289, High +0.129.
* Low - High: -0.086 [-0.394, +0.312]. The hypothesis is not supported, but the test is underpowered (327 of 785 comparisons stay within a level).
* Full model (`run_full.py`): Low - High -0.062 [-0.380, +0.319], same conclusion; full - molecule+disease overall -0.001 [-0.036, +0.031].
See `evidence_stratified/RESULTS.md`.

## `within_disease_feasibility/` - how much data supports within-disease drug comparison?

    uv run python analysis/within_disease_feasibility/run.py

Counts only, no training. Drug = molecule (canonical SMILES); comparison = approved x failed drug in the same disease.
* Cohort: test 205 diseases / 1,831 comparisons, but only 20 / 45 when both drugs are unseen in train. Full 727 / 52,336; drug-grouped 5-fold about 10,443.
* Precedent: 87.5% of test rows have an earlier different drug in the same disease, but the median nearest Tanimoto is 0.167 and only 12.2% reach 0.3.
* Subgroups: comparison and coverage counts for CNS, solid and heme oncology, a rare-disease proxy, and antibacterials. The no-ICD filter removes about 91% of labeled solid-oncology rows.

See `within_disease_feasibility/RESULTS.md`.

## `similarity_concordance/` - do chemically similar same-disease drugs share approval outcomes?

    uv run python analysis/similarity_concordance/run.py && uv run python analysis/similarity_concordance/plots.py

A retrospective association study over 204,972 within-disease molecule pairs in 727 mixed-outcome diseases. The null permutes labels within each disease, and CIs are the union of disease- and molecule-cluster bootstraps.
* Concordance (sharing the outcome) is not elevated for similar pairs: at T>=0.4 it is -0.015 [-0.073, 0.045] relative to the disease base rate.
* Similar pairs are enriched for approved molecules (+9.5 pts), which lowers concordance. Their outcomes are also positively associated: φ 0.25 vs null 0.07, and P(partner approved | approved) is 1.8x the null.
* The result is robust to removing identical molecules, nonspecific diseases and the largest diseases. It mostly disappears (underpowered) when molecules approved elsewhere are excluded, so drug-level propensity remains a competing explanation.
* Shared targets show a comparable association even among dissimilar pairs.

See `similarity_concordance/RESULTS.md`.

## `drug_propensity_concordance/` - does similarity predict same-indication approval beyond a drug's track record?

    uv run python analysis/drug_propensity_concordance/run.py && uv run python analysis/drug_propensity_concordance/plots.py

Follow-up to `similarity_concordance/`, on the same 204,972 pairs. It adds a drug + disease null. Within each disease the approval count is fixed, and approvals are drawn with odds exp(β·logit r). r is the molecule's smoothed approval rate in diseases sharing no ICD-10 code with this one. This is the conditional-logit null, with β = 0.89. CIs are the union of disease, molecule and two-way cluster bootstraps.
* At T>=0.4, P(partner approved | approved) is 0.471 vs 0.287 expected: lift 1.64x [1.13, 2.24], down from 1.82x under the disease null. φ excess is +0.154 [-0.035, 0.325], down from +0.177. The association rises with similarity (FE slope +0.33 [0.06, 0.68]).
* The adjustment is weak, even in synthetic pure-propensity worlds. The evidence is a calibration instead. Drug-quality-only worlds whose histories match the real data (β and analogue history correlation) give φ excess of at most 0.11 (mean 0.05) and lift of at most 1.26x. Drug-level propensity therefore explains roughly a third of the association at most.
* Robust to identical/same-parent molecules, nonspecific diseases, largest diseases, train-only data, equivalence and disease definitions, propensity model form, and deep-history pairs. Disease-equal estimates are inconclusive. A shared target carries the signal independently of similarity. Similarity beyond a shared target is not estimable (57 pairs).

See `drug_propensity_concordance/RESULTS.md`.

## `txgnn_cv/` - is ours > TxGNN on single-node diseases real? (10-fold CV)

    uv run python analysis/txgnn_cv/build_pairs.py && txgnn/.venv/bin/python analysis/txgnn_cv/score_txgnn_cv.py && uv run python analysis/txgnn_cv/run.py

A cross-validated version of `txgnn_comparison/`. Every (drug, ICD set) pair in the dataset gets an out-of-fold score. Ours and the prior are refit per fold. TxGNN uses the released checkpoint with the held-out fold's own KG edges removed (no retraining). The design is 10 folds × 5 repeats, with whole drugs held out (unseen) or each drug's indications split in two halves (seen).
* Single-node diseases, TxGNN − ours: seen +0.001 [−0.047, +0.048] (240 drugs); unseen +0.025 [−0.024, +0.068] (308 drugs). The original test-set result was −0.114 [−0.287, +0.046] (63 drugs).
* With KG edges removed (the leakage-robust view): −0.017 in both designs, CIs about ±0.05.
* The original gap was noise. It sits in the test period, where the disease prior alone scores about 0.80.

See `txgnn_cv/README.md`.
