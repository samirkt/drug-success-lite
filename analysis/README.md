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

## `program_base_rate/` — does the model rank programs better than historical approval rates?

    uv run python analysis/program_base_rate/run.py      # ~35 s, no training

Program-level counterpart of `disease_base_rate_selection/`. It uses the released `repro/` models and their temporal
test predictions: 2,637 programs starting in 2020 or later, 624 approved, 1,137 drugs. The baseline is the approval
rate of training programs (repro train + validation, starting in 2019 or earlier) with the same set of 3-character
ICD codes, smoothed toward the training mean with pseudocount M ∈ {0, 1, 5, 10}. Sets with no match (7.3% of test
programs) get the mean. No test label is used. CIs and paired deltas come from a drug-cluster bootstrap.

| Selector | AUROC [95% CI] | PR-AUC | Brier | Cal. slope | ECE |
|---|---|---|---|---|---|
| full model | 0.771 [0.745, 0.796] | 0.559 | 0.148 | 0.71 | 0.043 |
| molecule + disease | 0.773 [0.747, 0.797] | 0.550 | 0.151 | 0.97 | 0.066 |
| molecule only | 0.721 [0.692, 0.746] | 0.419 | 0.200 | 1.00 | 0.191 |
| base rate (M=1) | 0.659 [0.635, 0.687] | 0.364 | 0.178 | 0.54 | 0.084 |

* Full − base rate, AUROC: +0.112 [+0.081, +0.143] at M=1; +0.10 to +0.13 across M, every CI excluding 0. For
  PR-AUC the gap is +0.195.
* For drugs unseen in training (367 programs), the full model scores 0.714 vs 0.625, Δ +0.090 [+0.014, +0.159].
* Programs starting in 2021 or earlier (1,486, more mature outcomes): Δ +0.114 [+0.068, +0.163].
* **Every model vs BR, AUROC (`comparisons.csv`), M=0 / M=1:**
  * Full: +0.103 / +0.112. Molecule + disease: +0.105 / +0.114. Molecule only: +0.053 / +0.062. All p < 0.002.
  * Disease only: −0.012 (p = 0.16) / −0.003 (p = 0.71).
  * Drugs unseen in training, full − BR: +0.075 (p = 0.06) at M=0, +0.090 (p = 0.03) at M=1.
* **Significance:** paired differences carry a two-sided bootstrap p from the same 1,000 drug-cluster draws as the CIs: p = 2·min(P(Δ ≤ 0), P(Δ ≥ 0)), resolved to about 0.002 and unadjusted. Figures mark p < 0.05 / 0.01 / 0.001 with \* / \*\* / \*\*\*: a bracket between two plotted values, or a star on a bar that is itself a difference. Helpers: `common.bootstrap_draws(_rows)`, `ci_from_draws`, `p_from_draws` and `plotkit.stars`, `sig_brackets`.
* **Ranking, not probabilities.** The full model is uncalibrated: its slope is 0.71, so its predictions are too
  extreme. On programs starting in 2021 or earlier it predicts an average 23.0% approval rate against 14.1% observed.
  On that subset the base rate has the lower ECE (0.037 vs 0.088), and the two have similar Brier scores. The
  approval rate also shifts over time: 16.0% in training, 23.7% in the test set, 36% for programs starting after
  2021, because the label policy keeps only resolved programs.
* Much of the program-level edge comes from the drug: molecule-only scores 0.721. Within-drug disease ranking is a
  separate question (see `disease_base_rate_selection/`, `unseen_drug_cv/`).

## `brier_comparison/` — are the calibrated probabilities more accurate than the baselines'?

Brier score of the Platt-calibrated full and molecule + disease models vs historical rates and TxGNN, on the full
holdout and on 2020–2021. Both models beat the drug rate, disease rate and TxGNN in both windows; they beat the combined
rate in 2020–2021 but not on the full holdout. See `brier_comparison/README.md`.

## `disease_base_rate_selection/` — does the model beat historical disease base rates?

    uv run python analysis/disease_base_rate_selection/run.py
    uv run python analysis/disease_base_rate_selection/buckets.py

Top-1 disease selection (as in `selection_simulation`) against a historical
base rate. Base rate for a held-out row = approval rate of the training rows
with **exactly the same set of 3-character ICD categories**, smoothed toward
the training mean g: `(approved + M*g) / (n + M)` (the `prior_score` formula,
M configurable, reported at 0/1/5/10). ICD sets with no training match get g.
Ties are averaged (mean label among tied top candidates), so the full-model
temporal hit is 0.653, not 0.656. Two settings: temporal (train <= 2019 ->
test >= 2020, 212 drugs; unseen key on 8.7% of eligible rows, median 15
matches) and drug-grouped CV (`unseen_drug_cv/oof_full.parquet`, base rate
refit on the other folds, 711 drugs, per-drug hits averaged over 10 repeats;
3.5% unseen, median 22 matches). CIs: drug-cluster bootstrap with paired deltas.

| setting | full | mol + disease | BR M=0 | BR M=1 | BR M=5 | BR M=10 | random |
|---|---|---|---|---|---|---|---|
| temporal | 65.3 [59.2, 71.7] | 57.5 [50.9, 63.9] | 57.7 [51.4, 64.0] | 56.4 [50.1, 62.7] | 56.4 [50.1, 63.0] | 56.0 [49.8, 62.3] | 40.7 |
| CV | 52.1 [49.5, 54.8] | 49.9 [47.2, 52.6] | 48.2 [45.1, 51.2] | 48.9 [45.6, 52.0] | 49.7 [46.5, 52.9] | 49.4 [46.0, 52.5] | 34.5 |

Paired deltas (pp), full − base rate: temporal +7.6 [0.0, +14.6] (M=0), +8.9
[+1.4, +16.2], +8.9 [+1.7, +15.9], +9.4 [+2.5, +16.3]; CV +3.9 [+0.9, +6.9],
+3.3 [+0.4, +6.3], +2.5 [−0.5, +5.5], +2.8 [−0.2, +5.7]. Molecule + disease
− base rate: CIs include 0 at every M in both settings. **Reading:** the full
model picks approved indications more often than the base rate, clearly on the
temporal test and by a smaller, borderline margin in CV; the molecule + disease
model only matches the base rate. Caveats: the models see richer disease
features (full code, category, block, chapter tokens) than the lookup; train
labels are current outcomes (slight look-ahead favouring the base rate); M is
not tuned, all four levels are reported. Outputs `results.csv`, `diagnostics.csv`.

**By disease history** (`buckets.py`, ~10 s). Candidates are restricted to a
bucket of training programs sharing the 3-character ICD set (same key and
training rows as the base rate; recomputed per CV fold), and drugs are kept if
still mixed-outcome. Full model − base rate (M=1), pp [95% CI]:

| bucket | temporal (drugs) | Δ | CV (drugs) | Δ |
|---|---|---|---|---|
| unseen (0)* | 8 | +26 [−4, +54] | 40 | +13 [+2, +23] |
| rare (1–4) | 25 | +13 [−12, +34] | 141 | −1 [−8, +6] |
| sparse (0–4) | 43 | +2 [−16, +22] | 159 | −2 [−8, +5] |
| uncommon (5–19) | 58 | +16 [+2, +29] | 330 | −4 [−8, +1] |
| common (20+) | 82 | +13 [+2, +26] | 496 | +8 [+5, +11] |

*Unseen: every candidate's base rate is the training mean, so this is model vs
random. Sparse-minus-common interaction (CV): −9.2 pp [−16.9, −1.5] at M=1, CI
excludes 0 at every M; temporal −11.1 [−33.5, +9.8]. Sensitivity: CV sparse
0–9 favours the base rate (−7 [−12, −3]); CV common 50+ +12 [+8, +16]. M
barely matters within a bucket. **Reading:** the model's edge over historical
base rates comes from well-explored disease areas; where history is thin it
matches the base rate (and beats random at zero history). The claim "the model
beats base rates where history is sparse" is not supported. Outputs
`results_by_bucket.csv`, `sensitivity_by_bucket.csv`, `interaction.csv`.

**Purely unseen drugs** (`unseen.py`, ~3 s). Purely unseen = neither the drug ID
nor its molecule (the model's Morgan fingerprint input, `repro/data`
`molecule_fp`) occurs in training. ID alone is not enough: 452 fingerprints are
shared by 2-6 drug IDs (1,000 drugs: brand/code names, salts, stereoisomers),
so drug-grouped CV still leaks identical molecules for some held-out drugs.
Temporal: only **2** eligible purely unseen drugs (6 more have an unseen ID but
a training molecule), so no estimate is possible there. CV (655 drugs purely
unseen in >= 1 repeat; hits averaged over those repeats): full 50.7% [47.8,
54.1] vs base rate 47.7-49.8%; full − base rate +3.0 [−0.6, +6.5] (M=0), +2.3
[−1.3, +5.7] (M=1), +1.0 [−2.6, +4.4] (M=5), +1.3 [−2.2, +4.8] (M=10): no CI
excludes 0. Molecule + disease − base rate −0.2 to −2.2, CIs include 0. The
201 CV drugs whose molecule is in training (under another ID) show full −
base rate +10.5 [+3.8, +17.1] (M=1), so part of the all-drug CV edge (+3.3)
comes from duplicate molecules. This also applies to the `unseen_drug_cv`
headline, which splits by ID only. Output `results_unseen.csv`.

**Purely unseen diseases** (`unseen_disease.py`, ~3 s). Disease-side twin of
`unseen.py`: neither the disease name nor the model's disease input (exact
full-ICD-code set) occurs in training. Candidates are restricted to the group,
drugs kept if still mixed-outcome (as in `buckets.py`). About half of these
rows also have no 3-character match, so there the base rate is the training
mean. Full − base rate (M=1), pp [95% CI]: temporal **+34.7 [+9.6, +59.3]**
(19 drugs; full 71.1% vs BR 36.3%, random 42.1%); CV +7.0 [−3.2, +16.4] (79
drugs; full 50.2% vs BR 43.3%, random 41.2%). Full vs random: temporal +28.9
[+6.8, +50.4], CV +9.0 [+0.5, +17.4]. Molecule + disease − BR: temporal +24.2
[−2.1, +51.4], CV +10.8 [+0.9, +20.7]. The base rate is no better than random
on unseen diseases; the models beat random, and beat BR on the temporal test,
but CV is not conclusive vs BR, and both sets are small. Seen-name diseases
reproduce the all-disease result (temporal +9.9 [+1.7, +17.9], CV +3.2
[−0.2, +6.5]). The "unseen name, ICD set in training" group has 6 / 35 drugs,
with no CI excluding 0 vs BR. Output `results_unseen_disease.csv`.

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

## `txgnn_by_frequency/` - ours vs TxGNN by disease frequency (temporal test)

    uv run python analysis/txgnn_by_frequency/run.py      # ~5 s, no training or TxGNN inference

Post-hoc stratification of `txgnn_comparison/`. It uses the TxGNN-covered test pairs: 146 drugs and 785 comparisons
from the 208-drug / 1,644-comparison Table S7 set.
* **Scores.** TxGNN is the weak-mask score averaged over the pair's disease nodes. Ours are the released repro full
  and molecule + disease predictions, joined on drug key and full ICD set; all 2,458 pairs match.
* **Checks.** TxGNN reproduces 0.687 exactly. The calibrated molecule + disease scores reproduce 0.709 exactly; the
  raw repro molecule + disease scores give 0.705.
* **Buckets.** These are the `disease_base_rate_selection/` buckets: the number of repro training programs with the
  same 3-character ICD set. Each drug keeps only its pairs in the bucket and must stay mixed-outcome.
* **Metrics.** Pooled within-drug AUROC and tie-averaged top-1 hit rate. CIs and paired deltas come from a
  drug-cluster bootstrap.

| Bucket (drugs) | full | md | TxGNN | BR (M=1) | full − TxGNN, AUROC |
|---|---|---|---|---|---|
| all (146) | 0.708 | 0.705 | 0.687 | 0.645 | +0.020 [−0.061, +0.115] |
| sparse 0-4 (24) | 0.638 | 0.681 | 0.574 | 0.638 | +0.064 [−0.220, +0.298] |
| uncommon 5-19 (38) | 0.778 | 0.759 | 0.660 | 0.561 | +0.118 [−0.024, +0.262] |
| common 20+ (51) | 0.636 | 0.610 | 0.776 | 0.588 | −0.140 [−0.304, +0.076] |

* **Top-1 hit rate, all drugs:** full 58.2%, molecule + disease 57.5%, TxGNN 49.7%, BR 55.5%, random 41.2%. Full −
  TxGNN is +8.6 pp [−1.4, +18.8].
* **No difference to TxGNN excludes 0, in any bucket or for either metric.** The pattern points the other way to
  the base-rate analysis: TxGNN is relatively strongest on common diseases and ours on uncommon or sparse ones. The
  sparse-minus-common interaction for (full − TxGNN) AUROC is +0.203 [−0.155, +0.498], which is not significant.
* Buckets are small: 3 drugs are unseen, so that bucket is omitted from the figure. 51 of the 146 drugs drop out of
  every bucket because no bucket leaves them mixed-outcome.
* **Significance:** paired differences carry a two-sided bootstrap p from the same 1,000 drug-cluster draws as the CIs: p = 2·min(P(Δ ≤ 0), P(Δ ≥ 0)), resolved to about 0.002 and unadjusted. Figures mark p < 0.05 / 0.01 / 0.001 with \* / \*\* / \*\*\*: a bracket between two plotted values, or a star on a bar that is itself a difference. Helpers: `common.bootstrap_draws(_rows)`, `ci_from_draws`, `p_from_draws` and `plotkit.stars`, `sig_brackets`. Every model − TxGNN difference has p ≥ 0.05, overall and in every bucket.

## `failures_before_approval/` - ours vs TxGNN: failed programs before a drug's first approval

    uv run python analysis/failures_before_approval/cv_full.py  # ~3 min: full-model refits on txgnn_cv folds (cached)
    uv run python analysis/failures_before_approval/run.py      # ~15 s

Within-drug disease selection compared with TxGNN (weak mask), going beyond top-1. Every evaluated drug is a node in
TxGNN's KG, since TxGNN cannot score drugs outside it.

**Settings:**
* **Temporal:** the 146 TxGNN-covered test drugs (`txgnn_comparison` basis), scored by the released repro full and
  molecule + disease models. Sensitivity checks: duplicates removed (131 drugs) and programs started by 2021
  (50 drugs). Reference: the historical 3-character ICD-set base rate (M=1).
* **CV, drug held out:** `txgnn_cv` folds, design "drug": 10 folds × 5 repeats, 512 drugs.
  * **Our models:** all of a drug's programs are held out, and training uses every other repro program, not only
    TxGNN-covered ones.
  * **TxGNN** keeps the drug in its graph and only loses the held-out pairs' own edges. This asymmetry favours
    TxGNN.
  * **Scores:** molecule + disease and the disease prior come from `txgnn_cv/oof_full.parquet`. The full model is
    refit by `cv_full.py` on the same folds with the same recipe. That script first reproduces `txgnn_cv`'s
    molecule + disease scores exactly.
  * Per-drug values are averaged over repeats.

**Measures** (per eligible drug):
* **F** = failed indications ranked above the first approved one. Ties use the exact expectation over tie orders.
* **Failures avoided** = 1 − ΣF / ΣF_random.
* **Top-1** = the top pick was approved.
* **Bottom-1** = the bottom pick failed. Its random baseline is about 59–68%.
* **Within-drug AUROC.**

Each measure is also reported by list length (2 / 3–4 / 5+). CIs come from a drug-cluster bootstrap, and deltas are
paired.

**Significance:** paired differences carry a two-sided bootstrap p from the same 1,000 drug-cluster draws as the CIs: p = 2·min(P(Δ ≤ 0), P(Δ ≥ 0)), resolved to about 0.002 and unadjusted. Figures mark p < 0.05 / 0.01 / 0.001 with \* / \*\* / \*\*\*: a bracket between two plotted values, or a star on a bar that is itself a difference. Helpers: `common.bootstrap_draws(_rows)`, `ci_from_draws`, `p_from_draws` and `plotkit.stars`, `sig_brackets`. Model − TxGNN p-values, all drugs:
* CV full: top-1 p = 0.02, bottom-1 p < 0.002, failures avoided p = 0.21.
* CV molecule + disease: top-1 p = 0.02, bottom-1 p < 0.002, AUROC p = 0.04.
* Temporal: every p ≥ 0.05.

The figure omits the "duplicates removed" sensitivity setting, which stays in `results.csv` and the table below.

Model − TxGNN, all drugs; bold CIs exclude 0:

| Setting (drugs) | Failures avoided: model / TxGNN | Δ failures avoided | Δ top-1 | Δ bottom-1 | Δ AUROC |
|---|---|---|---|---|---|
| temporal, full (146) | 40.2% / 23.8% | +16.3 [−0.6, +32.6] | +8.6 [−1.4, +18.8] | +7.2 [−2.1, +15.8] | +0.020 [−0.061, +0.115] |
| temporal, molecule + disease (146) | 33.4% / 23.8% | +9.6 [−7.8, +27.3] | +7.9 [−3.4, +17.8] | +5.5 [−4.1, +14.4] | +0.018 [−0.075, +0.129] |
| duplicates removed, full (131) | 34.5% / 21.6% | +12.8 [−5.9, +30.1] | +5.3 [−5.7, +15.6] | — | +0.019 [−0.062, +0.110] |
| start ≤ 2021, full (50) | 53.0% / 30.4% | +22.6 [−7.7, +49.2] | +14.0 [−4.0, +30.0] | — | +0.026 [−0.094, +0.170] |
| CV, full (512) | 37.3% / 30.3% | +6.9 [−3.9, +18.1] | **+5.9 [+1.1, +10.4]** | **+7.5 [+4.0, +11.4]** | −0.020 [−0.055, +0.021] |
| CV, molecule + disease (512) | 27.4% / 30.3% | −2.9 [−15.6, +9.8] | **+5.9 [+0.9, +10.3]** | **+5.7 [+2.0, +9.8]** | **−0.035 [−0.066, −0.003]** |

* **CV, drug held out from our models:** both models pick the top and bottom indication better than TxGNN, which
  still has the drug in its graph.
  * For the full model the gap holds for drugs with 5+ candidates: top-1 +7.8 [+2.3, +13.3], bottom-1 +7.5
    [+3.6, +11.7].
  * The full model removes molecule + disease's AUROC deficit. It is now level with TxGNN.
  * The full model avoids more failures than molecule + disease: +9.8 [+2.7, +17.6].
* **Temporal:** every point estimate favours our models, but no overall difference to TxGNN excludes 0. The one
  stratum that does (duplicates removed, 3–4 candidates, bottom-1 +19.2 [+3.8, +33.3]) is one of many stratified
  comparisons.
