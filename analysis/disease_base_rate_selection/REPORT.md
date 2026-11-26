# Report: within-drug disease selection vs historical disease base rates

Brief for a paper-writing agent. All numbers come from
`analysis/disease_base_rate_selection/` (`results.csv`, `results_by_bucket.csv`,
`sensitivity_by_bucket.csv`, `interaction.csv`, `diagnostics.csv`; figure
`main_results.png`). Percentages are top-1 hit rates. "pp" means percentage
points. Brackets are 95% confidence intervals.

## 1. Question

Suppose a drug is being considered for several diseases. Does the model pick an
indication that ends up approved more often than you would by ranking those
diseases on their historical approval rate? And does any advantage concentrate
in diseases with little development history, where the historical rate is
least reliable?

## 2. Methods

**Task (top-1 disease selection).**
- Eligible drugs have at least one approved and at least one failed indication
  in the evaluation set.
- Each method scores all of the drug's candidate indications and picks the
  highest-scoring one.
- A *hit* means the picked indication was approved.
- If several candidates tie for the top score, the hit is the mean outcome
  among the tied candidates. This is the expected value of breaking the tie at
  random.
- The *random* baseline is each drug's number of approved indications divided
  by its number of candidates, averaged over drugs.

**Methods compared.**
1. *Full model*: molecule, disease, target, pathway and related features
   (`abl_mdtpa`).
2. *Molecule + disease model*: molecule and disease features only (`abl_md`).
3. *Historical base rate*, defined as follows:
   - Each indication is mapped to the set of 3-character ICD-10 categories of
     its ICD codes (e.g. {C81, C82, C83}).
   - The base rate is the approval rate among training-set programs with the
     *identical* category set.
   - It is smoothed toward the overall training approval rate g with a
     pseudocount M:
     `rate = (approved + M·g) / (n + M)`.
   - M = 0 is the raw rate (no smoothing). Results are reported at M = 0, 1, 5
     and 10, and M was not tuned.
   - Category sets with no training match get g.
   - Base rates use training labels only.
4. *Random*, as defined above.

**Evaluation settings.**
- *Temporal hold-out*:
  - Training: programs starting by 2019 (11,497 programs).
  - Test: programs starting 2020 or later (2,637 programs).
  - Eligible test set: 212 drugs and 1,123 drug–indication candidates.
  - Of eligible candidates, 8.7% have an ICD category set unseen in training.
    For the rest, the median number of matching training programs is 15.
  - The models are the released temporally trained models.
- *Drug-grouped cross-validation over the full dataset*:
  - 14,134 programs, 10 repeats × 5 folds, with every program of a drug in the
    same fold (`StratifiedGroupKFold`). Every evaluated drug is unseen in
    training.
  - The models are refit in each fold. The base rate is recomputed from that
    fold's training rows.
  - 711 eligible drugs. Each drug's hit is averaged over the 10 repeats.
  - 3.5% of candidates have an unseen category set; median matches 22.

**Statistics.**
- 95% percentile intervals from a drug-cluster bootstrap: 1,000 resamples of
  drugs with replacement, seed 0.
- Differences between methods are *paired* (computed within the same
  resampled drugs).
- A difference is called significant when its paired interval excludes 0.

**Analysis by disease history (stratified analysis).**
- Each candidate is assigned to a bucket by *n*, the number of training
  programs with the same 3-character category set. This is the same key and
  training data as the base rate. In CV, *n* is recomputed per fold.
- Buckets, fixed before results were seen:
  - unseen: n = 0
  - rare: 1–4
  - sparse: 0–4 (unseen and rare pooled)
  - uncommon: 5–19
  - common: 20+
- Within a bucket, each drug's candidates are restricted to that bucket. The
  drug is kept only if it still has at least one approved and one failed
  candidate.
- *Interaction*: (full − base rate) in sparse minus (full − base rate) in
  common. A drug can contribute to both buckets, so the bootstrap resamples
  drugs jointly.
- *Sensitivity checks*: sparse defined as 0–2 or 0–9 programs; common defined
  as 10+ or 50+ programs.

## 3. Results

### 3.1 All diseases

Top-1 hit rate, % [95% CI]:

| Method | Temporal (212 drugs) | CV (711 drugs) |
|---|---|---|
| Full model | **65.3 [59.2, 71.7]** | **52.1 [49.5, 54.8]** |
| Molecule + disease | 57.5 [50.9, 63.9] | 49.9 [47.2, 52.6] |
| Base rate, M=0 | 57.7 [51.4, 64.0] | 48.2 [45.1, 51.2] |
| Base rate, M=1 | 56.4 [50.1, 62.7] | 48.9 [45.6, 52.0] |
| Base rate, M=5 | 56.4 [50.1, 63.0] | 49.7 [46.5, 52.9] |
| Base rate, M=10 | 56.0 [49.8, 62.3] | 49.4 [46.0, 52.5] |
| Random | 40.7 [38.1, 43.1] | 34.5 [33.1, 35.9] |

Paired differences, pp [95% CI]. Bold marks intervals that exclude 0.

| Comparison | Temporal | CV |
|---|---|---|
| Full − base rate, M=0 | +7.6 [0.0, +14.6] | **+3.9 [+0.9, +6.9]** |
| Full − base rate, M=1 | **+8.9 [+1.4, +16.2]** | **+3.3 [+0.4, +6.3]** |
| Full − base rate, M=5 | **+8.9 [+1.7, +15.9]** | +2.5 [−0.5, +5.5] |
| Full − base rate, M=10 | **+9.4 [+2.5, +16.3]** | +2.8 [−0.2, +5.7] |
| Mol+dis − base rate, M=0 | −0.2 [−8.5, +7.5] | +1.7 [−0.8, +4.5] |
| Mol+dis − base rate, M=1 | +1.1 [−7.3, +9.0] | +1.1 [−1.5, +3.9] |
| Mol+dis − base rate, M=5 | +1.1 [−6.7, +9.0] | +0.3 [−2.2, +3.0] |
| Mol+dis − base rate, M=10 | +1.6 [−5.9, +8.9] | +0.6 [−1.8, +3.3] |
| Full − mol+dis | **+7.8 [+2.1, +13.9]** | **+2.2 [+0.3, +3.9]** |
| Full − random | **+24.6 [+18.6, +30.5]** | **+17.7 [+15.3, +20.0]** |

What this shows:
- The full model beats the historical base rate on the temporal test by
  +7.6 to +9.4 pp. At M=0 the lower bound is exactly 0.
- In CV the advantage is smaller (+2.5 to +3.9 pp). It is significant at M=0
  and M=1, and borderline at M=5 and M=10.
- The molecule + disease model is indistinguishable from the base rate in both
  settings. The added biological features (targets, pathways) are what move
  the full model past historical rates.
- Smoothing changes the base rate by at most about 1.5 pp, so the conclusions
  do not depend on M.

### 3.2 By disease history

Each cell is full-model hit rate / base-rate (M=1) hit rate, then the paired
difference in pp [95% CI].

| Bucket | Temporal drugs | Temporal: full / BR, Δ | CV drugs | CV: full / BR, Δ |
|---|---|---|---|---|
| Unseen (0)† | 8 | 75.0 / 48.7, +26.2 [−4.2, +53.7] | 40 | 58.0 / 45.1, **+12.9 [+1.6, +23.3]** |
| Rare (1–4) | 25 | 60.0 / 47.3, +12.7 [−12.0, +34.0] | 141 | 52.4 / 53.4, −1.0 [−7.9, +5.9] |
| Sparse (0–4) | 43 | 53.5 / 51.2, +2.3 [−15.9, +21.7] | 159 | 49.0 / 50.4, −1.5 [−8.2, +5.1] |
| Uncommon (5–19) | 58 | 69.8 / 53.4, **+16.4 [+1.7, +29.3]** | 330 | 51.1 / 54.7, −3.7 [−7.9, +0.9] |
| Common (20+) | 82 | 70.7 / 57.3, **+13.4 [+2.4, +25.6]** | 496 | 57.3 / 49.6, **+7.7 [+4.5, +10.8]** |

† Every candidate in the unseen bucket gets the same base rate (g). The base
rate therefore equals random there, and this row is the model against random.

In CV, drug counts are the drugs eligible in a bucket in at least one repeat.

**Interaction: (full − base rate) in sparse minus in common.**
- CV:
  - M=0: −10.6 pp [−17.9, −3.3]
  - M=1: −9.2 [−16.9, −1.5]
  - M=5: −9.5 [−17.2, −1.7]
  - M=10: −9.9 [−17.4, −1.9]
- Temporal (underpowered, 43 sparse drugs): M=0 −12.7 [−33.8, +7.6];
  M=1, 5 and 10 −11.1 [−33.5, +9.8].
- For the molecule + disease model the interaction points the same way.
  CV: −9.2 [−16.5, −1.9] at M=1. Temporal: −26.9 [−47.9, −5.6].

**Sensitivity (CV, full − base rate at M=1).**

| Cutoff | Drugs | Δ pp [95% CI] |
|---|---|---|
| Sparse 0–2 | 112 | +2.8 [−4.8, +10.7] |
| Sparse 0–9 | 288 | **−7.2 [−12.0, −2.5]** (base rate better) |
| Common 10+ | 596 | **+6.9 [+4.0, +9.8]** |
| Common 50+ | 240 | **+11.9 [+7.5, +16.2]** |

**What this shows.**
- The full model's advantage over historical base rates comes from
  well-explored disease areas. With many prior programs, the base rate is
  reliable and the model still beats it, by +7.7 pp in CV for common diseases,
  growing to +11.9 pp at 50+ programs.
- Where history is sparse (0–4 programs), the model matches the base rate but
  does not beat it. In the 5–19 range, and with "sparse" defined as up to 9
  programs, the base rate does as well as the model or better.
- With no matching history at all, the model beats random by +12.9 pp in CV.
  It still picks approved indications better than chance where no historical
  rate exists.
- In CV the advantage is significantly larger in common than in sparse
  diseases (about 9–11 pp) at every M. The temporal test is too small to
  confirm it, though its point estimates agree in direction.

### 3.3 Purely unseen drugs

*Definition.* Neither the drug ID nor its molecule occurs in training.
Molecule identity is the model's own molecular input (Morgan fingerprint).
The ID alone is insufficient: 452 fingerprints are shared by 2–6 drug IDs,
covering 1,000 drugs (brand/code names, salt forms, stereoisomers). In CV the
fingerprint check is redone per fold. A drug counts if it is purely unseen in
at least one repeat, and its hits are averaged over those repeats.

| Setting / group | Drugs | Full | Base rate M=0 / 1 / 5 / 10 | Full − BR, pp [95% CI] at M=0 / 1 / 5 / 10 |
|---|---|---|---|---|
| Temporal, purely unseen | 2 | — | — | not estimable (2 drugs) |
| CV, purely unseen | 655 | 50.7 [47.8, 54.1] | 47.7 / 48.4 / 49.8 / 49.4 | +3.0 [−0.6, +6.5] / +2.3 [−1.3, +5.7] / +1.0 [−2.6, +4.4] / +1.3 [−2.2, +4.8] |
| CV, unseen ID but molecule in training | 201 | 60.9 [55.9, 65.8] | 50.6 / 50.5 / 50.7 / 51.4 | +10.3 / **+10.5 [+3.8, +17.1]** / +10.2 / +9.5 (all CIs exclude 0) |

Molecule + disease − base rate on purely unseen drugs (CV): −0.2 to −2.2 pp,
with every CI including 0. Random is 34.6% on purely unseen drugs.

*What this shows.*
- On drugs whose molecule the model has never seen, the full model is not
  distinguishable from the historical disease base rate. The point estimates
  are +1 to +3 pp, and every CI includes 0.
- Part of the all-drug CV advantage (+3.3 pp) comes from held-out drugs whose
  identical molecule appears in training under another ID. For those drugs
  the gap is about +10 pp.
- The temporal hold-out contains only 2 eligible purely unseen drugs, so it
  cannot address this question.

### 3.4 Purely unseen diseases

*Definition.* Neither the disease name nor the model's disease input (the
exact set of full ICD codes) occurs in training. This is computed per fold in
CV. Each drug's candidates are restricted to the group, and the drug is kept
if it still has at least one approved and one failed candidate. About half of
these candidates (54% temporal, 51% CV) also have no 3-character category
match, so their base rate is the training mean.

| Setting / group | Drugs | Full | Mol + dis | Base rate M=0 / 1 / 5 / 10 | Random | Full − BR (M=1), pp [95% CI] | Mol+dis − BR (M=1) |
|---|---|---|---|---|---|---|---|
| Temporal, purely unseen disease | 19 | 71.1 [52.6, 89.5] | 60.5 | 36.3 / 36.3 / 41.6 / 41.6 | 42.1 | **+34.7 [+9.6, +59.3]** | +24.2 [−2.1, +51.4] |
| CV, purely unseen disease | 79 | 50.2 [41.8, 58.7] | 54.1 | 43.4 / 43.3 / 43.3 / 42.9 | 41.2 | +7.0 [−3.2, +16.4] | **+10.8 [+0.9, +20.7]** |
| Temporal, unseen name but ICD set in training | 6 | 100 | 83.3 | 66.7 (all M) | 50.0 | +33.3 [0.0, +66.7] | +16.7 [−33.3, +66.7] |
| CV, unseen name but ICD set in training | 35 | 51.2 | 49.4 | 57.9 / 58.0 / 53.5 / 48.7 | 45.5 | −6.8 [−25.3, +11.5] | −8.6 [−25.4, +8.3] |
| Temporal, seen name | 176 | 67.9 [60.8, 74.4] | 60.2 | 59.4 / 58.0 / 59.1 / 58.5 | 41.3 | **+9.9 [+1.7, +17.9]** | +2.3 [−6.2, +10.8] |
| CV, seen name | 692 | 53.0 [50.2, 55.9] | 51.2 | 49.5 / 49.9 / 50.5 / 50.1 | 35.0 | +3.2 [−0.2, +6.5] | +1.3 [−1.3, +4.1] |

Full − BR on purely unseen diseases at the other M values: temporal +34.7 /
+29.5 / +29.5 (M=0 / 5 / 10, all CIs exclude 0); CV +6.8 / +6.9 / +7.4 (all
CIs include 0). Full − random: temporal +28.9 [+6.8, +50.4], CV
+9.0 [+0.5, +17.4].

*What this shows.*
- For diseases with no training history, the historical base rate carries no
  information. It is at or below random: 36–43% against 41–42%.
- Both models beat random on these diseases. Against the base rate, the full
  model's advantage is large and significant on the temporal test (+34.7 pp,
  19 drugs). In CV it is positive but not significant (+7.0 pp, 79 drugs).
  The molecule + disease model's advantage is significant in CV (+10.8 pp).
- The samples are small (19 and 79 drugs) and the intervals are wide. In CV,
  unseen diseases only arise when every program for a disease falls in the
  held-out drug fold (folds are drug-grouped, not disease-grouped).
- Seen-name diseases reproduce the all-disease result.

## 4. Supported statements for the paper

- "In within-drug indication selection, the full model chose an approved
  indication for 65.3% [59.2, 71.7] of 212 drugs in the 2020+ temporal
  hold-out, against 56.4% [50.1, 62.7] when ranking indications by their
  historical approval rate (3-character ICD set, M=1), a paired difference of
  +8.9 pp [+1.4, +16.2]. Random selection gives 40.7%."
- "In drug-grouped cross-validation across the full dataset (711 drugs, none
  seen in training by drug ID), the full model reached 52.1% [49.5, 54.8] against
  48.9% [45.6, 52.0] for historical base rates (+3.3 pp [+0.4, +6.3])."
- "A model without target and pathway features did no better than historical
  base rates."
- "The model's advantage over historical base rates was concentrated in
  well-studied disease areas: +7.7 pp [+4.5, +10.8] for diseases with ≥20
  prior programs, against −1.5 pp [−8.2, +5.1] for diseases with ≤4. The
  sparse-minus-common interaction was −9.2 pp [−16.9, −1.5] (CV)."
- "For indications with no prior programs in the same ICD categories, where no
  historical rate exists, the model still outperformed random selection
  (+12.9 pp [+1.6, +23.3], CV)."
- "For diseases entirely absent from training (neither name nor ICD code set
  seen), historical base rates were no better than chance, whereas the model
  selected an approved indication for 71.1% of drugs in the temporal
  hold-out versus 36.3% for the base rate (+34.7 pp [+9.6, +59.3], 19 drugs)
  and 42.1% at random. In cross-validation the direction was the same but
  not significant against the base rate (+7.0 pp [−3.2, +16.4], 79 drugs);
  it was significant against random (+9.0 pp [+0.5, +17.4])." State the small
  drug counts alongside this claim.

## 5. Statements NOT supported (do not write)

- That the model beats historical base rates on *novel / unseen molecules*.
  On purely unseen drugs (CV, 655 drugs) the difference is +1 to +3 pp, and
  every CI includes 0. Also do not call drug-grouped CV "unseen molecules"
  without qualification: about 200 held-out drugs have an identical molecule
  in training under another ID.

- That the model beats base rates *where historical approval rates are
  unreliable / disease areas have few prior programs*. The data show the
  opposite pattern.
- That the model helps most for rare or understudied diseases.
- Any claim about a single history bucket other than "common" (20+). Common is
  the only bucket where the temporal test and CV agree. The temporal
  "uncommon" gain (+16.4 pp) is not reproduced in CV (−3.7 pp). The temporal
  unseen, rare and sparse buckets have 8–43 drugs, and their intervals span
  about 30–60 pp.

## 6. Limitations to state

- **The comparison is not like-for-like.** The models' disease features
  include the full ICD code plus its category, block and chapter. The base rate
  uses only exact 3-character category sets. The comparison is model against a
  simple lookup table, not against an equally informed disease prior.
- **Look-ahead favouring the base rate.** Training labels are current
  outcomes, so a few pre-2020 programs may have resolved after 2020. This makes
  the comparison conservative for the model.
- **CV mixes time periods.** Unlike the temporal split, it does not test
  forward-in-time generalisation. Its advantage is size: 711 drugs.
- **Restricting candidates changes the task.** In the stratified analysis,
  each drug is limited to its candidates in one bucket. Random baselines
  therefore differ by bucket (37–49%), and a drug can appear in several
  buckets.
- **ICD sets are coarse.** Disease identity is approximated by ICD category
  sets, and broad or multi-code indications pool heterogeneous programs.
- **Smoothing was not tuned.** All four levels are reported. The temporal
  result and the CV interaction hold at every M. The overall CV advantage is
  significant at M=0 and M=1 only (borderline at M=5 and M=10).

## 7. Figure

`main_results.png`:
- Top row: top-1 hit rate for each method at all M, temporal test (left) and CV
  (right), with the random line.
- Bottom: full model − base rate (M=1) by history bucket, temporal and CV side
  by side, with 95% CIs.

Suggested caption: "Within-drug indication selection against historical
approval rates. Top: share of drugs whose top-scored indication was approved.
Base rate = training approval rate of programs with the same set of
3-character ICD-10 categories, smoothed toward the overall rate with
pseudocount M. Bottom: paired difference between the full model and the base
rate (M=1), with each drug's candidates restricted to diseases with the stated
number of prior programs. Error bars: 95% drug-cluster bootstrap CIs."

## 8. Reproduce

    uv run python analysis/disease_base_rate_selection/run.py       # all-disease results, both settings (~2 s)
    uv run python analysis/disease_base_rate_selection/buckets.py   # history buckets, interaction, sensitivity (~10 s)
    uv run python analysis/disease_base_rate_selection/unseen.py    # purely unseen drugs (~3 s)
    uv run python analysis/disease_base_rate_selection/unseen_disease.py   # purely unseen diseases (~3 s)
    uv run python analysis/disease_base_rate_selection/plot_results.py
