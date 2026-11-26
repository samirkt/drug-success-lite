# Novel-molecule slice, cross-validated (leave-one-drug-out)

    uv run python analysis/novel_molecule_lodo/run.py              # full: ~85 min on 14 cores (resumable, cache/)
    uv run python analysis/novel_molecule_lodo/run.py --smoke      # 30 drugs, 20 seen rounds
    uv run python analysis/novel_molecule_lodo/run.py --bench 56   # time 56 fits, print the full-run estimate
    uv run python analysis/novel_molecule_lodo/plot_results.py     # main_results.png

## Why
`novel_molecule_slice/` has only 8 eligible unseen drugs (38 comparisons) in the temporal test set. So its full-model
unseen within-drug AUROC is 0.632 with a 95% CI of [0.50, 0.94], and its seen − unseen delta CI is [−0.24, +0.23].
This analysis asks the same question across the whole pool, holding out one drug at a time.

## Design (`run.py`, `lodo_core.py`)
* **Pool:** all 14,134 repro rows (train + validation + test), 3,238 drugs. 711 of them have both outcomes, giving
  28,705 within-drug comparisons. Pool construction, the fit recipe and the prior are reused from
  `unseen_drug_cv/run.py`.
* **Models:**
  * full model: molecule, disease, target, pathway and ADMET, the `abl_mdtpa` feature set used by the slice;
  * molecule+disease: the served recipe.
  
  Both use `repro/src/train.fit_model`, with early-stopping validation carved as in production. The run asserts that
  the recipe reproduces `repro/models/{full,molecule_disease}.pkl` under the per-fit thread setting it uses. Scores
  are raw.
* **Disease prior:** the smoothed approval rate of the ICD set (pseudocount 10), refit on every training set.
* **Unseen arm (leave-one-drug-out):** for each of the 711 mixed-outcome drugs, train on every other drug's rows and
  score its rows. That is 711 fits per model, and each fit trains on at least 99% of rows.
* **Seen arm (leave-one-pair-out):**
  * Each drug's approved × failed comparisons get a fixed random order (seed 0).
  * Round *k* holds out the *k*-th comparison of every drug that has one (2 rows per drug) and trains on the rest.
  * So each comparison is scored by a single model that excludes both of its rows but keeps all of the drug's other
    rows, which is the seen setting of the temporal test.
  * Batching across drugs removes at most about 9% of rows per fit. There are 2,090 rounds, set by the drug with the
    most comparisons.
  * The 75 mixed drugs with exactly 2 rows would keep no training row, so they are not in this arm.
* **Bases:**
  * `unseen_all`: leave-one-drug-out over all 711 drugs.
  * `paired`: the 28,630 seen-arm comparisons (636 drugs), each scored by both arms, so seen − unseen is paired on
    identical comparisons.
* **Metric:** pooled (pair-weighted) and drug-macro within-drug AUROC, with a paired drug-cluster bootstrap
  (`common.py`, n_boot = 1000). The run is deterministic, so unlike `unseen_drug_cv` there are no repeats.
* **Outputs:**
  * `results_full.csv`;
  * `oof_unseen_full.parquet` (row-level leave-one-drug-out scores);
  * `pairs_seen_full.parquet` (pair-level scores from both arms);
  * `run_full.log`.

## Results (`results_full.csv`; 95% drug-cluster bootstrap CI)

**Seen vs unseen, identical comparisons (636 drugs / 28,630 pairs)**

| | seen (leave-one-pair-out) | unseen (leave-one-drug-out) | seen − unseen |
|---|---|---|---|
| full model, pooled | **0.719** [0.690, 0.750] | 0.659 [0.630, 0.693] | **+0.060** [+0.031, +0.097] |
| molecule+disease, pooled | 0.705 [0.679, 0.735] | 0.630 [0.603, 0.659] | **+0.075** [+0.040, +0.112] |
| disease prior, pooled | 0.667 [0.637, 0.695] | 0.658 [0.628, 0.687] | +0.009 [+0.004, +0.014] |
| full model, drug-macro | 0.681 [0.661, 0.702] | 0.672 [0.650, 0.694] | +0.010 [−0.009, +0.028] |
| molecule+disease, drug-macro | 0.671 [0.652, 0.693] | 0.663 [0.643, 0.686] | +0.008 [−0.013, +0.028] |

**Unseen drugs, all comparisons (711 drugs / 28,705 pairs)**

| | pooled | drug-macro |
|---|---|---|
| full model | **0.659** [0.626, 0.691] | 0.678 [0.653, 0.699] |
| molecule+disease | 0.630 [0.603, 0.659] | 0.667 [0.645, 0.689] |
| disease prior | 0.659 [0.627, 0.685] | 0.657 [0.632, 0.679] |
| full − prior | +0.000 [−0.040, +0.040] | +0.021 [−0.004, +0.047] |
| molecule+disease − prior | −0.028 [−0.067, +0.009] | +0.010 [−0.013, +0.034] |
| full − molecule+disease | +0.029 [+0.006, +0.050] | +0.012 [−0.011, +0.033] |

**Compared with the temporal slice:** the full model's unseen AUROC is 0.632 [0.50, 0.94] on 8 drugs, and 0.659
[0.626, 0.691] here. The CI is about 7× narrower, and the seen − unseen delta CI goes from ±0.23 to about ±0.03.

## Reading
* **Disease selection only partly carries over to unseen molecules.** For a drug the model has never seen, the full
  model's pooled within-drug AUROC is 0.659: well above chance, but no better than the disease prior (+0.000).
  Molecule+disease is slightly below the prior. These results agree with `unseen_drug_cv` (5-fold: full 0.637,
  prior 0.651), with slightly higher levels because each fit trains on more data.
* **The seen advantage is real when comparisons are pair-weighted.** On identical comparisons, seen − unseen is
  +0.060 for the full model and +0.075 for molecule+disease, and both CIs exclude 0. The temporal slice could not
  resolve this (its CI spans ±0.23).
* **Drug-macro, the gap almost disappears** (+0.010 [−0.009, +0.028]). The pooled gap comes from drugs with many
  indications, where the drug's own history in training is most informative. This is the same pattern as
  `unseen_drug_cv`.
* On unseen drugs, the target/pathway/ADMET features add a small, significant pooled gain over molecule+disease
  (+0.029 [+0.006, +0.050]). The gain is not significant drug-macro.
* The prior moves by only +0.009 between the arms. This is the expected small effect of the two compared rows' own
  disease labels being in the seen arm's training data. So almost none of the models' gap comes from
  that alone.

## Caveats
* CV mixes time periods: a held-out drug can be scored by a model trained on later programs. This is not the temporal
  split of the paper.
* The seen arm holds out one comparison from up to 636 drugs at once, not literally one pair per fit. A drug's own
  comparison never shares a fit with another of its comparisons.
* The pooled numbers lean on a few drugs with many indications: the largest drug alone has 2,090 comparisons. Read
  pooled and drug-macro together.
