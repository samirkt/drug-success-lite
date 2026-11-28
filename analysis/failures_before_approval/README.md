# Failed programs before a drug's first approval: our models vs TxGNN

Within-drug selection over each drug's candidate indications (drugs with >=1 approved and >=1 failed): failures ranked above
the first approval (F, ties by exact expectation), share of random-order failures avoided, **top-1 hit rate** (top-scored
pick approved), **bottom-1 hit rate** (bottom-scored pick failed) and within-drug AUROC, for the full model, molecule+disease,
TxGNN (weak mask) and a disease baseline, with random order for reference. See `run.py` for exact definitions.

Disease baseline (same in every setting): smoothed approval rate (pseudocount M=1) of training programs with the same
sorted set of 3-character ICD categories, fit on training rows only; in CV it is refit within each fold
(`cv_base_rate`). The older exact-ICD-set `disease prior (CV)` (M=10) remains in `results.csv` for reference.

Settings: temporal test (146 TxGNN-covered drugs), duplicates removed, start <= 2021, CV with whole drugs held out
(512 drugs). Strata: 2 / 3-4 / 5+ candidates. CIs are 1,000-resample drug-cluster bootstrap; differences are paired
(p-values in `results.csv`).

    uv run python analysis/failures_before_approval/cv_full.py   # full-model CV scores (cached)
    uv run python analysis/failures_before_approval/run.py       # results.csv, interaction.csv
    uv run python analysis/failures_before_approval/plot_results.py

Figure panels: (a) failures avoided; (b) model - TxGNN, all metrics; (c, d, g) model - TxGNN by list length (failures
avoided, top-1, bottom-1); (e, f) absolute top-1 / bottom-1 hit rates by method; (h) model and TxGNN minus the disease
baseline, top-1 and bottom-1.
