# drug-success-repro

Minimal reproduction of the drug-indication approval ablation: XGBoost on the
`ours_di` cohort, twelve feature cells, seen/unseen stratification.

```bash
uv sync
uv run python -m dsm ablation      # trains all 12 cells -> runs/ + runs/ablation_summary.csv
```

Extracted from `drug-success-lite`. HINT, ChemAP, the drug-level oracle, the
embedding-swap study, the serving/web layer, the figure code and the post-hoc
analyses are **not** included — this repo does one thing: train the ablation
family and report its metrics.

## How it fits together

```
data/
  candidate_detail.parquet     the one immutable input (84 columns; see below)
  datasets/ours_di.parquet     materialized on demand — regenerable, gitignored

dsm/
  datasets.py    the SINGLE materializer: label + temporal split + row filter
  adapter.py     features -> XGBoost -> runs/<exp>/predictions.parquet
  features.py    the admet / target / pathway / target_genes composite groups
  encoders.py    the generic column-driven sub-encoders
  evaluate.py    predictions parquet -> metrics (overall + per-phase)
  experiments.py the declarative registry (one line per cell)
  run.py         resolve experiment -> materialize -> adapter -> evaluate
  stratify.py    seen vs unseen drug breakdown of saved predictions
  ablation.py    the ablation table (composes run + stratify; no modeling code)
  cli.py         `python -m dsm ...`
```

Every modeling decision is made **once**, in `dsm/datasets.py`. Nothing
downstream re-labels, re-splits, re-filters, or re-normalizes phases.

## The cohort

`data/candidate_detail.parquet` -> `data/datasets/ours_di.parquet`:

| step | rule | rows |
|---|---|---|
| source | | 55,350 |
| label | pos = {Approved, Commercialized}; neg = Failed Phase 1/2/3; `Unknown` and `Ongoing` dropped | 31,977 |
| row filter | non-empty SMILES **and** non-empty ICD-10 list | 14,134 |
| temporal split | `earliest_start_date` year <= 2019 train, > 2019 test | 11,497 / 2,637 |

Test set is 23.7% positive; train is 16.0%. 3,238 unique drugs, 2,739 unique
SMILES. Of the 2,637 test rows, 2,270 are "seen" drugs and 367 unseen.

Dropping `Ongoing` removes 23,373 right-censored programs, and the ICD filter
removes 17,837 labeled rows — 56% of everything that carries a label. Both are
deliberate and both are selection decisions, not cleanup.

## The input columns

The shipped parquet is the upstream table trimmed to the 84 columns some encoder
actually reads — nothing else survives the trip:

- **6 core** — `candidate_id` (id + drug identity for seen/unseen), `outcome`
  (the only label source), `earliest_start_date` (the split), `smiles_canonical`,
  `icd10_codes`, and `highest_phase` (per-phase reporting only, never a feature).
- **52 ADMET** — only the `admet_*_drugbank_approved_percentile` family. The 52
  raw ADMET predictions are not read.
- **14 target**, **11 pathway**, **1 target_genes** (`drug_targets`).

## Features

`molecule` and `disease` are built from the canonical columns, identically on
every row:

- **molecule** — ECFP4(2048)+MACCS(167), computed from SMILES with rdkit at fit
  time (bit-union across a row's SMILES list).
- **disease** — multi-hot over each ICD-10 code *and* its ICD-10-CM hierarchy
  ancestors (`E74.02` -> `ICD:E74.02`, `ICD3:E74`, `BLOCK:E70-E88`, `CHAPTER:IV`).
  No top-K cap: 4.84 codes/row expand to 19.37 tokens/row over a 7,383-token
  train vocabulary.

`admet` / `target` / `pathway` / `target_genes` come from `features.py`.

Every cell uses **PCA-50 per feature group** so the whole family shares one
representation (the sparse disease block uses TruncatedSVD; dense blocks use
PCA). Encoders, PCA, medians and vocabularies are all fit on the inner-train
slice only — never on validation or test.

## Determinism

`encoders.rank_vocab` ranks each vocabulary by descending count with an explicit
tie-break on the token. This matters: tokens are counted from a `set`, so
ordering ties by `Counter.most_common` insertion order alone makes the fitted
column order depend on `PYTHONHASHSEED`. That propagates through the PCA/SVD
basis into the trained model and moves ROC-AUC by roughly +-0.01 between
otherwise identical runs — the same magnitude as several of the ablation deltas
being measured. `tests/test_repro.py` asserts two fresh interpreters agree
exactly.

This is the one behavioral difference from the source repo, and it means these
numbers will not match `drug-success-lite/runs/*/metrics.json` exactly; those
were produced under an arbitrary hash seed.

```bash
uv run pytest tests/ -q
```
