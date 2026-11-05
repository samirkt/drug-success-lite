# `evidence_stratified/`: model gap by historical disease evidence

Asks whether our model's within-drug AUROC advantage over strongly masked TxGNN grows for diseases with less
historical therapeutic evidence. Post hoc: no model is retrained, and `../txgnn_comparison/` is only read.
Findings are in `RESULTS.md`.

    uv run python analysis/evidence_stratified/run.py        # molecule+disease model
    uv run python analysis/evidence_stratified/run_full.py   # full model; needs run.py's evidence_by_pair.csv

Takes about 10 seconds. Requires the existing outputs of `../txgnn_comparison/` (it calls that folder's `run.py::load()`).

## Method

- **Basis:** the TxGNN "covered" set: 146 mixed-outcome drugs, 623 rows, 785 approved-vs-failed comparisons.
- **Models:** `ours` (molecule+disease), `full` (`run_full.py`; saved predictions from `runs_repro/abl_mdtpa`), `txgnn_strong` (mean over a row's nodes), `prior`.
- **Evidence:** distinct drugs with an `indication` edge in `txgnn/data/kg_directed.csv` to any of the row's mapped
  TxGNN nodes, excluding edges from all 723 evaluated drugs (the strong-mask set). 3,730 of 9,388 edges are excluded.
- **Multiple nodes:** the union across nodes counts a drug once.
- **Levels:** Low = 0; Medium = 1 up to the median of the positive counts (4); High = above that.
- **Eligibility:** re-applied within each level: a drug needs an approved and a failed row in that level.
- **Bootstrap:** drugs are resampled jointly across levels, because a drug can appear in several levels. Seed 0;
  1,000 replicates for table CIs (same draws as `common.cluster_bootstrap`), 10,000 for tests.
- **Primary test:** G(Low) - G(High), where G = ours - TxGNN. Also a Wald test across levels (df 2) using the
  bootstrap covariance, and the share of replicates that are monotonic.

The script stops with an error unless the unstratified points and CIs match `../txgnn_comparison/results.csv`.

## Files

| File | Contents |
|---|---|
| `run.py` | The analysis |
| `run_full.py` | The same analysis for the full model, plus full vs molecule+disease |
| `full_model_*.csv` | Full-model results, tests, sensitivity and influence |
| `RESULTS.md` | Tables, tests, verdict and caveats (written by hand from the outputs below) |
| `results_table.md` | Generated table |
| `results.csv` | Primary per-level AUROCs and paired differences, with counts |
| `tests.csv` | Primary tests of whether the gap varies |
| `sensitivity.csv` | All sensitivity analyses (`kind` = `group` or `test`) |
| `influence.csv` | Per-drug AUROCs and each level's gap with that drug left out |
| `evidence_by_pair.csv` | Evidence counts, level and scores for each of the 623 rows |
