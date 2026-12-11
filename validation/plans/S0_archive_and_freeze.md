# S0: Archive and freeze (sub-plan)

**Goal:** before anything in the pipeline changes, (1) show that the manuscript's numbers reproduce from the code and data, (2) store those results in a form that can't drift, and (3) commit to the validation protocol before any new experiment runs.

**Not in scope:** changing a model, retraining for new experiments, or changing the analysis.

---

## Findings that shape this step
- **The working tree has unsaved changes:**
  - 39 deletions in `paper_figures/` (the old `brier_score/`, `selection_curve/` and `topk_approval_rate/` folders);
  - their replacements, not yet tracked: `paper_figures/fig1_*` … `fig4_*`, `archive/` and `README.md`;
  - edits to `analysis/README.md` and `analysis/novel_molecule_lodo/main_results.png`;
  - a new, untracked `analysis/txgnn_combined/`.
- **`.gitignore` line 3, `data/`, ignores every folder named `data`.** Two of those matter here:
  - `repro/data/`: 11 MB, holding train/validation/test/candidate_detail parquets. It's meant to stay out of git.
  - `paper_figures/fig3_program_prioritization/data/`: the CSVs behind Fig 3. These are results, and right now **no commit or tag would include them**.
- **Already tracked:** `repro/models/` (11 files), `repro/results/` (23), `runs_repro/` (155), `analysis/` (426).
- **The repro package already guarantees exact reproduction:**
  - `repro/tests/test_repro.py::test_artifact_reproduces_reported_predictions` requires the saved models to reproduce the saved predictions bit for bit;
  - `test_training_is_deterministic_across_processes` checks that training gives the same result every run.
- **`repro/scripts/reproduce_main_results.py` writes into `repro/models/` and `repro/results/`,** so running it in place would overwrite the archived files.
- **The manuscript isn't in the repo.** The newest version is `~/Downloads/LOA_Prediction_Manuscript_Clinical_Translation_Revised.docx` (Dec 10 14:49).

## Steps

### 1. Snapshot commit (needs your OK)
- Unignore the figure-results folders by adding `!paper_figures/**/data/` to `.gitignore`, so Fig 3's CSVs get saved.
- Commit everything currently in the working tree in one commit: *"Reorganize paper figures into fig1–fig4 (pre-validation snapshot)"*.
- Branch `dev`, no push.

### 2. Reproduce, without touching the archived outputs
| Check | How | Pass condition |
|---|---|---|
| Saved models reproduce saved predictions | `uv run pytest repro/tests -q` | all pass |
| Retraining from scratch matches the saved models | copy `repro/` to the scratch directory, run `reproduce_main_results.py` there, compare its `results/*_predictions.parquet` and `ablation_summary.csv` with the committed ones | predictions identical (or max \|Δ\| < 1e-9, with the reason recorded); ablation table identical |
| Fig 3 (program prioritization) | copy `fig3_program_prioritization/data/` aside, rerun `analysis/brier_comparison/run.py`, then `run_selection.py`, then diff the CSVs | identical |
| Fig 4 (top-k diseases) | rerun `fig4_topk_approval_rate/run.py`, then `git diff` `results.csv`/`comparisons.csv` | identical |
| Main-table CIs and baselines | rerun `analysis/cluster_ci/` and `analysis/baseline_incremental_value/`, then `git diff` their outputs | identical |

- If anything differs: stop, find out why (data, environment, randomness) and report it. Don't edit numbers to make them match.

### 3. Reconcile against the manuscript
- Pull every number from the Revised docx: the main text, tables, figure legends and the supplement as present.
- Write them to `validation/s0/manuscript_numbers.csv` with columns:
  - `claim_id`, `location` (section/table/figure), `quantity`, `reported`, `source_script`, `source_file`, `reproduced`, `match`.
- A number "matches" if the reproduced value rounds to the reported value at the manuscript's precision.
- Numbers with no script behind them are marked `untraced`. Mismatches and untraced numbers go to `DEVIATIONS.md` with an explanation. That list is a deliverable in its own right.

### 4. Archive (`validation/archive/manuscript_v1/`)
- **Copied:**
  - `repro/results/*_predictions.parquet` and `ablation_summary.csv`;
  - the Fig 3 and Fig 4 result CSVs;
  - the outputs of `brier_comparison`, `baseline_incremental_value` and `cluster_ci`.
  
  These are small and do go into git.
- **Not copied** (too large or private, recorded by checksum only):
  - `repro/data/*.parquet` and the upstream `../drug-success-report/outputs/{candidate,trial}_detail.parquet`;
  - the manuscript docx.
- **`MANIFEST.sha256`:** a checksum for every archived file and every file recorded only by checksum.
- **`ENV.txt`:** git SHA, the `uv.lock` checksum, Python and key package versions (xgboost, numpy, pandas, scikit-learn), the platform, and the date.

### 5. Freeze the protocol
- **`validation/PROTOCOL.md`:**
  - cohorts: the temporal test set of 2,637 programs; the 2020–21 mature subset of 1,486;
  - primary endpoint: approval rate in the top 10% of programs, with secondary metrics;
  - the baseline list and the rule for picking the strongest baseline: the best non-ML baseline on top-10% approval rate in **drug-grouped CV on the training period**, chosen before any test result is seen;
  - bootstrap: drug-cluster, paired, B = 2,000, seed 0;
  - one Holm family per experiment;
  - per experiment: the E1–E4 designs from the approved plan, including T ∈ {2, 3, 5}, 20 size-matched subsamples, and the actual-completion proxy;
  - figure conventions.
- **`validation/DEVIATIONS.md`:** starts with the decisions already made:
  - no FDA approval dates;
  - no prior-approval baseline or strata;
  - no feature-removal model;
  - E5 and E6 dropped;
  - Ongoing labels used as they are.

### 6. Figure
- `validation/s0/plot.py` produces `validation/s0/figures/reproduction.{png,pdf}`:
  - (a) a dot plot of reproduced vs reported for every traced number, with an identity line and mismatches marked;
  - (b) a bar chart of the claim counts: matched, mismatched, untraced.

### 7. Commit and tag (needs your OK)
- Commit 1: archive, manuscript reconciliation and S0 figure. Tag **`manuscript-v1-frozen`**.
- Commit 2: `PROTOCOL.md` and `DEVIATIONS.md`. Tag **`validation-protocol-v1`**.
- Tags stay local, with no push, unless you ask.

## Done when
- Every test passes, the retrained copy matches the saved results, and every figure CSV is identical.
- Every manuscript number is either matched, or recorded as a mismatch or untraced with an explanation.
- The archive manifest verifies (`shasum -c`).
- Both tags exist, and the protocol commit comes before any E1–E4 code.

## Decisions for you
1. Unignore `paper_figures/**/data/`. Recommended: yes, these are small result CSVs.
2. Is the Revised docx (Dec 10) the version to check against?
