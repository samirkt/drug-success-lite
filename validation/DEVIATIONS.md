# Deviations, limitations and infeasible items

Entries are appended in date order. Each states whether any test-set result had been seen at the time.

## 2026-12-10: decisions made before freezing (no test results seen)

| # | Item | Decision | Consequence |
|---|---|---|---|
| D1 | FDA approval dates | Not obtained. The labels come from an NDC lookup plus an LLM match against **current** FDA labels; the pipeline stage that would give approval dates (`adjudication_fda.py`) was never run. | Labels can't be rebuilt as they stood at the historical cutoff. E1 relies on trial-completion buffers instead. |
| D2 | Excluding definite post-cutoff approvals (E1) | Not applied: it needs approval dates. | Some leakage remains, namely approvals that came more than T years after the last trial. |
| D3 | Binary prior-FDA-approval baseline (E2) | Dropped by the user's decision. | The strongest baseline is chosen among the drug, disease and combined historical rates only. |
| D4 | Prior-approval subgroups (E4) | Dropped: they need approval dates. | Generalization is split only by seen/unseen and by initial phase. A Phase 4 initial phase implies the drug was already marketed; this is noted when interpreting, not used as a substitute. |
| D5 | Removing approval-related features from the full model (E2) | Not run, by the user's decision. | The MD model, which uses none of these features, is the answer to concerns about feature leakage. The full model's target and pathway groups contain current-release Open Targets fields, including the "Approved Drug" and "Advanced Clinical" tractability buckets, `has_indication_target_match`, and genetic scores. |
| D6 | E5 (expanded label audit) | Dropped. | The only label evidence is the existing 50 + 50 audit (94/100 correct; reproduced in S0). The labels of Ongoing programs used in E3-B are taken as they stand. |
| D7 | E6 (robustness of disease prioritization) | Dropped. | The Fig 4 claims aren't re-tested against stronger baselines or with multiplicity correction. The manuscript says its selection p-values are unadjusted. |
| D8 | Actual vs anticipated completion date | `trial_detail` has no completion-date type column. A proxy is used: terminal status and completion ≤ last update. | Some anticipated dates may be counted as actual. The proxy isn't checked against ClinicalTrials.gov unless time allows. |
| D9 | Historical trial-registry state | Not available: `last_update` and `status` are values from 2026. | The trial dates used for E1 and E3 reflect the registry as of 2026, not as of the cutoff. |
| D10 | Bootstrap resamples | The new analyses use B = 2,000; the manuscript used 1,000. | Different CI widths are a matter of resampling noise only. S0 used the manuscript's settings. |

## 2026-12-10: S0 findings (reproduction; no new test evaluation)

- **S0-1:** `analysis/cluster_ci/run.py` reproduces its committed output only with `DSM_RUNS=runs_repro`. Run with the default `runs/` folder, it reads older pre-release models (MD AUROC 0.751 vs the released 0.773). `figure_cis.py` reproduces with the default `runs/`. `analysis/cluster_ci/manuscript_notes.md` quotes the older figures (MD 0.751; full minus MD ΔROC 0.019). **The manuscript's numbers match the released models** (MD 0.773, full 0.771). Nothing was changed; this is flagged so that no number from `manuscript_notes.md` is used.
- **S0-2:** "4,190 diseases" in the manuscript counts distinct normalized indication strings. The same programs map to 1,967 distinct sets of ICD-10 codes (and 1,337 distinct sets of 3-character codes). The text could say this.
