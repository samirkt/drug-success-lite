# E4 sub-plan: Generalization (seen/unseen drugs, initial trial phase)

**Protocol:** `validation/PROTOCOL.md` §2 (E4). **Primary model:** full. MD is reported alongside.
**No training:** frozen test scores from `e2/predictions/scores_test.parquet` (full, MD, combined, drug rate, disease
rate, logreg, molecule-only, disease-only XGB). About 1–2 minutes to run.

## Question
Does the model's advantage over historical rates hold for drugs the model has never seen, and across the phase at
which a program entered the clinic? Or is it concentrated in familiar drugs and late-stage programs?

## Subgroups (test set, starts 2020+, 2,637 programs; sizes checked, no outcomes looked at beyond counts)
| Subgroup | Programs | Drugs | Approved | Rate |
|---|---|---|---|---|
| **Seen molecule** (fingerprint in training) | 2,367 | 922 | 566 | 23.9% |
| **Unseen molecule** | 270 | 215 | 58 | 21.5% |
| Seen drug ID | 2,270 | 846 | 521 | 23.0% |
| Unseen drug ID | 367 | 291 | 103 | 28.1% |
| Initial phase 1 | 376 | 292 | 54 | 14.4% |
| Initial phase 2 | 614 | 469 | 133 | 21.7% |
| Initial phase 3 | 406 | 304 | 138 | 34.0% |
| Initial phase 4 | 629 | 359 | 162 | 25.8% |
| Other (N/A or Unknown) | 612 | 375 | 137 | 22.4% |

- **Seen/unseen, primary = molecule fingerprint.** 122 programs have a new drug ID but a molecule already in training
  (duplicates under another ID); by drug ID they'd count as unseen. The drug-ID version is reported for continuity.
- **Initial phase** = phase of the program's earliest-starting linked trial (`trial_detail.trial_phase`, ties → lowest
  phase; N/A/Unknown only if every earliest trial is N/A/Unknown). 89% of programs have a single trial, so this is
  mostly that trial's phase. Every level passes the protocol's merge rule (≥ 100 programs, ≥ 10 approvals): **no
  merging needed**.
- Phase 4 at entry means the drug is already marketed for something. Interpret with that in mind (D4); it is not a
  stand-in for the dropped prior-approval strata.

## Analyses
1. **Within each subgroup** (re-ranked within it): top-10% approval rate and ROC-AUC for every method, with 95%
   drug-cluster bootstrap CIs (B = 2,000, seed 0); paired difference full − combined, and MD − combined.
2. **Holm family (prespecified):** full − combined, top 10%, across the 9 subgroups above.
3. **Top-10% composition:** of the global top 10% (264 programs) for full, MD and combined: share seen/unseen
   molecule and share in each initial phase, vs the whole test set. Shows whether the model's picks are just
   "known drugs, late phase".
4. **Secondary, exploratory (not in Holm):** difference-in-differences, (full − combined in unseen) − (full −
   combined in seen), with a bootstrap CI, so "the advantage is the same for unseen drugs" is a tested statement,
   not an eyeballed one.

## What to expect / how to read it
- **For unseen drugs the drug rate carries no information** (it is the training prior for every unseen drug), so
  the combined rate collapses to roughly the disease rate. Full − combined there is the cleanest test of whether
  molecular features add value beyond disease history.
- **Small subgroups:** unseen molecule has 270 programs, so its top 10% is only 27 programs; CIs will be wide.
  ROC-AUC is the more informative metric there. Stated in the README, not fixed by changing the endpoint.

## Readout (PROTOCOL §1.7, applied per claim)
- Claim "the approach can score previously unseen drugs" (Discussion, vs TxGNN): **Supported** if full is above
  random and the combined rate on unseen molecules with the same sign as overall; **Qualify** if the sign holds but
  the CI includes 0; **Remove** if reversed.
- The overall advantage over historical rates: **Qualify** if it is concentrated in one phase or only in seen
  drugs.

## Figures
- `e4_subgroups`: forest plot by subgroup (seen/unseen molecule, seen/unseen drug ID, phase 1–4, Other) of top 10%
  and ROC-AUC for full, MD and combined, with n / drugs / approval rate in a side table.
- `e4_differences`: full − combined per subgroup with CIs and Holm p.
- `e4_composition`: stacked bars, global top 10% (full, MD, combined) vs the whole test set, by seen/unseen and by
  initial phase.

## Files
`validation/e4/{run.py, plot.py, README.md}`; `results/{subgroups.csv, levels.csv, differences.csv,
composition.csv}`; `figures/`. Nothing written outside `validation/e4/`; `repro/` untouched.
