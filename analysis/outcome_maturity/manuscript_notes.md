# Manuscript implications — outcome maturity / censoring sensitivity

## 1. State the outcome-data cutoff (Methods)

No cutoff is currently stated. The defensible empirical bound is the latest
registry update in the outcome-adjudication inputs:

> Outcome labels reflect program status observed through **May 7, 2026** (the
> most recent registry update date among all records in the adjudication
> inputs; median record update June 2023).

Note: approval/commercialization *date* columns are unpopulated in the source
table, so a time-to-event (survival) formulation is not reconstructible from
the current data — the sensitivity analysis below is the start-window
restriction the reviewer suggested, not a survival redesign.

## 2. Relabel "eventual approval" (throughout)

Where the retrospective label is described, replace "eventual approval" with:

> **observed FDA approval outcome at the study cutoff**

with one explanatory sentence: eventual approval is the intended endpoint, but
the empirical benchmark observes outcomes only through a finite cutoff
(May 2026), so labels are approval-vs-failure *as adjudicated at that date*.

## 3. Report the exclusion and maturity structure (new supplementary table; data in `counts_by_year.csv`)

Test-set composition by program-start year (label base rate ramps as expected
under right-censoring — failures require elapsed time, approvals are inherited
at the drug level):

| start year | n | pos rate |
|---|---|---|
| 2020 | 791 | 0.118 |
| 2021 | 695 | 0.168 |
| 2022 | 510 | 0.200 |
| 2023 | 338 | 0.266 |
| 2024 | 172 | 0.547 |
| 2025 | 82 | 0.963 |
| 2026 | 49 | 1.000 |

Ongoing/unresolved exclusions in the source cohort rise from 46% (2020 starts)
to 89% (2025-26 starts); across the whole post-2019 test window, 66.7% of
candidate rows were excluded as Ongoing. Report both tables transparently —
they are the evidence that year composition is driven by outcome maturity, not
model behavior.

## 4. The sensitivity analysis itself (new paragraph + supplementary table; data in `results.csv`)

Primary mature subset = programs starting **2020–2021** (≥ ~4.4 years
follow-up at the May 2026 cutoff; n = 1,486, base rate 14.1%). All CIs are
drug-cluster bootstrap (consistent with the revised main-table CIs).

| model | full test ROC-AUC | 2020–21 ROC-AUC [95% CI] |
|---|---|---|
| full model | 0.770 | **0.788** [0.750, 0.823] |
| molecule + disease | 0.751 | 0.779 [0.740, 0.816] |
| molecule only | 0.721 | 0.729 [0.685, 0.768] |
| HINT adapted | 0.619 | 0.622 [0.580, 0.665] |
| ChemAP | 0.462 | 0.462 [0.417, 0.509] |

Suggested prose:

> Restricting evaluation to programs with at least ~4.5 years of follow-up
> (initiated 2020–2021) leaves ROC-AUC essentially unchanged or slightly
> higher for every model (full model 0.788 vs 0.770 on the full test set),
> with the model ranking fully preserved; intermediate follow-up cutoffs
> interpolate smoothly (Table SX). PR-AUC declines on the mature subset (full
> model 0.445 vs 0.555) in proportion to the lower approval base rate of the
> mature window (14.1% vs 23.7%), the expected mechanical behavior of
> precision-based metrics under a rarer positive class rather than a loss of
> discrimination. Discrimination is therefore robust to restricting the test
> set to programs with a common minimum follow-up.

## 5. Caveat to keep out of over-claim territory

The mature-subset analysis addresses non-stationary label maturity *among
adjudicated programs*. It does not bound the effect of the Ongoing exclusions
themselves (a Manski-style `ongoing_policy="fail"` lower-bound run exists as a
config flip in `dsm/config.py` but requires retraining — available as a
follow-up if a reviewer pushes further).
