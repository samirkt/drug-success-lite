## Scope and conventions
This report gives the exact results and methods of four validation experiments (E1–E4) on the released models. All numbers are read directly from the committed result files in `validation/e1`–`e4/results/`.

| Item | Definition |
| --- | --- |
| Programs | Drug–disease development programs (one drug, one indication) |
| Training period | Programs whose earliest trial started in 2019 or earlier: 11,497 programs, 1,845 approved (16.0%) |
| Test set | Programs starting 2020 or later: 2,637 programs, 1,137 drugs, 624 approved (23.7%) |
| Mature test cohort | Test programs starting 2020–2021: 1,486 programs, 798 drugs, 210 approved (14.1%) |
| Primary endpoint | Approval rate among the top 10% of programs ranked by each method |
| Primary model | Molecule + disease (MD) for E1; full model for E2–E4. The other is reported alongside |
| Strongest baseline | Combined historical drug + disease approval rate, chosen on training-period CV before any test evaluation |
| Confidence intervals | 95% percentile intervals from a drug-cluster paired bootstrap, B = 2,000, seed 0 |
| p-values | Two-sided bootstrap p = 2 × min(P(Δ ≤ 0), P(Δ ≥ 0)) |
| Multiplicity | Holm correction within one prespecified family per experiment |

**Units:** approval rates and their differences are in percent and percentage points (pp). ROC-AUC, PR-AUC, Brier and ECE are on the 0–1 scale.

**Brackets:** square brackets give the 95% CI.

**Unadjusted values:** p-values are unadjusted unless labelled "Holm".
