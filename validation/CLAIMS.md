# Validation claims table and recommendation (DRAFT)

**Scope:** S0 (reproduction), E1–E4 as frozen in `PROTOCOL.md` (tag `validation-protocol-v1`), with the deviations in
`DEVIATIONS.md` (D1–D11, S0-1, S0-2, S3-1). **Summary figure:** `figures/summary.pdf`. Machine-readable table:
`summary/claims.csv`. Verdict rules (PROTOCOL §1.7): Supported = same sign and CI excludes 0; Qualify = same sign but CI
includes 0, or effect less than half of the manuscript's; Remove = sign reversed.

**Tally:** 3 supported, 6 qualify, 0 remove, 2 not tested.

## Claims
| ID | Claim | Where | Evidence from | Verdict | Evidence | Suggested change |
|---|---|---|---|---|---|---|
| C1 | Top-10% programs: 67.0% approved, +15.8 pp over historical drug rates | Abstract; Results; Fig 1 | S0, E2, E1, E3 | **Qualify** | Reproduces exactly. Vs the prespecified strongest baseline (combined drug + disease rate): +7.6 pp [0.8, 14.4], Holm p = 0.052 (E2); n.s. in 2020–21 starts (+6.6, E2; +4.5 with unresolved, E3); not significant when training only on settled programs (E1). | Lead with the combined rate (59.4%): +7.6 pp [0.8, 14.4]. Keep the drug-rate comparison as secondary. Say the gain is largest at small budgets (top 5%: +14.4 pp, p = 0.003). |
| C2 | Significant improvements over both individual historical rates at top 5, 10 and 20% | Results | E2 | **Supported** | Holds against drug and disease rates individually. Against the combined rate only at 5% and 10%. | Keep; add the combined-rate comparison alongside. |
| C3 | Models give more accurate probabilities than historical approval rates (Brier) | Results | E2 | **Qualify** | Supported vs individual rates. Vs the combined rate: full p = 0.052, MD p = 0.003 (2020–21 starts). | State that MD beats the combined rate on Brier; full does not reach significance. |
| C4 | ROC-AUC 0.771 (full) / 0.773 (MD) on the temporal test set | Results | S0, E2, E3 | **Supported** | Reproduces exactly. Ranking signal holds with unresolved programs added (2020–21: 0.79 → 0.77, E3). Not distinguishable from the combined rate overall (+0.019, p = 0.065). | Keep; report the combined rate's ROC-AUC (0.75) next to it. |
| C5 | Full and molecule + disease models perform similarly; most value comes from molecule + disease | Results; Discussion | E2, E3, E1 | **Supported** | Full − MD top 10%: +1.1 [−4.8, 5.3] (E2); −1.5 [−5.1, 3.2] with unresolved (E3). MD degrades less than full under restricted training (E1). | Keep. Consider presenting MD as the primary model: it is as accurate, more robust, and has no approval-related features. |
| C6 | Temporal holdout shows generalization to later-started programs | Results; Discussion | E1 | **Qualify** | Training only on programs settled ≥ 2/3/5 years before the cutoff: MD stays within the size-matched subsample band (pre-set test passed) but below its mean at every buffer (−1 to −9 pp); full falls below the band. Advantage over a combined rate refit on the same data ≤ +7 pp, not Holm-significant. | Add E1 as a sensitivity analysis; keep the limitation that historical label snapshots are not reconstructed. |
| C7 | Approval rates among top-ranked recent programs (absolute values) | Results; Fig 3 | E3 | **Qualify** | These are rates among resolved programs. Counting 2020–21 programs still unresolved in May 2026 as not approved: top 10% 49% → 28%; enrichment over the cohort rate unchanged (3.5×). | Say 'among resolved programs'; add the E3 sensitivity sentence. |
| C8 | The approach can score previously unseen drugs (vs TxGNN) | Discussion | E4 | **Qualify** | Unseen molecules (n = 270): top 10% 44% vs 21.5% cohort rate, ROC-AUC 0.71 (0.78 for seen). Vs combined rate +5.6 pp [−14.8, 32.4]. Unseen-by-drug-ID results are inflated by 122 programs with new IDs but known molecules. | Keep the capability statement; report unseen-molecule performance; define 'unseen' by molecule, not drug ID. |
| C9 | Advantage over historical rates holds across development stages | (implicit in headline) | E4 | **Qualify** | Present for programs entering at phase 1 (+13 pp) and phase 4 (+14 pp); absent at phase 2 (−3) and 3 (0). No subgroup Holm-significant. | Avoid implying a uniform advantage; optionally report by phase in the supplement. |
| C10 | Disease prioritization within drugs (Fig 4) | Results; Fig 4 | — | **Not tested** | E6 dropped (D7). Not re-tested against stronger baselines or with multiplicity correction. | Keep the existing statement that its p-values are unadjusted. |
| C11 | Label accuracy (audit 94/100) | Methods | S0 | **Not tested** | Reproduced from the existing audit only; E5 dropped (D6). | No change. |

## Recommendation

**Overall: submit with revisions to framing; no result needs removing.** Every manuscript number reproduces exactly
(S0: 95 of 95 traceable numbers), and no claim reverses sign under any test. What changes is the size of the claimed
advantage and how it is presented.

1. **What holds.**
   - The models rank programs with a real signal: the top 10% has about 3.5× the cohort approval rate, ROC-AUC 0.77,
     and this survives adding unresolved programs (E3) and holds, above random, for molecules never seen in training
     (E4).
   - Molecule + disease is as good as the full model everywhere it was tested, and more robust when training is
     restricted (E1).
2. **What must change: the headline comparator.**
   - The +15.8 pp headline compares against the historical drug rate. Against the prespecified strongest baseline,
     the combined drug + disease rate, the advantage is **+7.6 pp [0.8, 14.4]**, Holm p = 0.052 (E2).
   - That advantage is not significant in 2020–21 starts (E2, E3), when training only on settled programs (E1), or in
     any single subgroup after correction (E4). It is largest at the smallest budgets (top 5%: +14.4 pp, p = 0.003).
   - Suggested framing: the model "matches and modestly exceeds the best historical-rate baseline, most clearly among
     its highest-ranked programs", with the drug-rate comparison as secondary.
3. **Add three sensitivity statements.**
   - E1: settled-only training (C6).
   - E3: absolute rates are among resolved programs; with unresolved counted the top 10% falls from 49% to 28% while
     enrichment is unchanged (C7).
   - E4: unseen-molecule performance, with "unseen" defined by molecule identity (C8).
4. **Consider making molecule + disease the primary model.** It performs the same, beats the combined rate on Brier
   (p = 0.003), degrades less under restricted training, and uses no approval-related biological features, which
   removes the feature-leakage question.
5. **Reproducibility notes for the code release.**
   - S0-1: `analysis/cluster_ci/manuscript_notes.md` quotes older models; run with `DSM_RUNS=runs_repro`.
   - S3-1: the released pipelines score in a batch-dependent way (float32 PCA rounding flips some tree splits); the
     published predictions reproduce only when the test set is scored as one batch.
6. **Not tested** (by decision): disease prioritization (Fig 4, D7) and label accuracy beyond the existing audit (D6).
   Keep the manuscript's existing caveats for both.
