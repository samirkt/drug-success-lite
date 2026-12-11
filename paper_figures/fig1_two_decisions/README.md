# Figure 1: Two critical drug development decisions

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/fig1_two_decisions/plot.py   # fig1.{png,pdf,svg}

Overview figure. `plot.py` computes nothing: it reads each headline number from the Figure 3 and Figure 4 results, so
the numbers always match those figures. Improvements are absolute differences in approval rate, in percentage points
(pp).

| | Decision 1: Which programs should we pursue? | Decision 2: Which disease should we target? |
|---|---|---|
| Headline | **+15.8 pp** over historical drug approval rates | **+5.9 pp** over TxGNN |
| Comparison | Full model vs historical drug rate, approval rate among the top 10% of programs: 67.0% vs 51.2% | Full model vs TxGNN (weak mask), approval rate of each drug's highest-ranked disease (k = 1): 50.9% vs 45.0% |
| 95% CI, p | +8.5 to +22.0 pp, p < 0.002 | +1.1 to +10.4 pp, p = 0.02 |
| Evaluation | Temporal holdout, 2,637 programs (start ≥ 2020) | Drug-disjoint cross-validation, 512 drugs |
| Source | `../fig3_program_prioritization/data/comparisons.csv` (Figure 3) | `../fig4_topk_approval_rate/{results,comparisons}.csv` (Figure 4) |

**Choice of baseline for Decision 1.** The drug rate is the stronger of the two historical rates shown in Figure 3:
the full model beats it by 15.8 pp at Top 10%, against 23.6 pp for the disease rate. The combined historical rate
appears only in the supplement, where the gap is +7.6 pp (p = 0.03). The 2020–2021 cohort version (`fig3a_2020_2021`)
gives +13.9 pp. If the main Figure 3 switches to that cohort, change `decision1()` to read
`comparisons_2020_2021.csv` and the footer to "1,486 programs".

**Draft caption.** Figure 1. Two critical drug development decisions. Decision 1: which development programs to
pursue. Ranking temporally held-out programs (start ≥ 2020) by our model selects a higher share of FDA-approved
programs than historical drug approval rates do: 15.8 percentage points more among the top 10% (Figure 3). Decision 2:
which disease to target with a given drug. Choosing each drug's highest-ranked disease by our model yields
5.9 percentage points more approvals than TxGNN, under drug-disjoint cross-validation over 512 drugs (Figure 4).
