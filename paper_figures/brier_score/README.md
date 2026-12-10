# Brier score, programs starting 2020–2021

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/brier_score/plot.py    # brier_score_2020_2021.{png,pdf,svg}

Reads `analysis/brier_comparison/{results,comparisons}.csv`; nothing is recomputed. See that folder's README for the method.
Only 2020–2021 is shown. Later start years have inflated approval rates because unresolved programs are excluded, so
Brier scores on the full holdout are not meaningful enough to report.

**Draft caption.** Brier scores of Platt-calibrated models and baselines on temporally held-out programs that started in
2020 or 2021; lower is better. (a) All 1,486 programs (798 drugs, 210 approved). (b) The 878 programs TxGNN can score
(512 drugs, 126 approved), with our models rescored on them. Historical rates use only programs that started in 2019 or
earlier (M = 1). TxGNN scores have the pair's own graph edges removed and are Platt-calibrated on training-period pairs.
Dashed line: predicting the training approval rate for every program. Error bars: 95% drug-cluster bootstrap intervals
(100,000 resamples). Brackets: two-sided paired drug-cluster bootstrap, Holm-adjusted over the 8
comparisons shown (* p < 0.05, ** p < 0.01, *** p < 0.001).

Adjusted p-values for every comparison are in `analysis/brier_comparison/README.md`.
