# Brier score: calibrated models vs baselines

    PYTHONDONTWRITEBYTECODE=1 uv run python analysis/brier_comparison/run.py --fit-calibrator   # once, ~20 s
    PYTHONDONTWRITEBYTECODE=1 uv run python analysis/brier_comparison/run.py                    # add --no-txgnn to skip TxGNN
    uv run python analysis/brier_comparison/plot_results.py                                     # main_results.png

**Question.** Whose probabilities are more accurate? Brier score = mean of (probability − outcome)²; lower is better.

## Results (model − baseline; negative = model better; Holm-adjusted p)

| Baseline | Full model, 2020–2021 | M+D, 2020–2021 | Full model, full holdout | M+D, full holdout |
|---|---|---|---|---|
| Combined rate | −0.0055 [−0.0107, −0.0004], p = 0.035 | −0.0077 [−0.0124, −0.0030], p = 0.003 | −0.0028 [−0.0082, +0.0026], p = 0.312 | −0.0038 [−0.0087, +0.0011], p = 0.264 |
| Drug rate | −0.0161 [−0.0234, −0.0090], p < 0.001 | −0.0183 [−0.0253, −0.0114], p < 0.001 | −0.0108 [−0.0172, −0.0045], p = 0.003 | −0.0118 [−0.0180, −0.0056], p = 0.001 |
| Disease rate | −0.0158 [−0.0227, −0.0090], p < 0.001 | −0.0179 [−0.0247, −0.0113], p < 0.001 | −0.0227 [−0.0301, −0.0156], p < 0.001 | −0.0237 [−0.0305, −0.0171], p < 0.001 |
| TxGNN (covered programs) | −0.0179 [−0.0282, −0.0083], p < 0.001 | −0.0212 [−0.0314, −0.0115], p < 0.001 | −0.0278 [−0.0382, −0.0182], p < 0.001 | −0.0280 [−0.0382, −0.0187], p < 0.001 |

| Brier score | Full model | M+D | Combined | Drug | Disease | Constant |
|---|---|---|---|---|---|---|
| Full holdout (2,637) | 0.1557 | 0.1547 | 0.1585 | 0.1665 | 0.1784 | 0.1864 |
| 2020–2021 (1,486) | 0.1013 | 0.0992 | 0.1068 | 0.1175 | 0.1171 | 0.1217 |

| Covered programs | Full model | M+D | TxGNN | Combined |
|---|---|---|---|---|
| Full holdout (1,564) | 0.1554 | 0.1551 | 0.1831 | 0.1601 |
| 2020–2021 (878) | 0.1014 | 0.0982 | 0.1194 | 0.1089 |

- Both models beat the drug rate, disease rate and TxGNN in both windows.
- Against the combined rate both win in 2020–2021, and neither does on the full holdout. The full model's 2020–2021 result is borderline (p = 0.035).
- Full and M+D do not differ significantly (p = 0.23 in 2020–2021, 0.59 on the full holdout).

## Method
- **Calibration.** M+D uses its saved Platt calibrator. The full model ships none, so `run.py` makes the same
  `fit_calibrator(train, validation, features, seed=SEED, n_components=PCA_COMPONENTS)` call with the full feature list,
  and applies it to the released raw scores. Doing the same for M+D reproduces its saved calibrated probabilities exactly
  (max difference 0). Only training and validation rows are used.
- **Historical rates.** `baseline_incremental_value/core.py`, M = 1. The combined rate is a fitted logistic regression (sigmoid of its score).
- **TxGNN.** Own edge masked (weak mask). Raw scores are not probabilities, so they are Platt-calibrated on 6,797
  training-period pairs (`txgnn_cv` scores, `drug` design, repeat 0). This can't copy the models' procedure exactly because
  TxGNN is not trained on our labels. Compared only on the programs it covers, with every method rescored there.
- **Statistics.** Paired bootstrap over drugs, 100,000 resamples, seed 0. Holm correction over 8 tests per window
  (2 models × [3 rates + TxGNN]). p uses the +1 correction, 2 × (1 + count) / (resamples + 1), so it is never 0;
  the smallest possible p is 0.00002, or 0.00016 after correction for 8 tests. Other `comparisons.csv` rows are unadjusted.

## Side checks (`sensitivity.csv`, unadjusted p)
- **Calibration hurts on the full holdout and helps in 2020–2021.** Full model, raw vs calibrated: 0.1480 vs 0.1557
  (p = 0.009) on the holdout, 0.1152 vs 0.1013 (p < 0.001) in 2020–2021. M+D: 0.1510 vs 0.1547 (p = 0.29), 0.1232 vs 0.0992 (p < 0.001).
- Platt-calibrating the drug and disease rates too does not change any conclusion.
- With M = 5 or 10 the combined rate is worse (0.1608 / 0.1624 on the holdout). The models then beat it there
  (unadjusted p between 0.0006 and 0.049), so "no difference on the full holdout" depends on M = 1, the primary setting.

## Caveats
- 2020–2021 is the more trustworthy window. Approval rates climb in later start years (55% in 2024, 100% in 2026)
  because unresolved programs are excluded, so the full holdout partly rewards predicting high.
  The models predict 14–16% on average there, against 23.7% observed.
- TxGNN's released weights learned from some of these drug–disease links; masking cannot undo that.
  Its training-period scores may therefore be too optimistic, which would make its calibration worse.
- The bootstrap covers which drugs were sampled, not randomness from retraining.
