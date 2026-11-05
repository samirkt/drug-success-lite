| config (training rows) | within-drug AUROC | top-1 hit |
|---|---|---|
| xgb_clf (all rows) | 0.709 [0.646, 0.769] | 0.585 [0.533, 0.638] |
| xgb_rank (mixed drugs only, by construction) | 0.677 [0.606, 0.744] | 0.600 [0.546, 0.657] |
| xgb_clf_mixed (mixed drugs only) | 0.664 [0.601, 0.736] | 0.592 [0.544, 0.644] |

| Δ (paired, drug-cluster bootstrap) | within-drug AUROC | top-1 hit | seeds better (AUROC) |
|---|---|---|---|
| xgb_rank − xgb_clf | -0.032 [-0.066, -0.001] | +0.015 [-0.034, +0.062] | 1/5 |
| xgb_rank − xgb_clf_mixed | +0.012 [-0.019, +0.041] | +0.008 [-0.036, +0.048] | 3/5 |
| xgb_clf_mixed − xgb_clf | -0.045 [-0.064, -0.022] | +0.008 [-0.028, +0.044] | 0/5 |
