## Neural models (test set, mean over seeds; drug-cluster 95% CI)

| subset | model | ROC-AUC | PR-AUC | within-drug AUC |
|---|---|---|---|---|
| all | drug_only | 0.690 [0.661, 0.717] ± 0.009 | 0.390 [0.340, 0.442] ± 0.007 | 0.500 [0.500, 0.500] |
| all | disease_only | 0.650 [0.623, 0.679] ± 0.005 | 0.349 [0.310, 0.396] ± 0.005 | 0.661 [0.606, 0.711] |
| all | additive | 0.706 [0.677, 0.731] ± 0.006 | 0.410 [0.355, 0.468] ± 0.003 | 0.626 [0.544, 0.698] |
| all | bilinear | 0.699 [0.672, 0.724] ± 0.008 | 0.417 [0.363, 0.474] ± 0.007 | 0.637 [0.589, 0.685] |
| seen | drug_only | 0.699 [0.668, 0.728] ± 0.008 | 0.389 [0.340, 0.444] ± 0.004 | 0.500 [0.500, 0.500] |
| seen | disease_only | 0.651 [0.620, 0.679] ± 0.006 | 0.345 [0.300, 0.394] ± 0.007 | 0.663 [0.605, 0.715] |
| seen | additive | 0.715 [0.686, 0.744] ± 0.005 | 0.411 [0.358, 0.478] ± 0.004 | 0.628 [0.546, 0.699] |
| seen | bilinear | 0.708 [0.678, 0.735] ± 0.009 | 0.421 [0.363, 0.482] ± 0.008 | 0.639 [0.589, 0.684] |
| unseen | drug_only | 0.634 [0.563, 0.702] ± 0.033 | 0.413 [0.313, 0.539] ± 0.038 | 0.500 [0.500, 0.500] |
| unseen | disease_only | 0.640 [0.579, 0.701] ± 0.004 | 0.383 [0.299, 0.485] ± 0.008 | 0.584 [0.215, 0.670] |
| unseen | additive | 0.643 [0.573, 0.706] ± 0.021 | 0.413 [0.311, 0.531] ± 0.029 | 0.526 [0.246, 0.801] |
| unseen | bilinear | 0.641 [0.574, 0.703] ± 0.024 | 0.404 [0.310, 0.519] ± 0.020 | 0.579 [0.307, 0.863] |

## Bilinear − additive (paired drug-cluster bootstrap)

| subset | metric | Δ [95% CI] | CI excludes 0 | seeds bilinear > additive |
|---|---|---|---|---|
| all | roc_auc | -0.006 [-0.013, 0.001] | False | 2/5 |
| all | pr_auc | 0.007 [-0.012, 0.022] | False | 4/5 |
| all | within_auc | 0.012 [-0.033, 0.070] | False | 4/5 |
| seen | roc_auc | -0.007 [-0.016, 0.000] | False | 0/5 |
| seen | pr_auc | 0.010 [-0.012, 0.025] | False | 5/5 |
| seen | within_auc | 0.011 [-0.033, 0.064] | False | 4/5 |
| unseen | roc_auc | -0.002 [-0.021, 0.018] | False | 3/5 |
| unseen | pr_auc | -0.009 [-0.038, 0.021] | False | 1/5 |
| unseen | within_auc | 0.053 [-0.025, 0.133] | False | 3/5 |

## Existing XGBoost results (reported as-is, not re-run)

| source | model | subset | metric | value [95% CI] |
|---|---|---|---|---|
| runs/abl_molecule/metrics.json | abl_molecule | all | roc_auc | 0.721 [0.698, 0.741] |
| runs/abl_molecule/metrics.json | abl_molecule | all | pr_auc | 0.418 [0.381, 0.457] |
| runs/abl_molecule/stratified.json | abl_molecule | seen | roc_auc | 0.727 |
| runs/abl_molecule/stratified.json | abl_molecule | seen | pr_auc | 0.416 |
| runs/abl_molecule/stratified.json | abl_molecule | unseen | roc_auc | 0.687 |
| runs/abl_molecule/stratified.json | abl_molecule | unseen | pr_auc | 0.512 |
| runs/abl_disease/metrics.json | abl_disease | all | roc_auc | 0.667 [0.643, 0.690] |
| runs/abl_disease/metrics.json | abl_disease | all | pr_auc | 0.376 [0.344, 0.417] |
| runs/abl_disease/stratified.json | abl_disease | seen | roc_auc | 0.667 |
| runs/abl_disease/stratified.json | abl_disease | seen | pr_auc | 0.374 |
| runs/abl_disease/stratified.json | abl_disease | unseen | roc_auc | 0.650 |
| runs/abl_disease/stratified.json | abl_disease | unseen | pr_auc | 0.401 |
| runs/abl_md/metrics.json | abl_md | all | roc_auc | 0.751 [0.728, 0.771] |
| runs/abl_md/metrics.json | abl_md | all | pr_auc | 0.517 [0.475, 0.556] |
| runs/abl_md/stratified.json | abl_md | seen | roc_auc | 0.761 |
| runs/abl_md/stratified.json | abl_md | seen | pr_auc | 0.522 |
| runs/abl_md/stratified.json | abl_md | unseen | roc_auc | 0.676 |
| runs/abl_md/stratified.json | abl_md | unseen | pr_auc | 0.501 |
| analysis/conditional_ablation/results.csv | abl_molecule | all | within_auc | 0.500 [0.500, 0.500] |
| analysis/conditional_ablation/results.csv | abl_disease | all | within_auc | 0.678 [0.633, 0.716] |
| analysis/conditional_ablation/results.csv | abl_md | all | within_auc | 0.677 [0.618, 0.738] |
| analysis/interaction_test/results.csv | xgb_add | all | roc_auc | 0.718 |
| analysis/interaction_test/results.csv | xgb_add | all | pr_auc | 0.445 |
| analysis/interaction_test/results.csv | xgb_add | all | within_auc | 0.635 [0.583, 0.684] |
| analysis/interaction_test/results.csv | xgb_int | all | roc_auc | 0.727 |
| analysis/interaction_test/results.csv | xgb_int | all | pr_auc | 0.467 |
| analysis/interaction_test/results.csv | xgb_int | all | within_auc | 0.664 [0.599, 0.736] |
| analysis/interaction_test/results.csv | xgb_dis | all | roc_auc | 0.629 |
| analysis/interaction_test/results.csv | xgb_dis | all | pr_auc | 0.360 |
| analysis/interaction_test/results.csv | xgb_dis | all | within_auc | 0.662 [0.606, 0.708] |
| analysis/interaction_test/results.csv | xgb_mol | all | roc_auc | 0.692 |
| analysis/interaction_test/results.csv | xgb_mol | all | pr_auc | 0.389 |
| analysis/interaction_test/results.csv | xgb_mol | all | within_auc | 0.500 [0.500, 0.500] |
| analysis/interaction_test/results.csv | xgb_add | seen | roc_auc | 0.731 |
| analysis/interaction_test/results.csv | xgb_add | seen | pr_auc | 0.451 |
| analysis/interaction_test/results.csv | xgb_add | seen | within_auc | 0.634 [0.583, 0.682] |
| analysis/interaction_test/results.csv | xgb_int | seen | roc_auc | 0.734 |
| analysis/interaction_test/results.csv | xgb_int | seen | pr_auc | 0.471 |
| analysis/interaction_test/results.csv | xgb_int | seen | within_auc | 0.668 [0.603, 0.733] |
| analysis/interaction_test/results.csv | xgb_dis | seen | roc_auc | 0.632 |
| analysis/interaction_test/results.csv | xgb_dis | seen | pr_auc | 0.358 |
| analysis/interaction_test/results.csv | xgb_dis | seen | within_auc | 0.662 [0.606, 0.707] |
| analysis/interaction_test/results.csv | xgb_mol | seen | roc_auc | 0.699 |
| analysis/interaction_test/results.csv | xgb_mol | seen | pr_auc | 0.388 |
| analysis/interaction_test/results.csv | xgb_mol | seen | within_auc | 0.500 [0.500, 0.500] |
| analysis/interaction_test/results.csv | xgb_add | unseen | roc_auc | 0.634 |
| analysis/interaction_test/results.csv | xgb_add | unseen | pr_auc | 0.428 |
| analysis/interaction_test/results.csv | xgb_add | unseen | within_auc | 0.684 [0.429, 0.905] |
| analysis/interaction_test/results.csv | xgb_int | unseen | roc_auc | 0.679 |
| analysis/interaction_test/results.csv | xgb_int | unseen | pr_auc | 0.459 |
| analysis/interaction_test/results.csv | xgb_int | unseen | within_auc | 0.500 [0.345, 1.000] |
| analysis/interaction_test/results.csv | xgb_dis | unseen | roc_auc | 0.594 |
| analysis/interaction_test/results.csv | xgb_dis | unseen | pr_auc | 0.379 |
| analysis/interaction_test/results.csv | xgb_dis | unseen | within_auc | 0.684 [0.333, 0.833] |
| analysis/interaction_test/results.csv | xgb_mol | unseen | roc_auc | 0.651 |
| analysis/interaction_test/results.csv | xgb_mol | unseen | pr_auc | 0.416 |
| analysis/interaction_test/results.csv | xgb_mol | unseen | within_auc | 0.500 [0.500, 0.500] |
| analysis/interaction_test/deltas.csv | xgb_int-xgb_add | all | d_roc_auc | 0.009 [-0.009, 0.026] |
| analysis/interaction_test/deltas.csv | xgb_int-xgb_add | all | d_within_auc | 0.029 [-0.019, 0.085] |
| analysis/interaction_test/deltas.csv | xgb_int-xgb_add | seen | d_roc_auc | 0.002 [-0.015, 0.020] |
| analysis/interaction_test/deltas.csv | xgb_int-xgb_add | seen | d_within_auc | 0.034 [-0.015, 0.087] |
| analysis/interaction_test/deltas.csv | xgb_int-xgb_add | unseen | d_roc_auc | 0.045 [-0.012, 0.100] |
| analysis/interaction_test/deltas.csv | xgb_int-xgb_add | unseen | d_within_auc | -0.184 [-0.291, 0.200] |
