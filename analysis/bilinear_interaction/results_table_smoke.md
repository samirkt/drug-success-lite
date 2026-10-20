## Neural models (test set, mean over seeds; drug-cluster 95% CI)

| subset | model | ROC-AUC | PR-AUC | within-drug AUC |
|---|---|---|---|---|
| all | drug_only | 0.690 [0.657, 0.715] ± 0.003 | 0.390 [0.338, 0.432] ± 0.004 | 0.500 [0.500, 0.500] |
| all | disease_only | 0.626 [0.594, 0.654] ± 0.012 | 0.336 [0.294, 0.376] ± 0.009 | 0.623 [0.534, 0.688] |
| all | additive | 0.705 [0.682, 0.727] ± 0.008 | 0.413 [0.363, 0.462] ± 0.008 | 0.621 [0.546, 0.667] |
| all | bilinear | 0.702 [0.680, 0.724] ± 0.000 | 0.418 [0.370, 0.459] ± 0.000 | 0.634 [0.573, 0.674] |
| seen | drug_only | 0.696 [0.660, 0.725] ± 0.002 | 0.387 [0.332, 0.443] ± 0.000 | 0.500 [0.500, 0.500] |
| seen | disease_only | 0.626 [0.600, 0.658] ± 0.012 | 0.329 [0.286, 0.383] ± 0.009 | 0.626 [0.551, 0.681] |
| seen | additive | 0.713 [0.679, 0.736] ± 0.006 | 0.415 [0.356, 0.479] ± 0.004 | 0.623 [0.561, 0.669] |
| seen | bilinear | 0.707 [0.675, 0.732] ± 0.000 | 0.419 [0.350, 0.482] ± 0.001 | 0.636 [0.582, 0.687] |
| unseen | drug_only | 0.654 [0.578, 0.731] ± 0.012 | 0.429 [0.322, 0.574] ± 0.038 | 0.500 [0.500, 0.500] |
| unseen | disease_only | 0.617 [0.562, 0.659] ± 0.010 | 0.375 [0.299, 0.484] ± 0.008 | 0.513 [0.292, 0.650] |
| unseen | additive | 0.659 [0.593, 0.721] ± 0.023 | 0.418 [0.331, 0.542] ± 0.034 | 0.539 [0.250, 0.838] |
| unseen | bilinear | 0.665 [0.590, 0.721] ± 0.003 | 0.426 [0.339, 0.563] ± 0.008 | 0.539 [0.337, 0.851] |

## Bilinear − additive (paired drug-cluster bootstrap)

| subset | metric | Δ [95% CI] | CI excludes 0 | seeds bilinear > additive |
|---|---|---|---|---|
| all | roc_auc | -0.003 [-0.013, 0.005] | False | 1/2 |
| all | pr_auc | 0.005 [-0.015, 0.023] | False | 2/2 |
| all | within_auc | 0.013 [-0.042, 0.060] | False | 2/2 |
| seen | roc_auc | -0.006 [-0.017, 0.003] | False | 0/2 |
| seen | pr_auc | 0.004 [-0.017, 0.018] | False | 2/2 |
| seen | within_auc | 0.013 [-0.033, 0.067] | False | 2/2 |
| unseen | roc_auc | 0.006 [-0.019, 0.026] | False | 1/2 |
| unseen | pr_auc | 0.008 [-0.030, 0.048] | False | 1/2 |
| unseen | within_auc | 0.000 [-0.044, 0.119] | False | 0/2 |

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
