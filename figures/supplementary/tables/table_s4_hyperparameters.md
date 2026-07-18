**Table S4. Hyperparameters for the task-specific model and both baselines.**

| Model | Hyperparameter | Value | Source |
| --- | --- | --- | --- |
| XGBoost (all our-data models) | objective | binary:logistic | dsm/model.py |
| XGBoost (all our-data models) | n_estimators | 1000 | dsm/model.py |
| XGBoost (all our-data models) | max_depth | 6 | dsm/model.py |
| XGBoost (all our-data models) | learning_rate | 0.05 | dsm/model.py |
| XGBoost (all our-data models) | subsample | 0.85 | dsm/model.py |
| XGBoost (all our-data models) | colsample_bytree | 0.85 | dsm/model.py |
| XGBoost (all our-data models) | min_child_weight | not set (XGBoost default 1) | dsm/model.py |
| XGBoost (all our-data models) | gamma | not set (default 0) | dsm/model.py |
| XGBoost (all our-data models) | reg_alpha | not set (0) | dsm/model.py |
| XGBoost (all our-data models) | reg_lambda | 1.0 | dsm/model.py |
| XGBoost (all our-data models) | scale_pos_weight | n_negative / n_positive on the training split (5.23) | dsm/model.py |
| XGBoost (all our-data models) | early_stopping_rounds | 50 | dsm/model.py |
| XGBoost (all our-data models) | eval_metric | auc | dsm/model.py |
| XGBoost (all our-data models) | tree_method | hist | dsm/model.py |
| XGBoost (all our-data models) | random_state | 0 | dsm/model.py |
| XGBoost (all our-data models) | n_jobs | -1 | dsm/model.py |
| HINT (adapted) | epochs | 5 | hint/run_experiment.py |
| HINT (adapted) | learning_rate | 1e-3 | hint/run_experiment.py |
| HINT (adapted) | optimizer | Adam (weight_decay 0) | hint/run_experiment.py |
| HINT (adapted) | loss | BCEWithLogits (unweighted) | hint/run_experiment.py |
| HINT (adapted) | batch_size | 32 | hint/run_experiment.py |
| HINT (adapted) | valid_fraction | 0.10 | hint/run_experiment.py |
| HINT (adapted) | seed | 42 | hint/run_experiment.py |
| HINT (adapted) | device | cpu | hint/run_experiment.py |
| HINT (adapted) | MPNN hidden / depth | 50 / 3 | hint/run_experiment.py |
| HINT (adapted) | GRAM disease embedding | 50 | hint/run_experiment.py |
| HINT (adapted) | protocol embedding (out / highway) | 50 / 3 | hint/run_experiment.py |
| HINT (adapted) | global interaction (embed / highway / gnn) | 50 / 2 / 50 | hint/run_experiment.py |
| HINT (adapted) | MPNN pretraining | ADMET multitask | hint/run_experiment.py |
| ChemAP (structure-only) | training | none (pretrained, out-of-box) | dsm/models/chemap_adapter.py |
| ChemAP (structure-only) | upstream commit | 3f057858ecf756035b507de403f518c3c1d66996 | dsm/models/chemap_adapter.py |
| ChemAP (structure-only) | checkpoints | DrugApp students, seed 7, knowledge-distilled variant | dsm/models/chemap_adapter.py |
| ChemAP (structure-only) | prediction | mean of ECFP and SMILES student probabilities | dsm/models/chemap_adapter.py |
| ChemAP (structure-only) | inference seed | 7 | dsm/models/chemap_adapter.py |
