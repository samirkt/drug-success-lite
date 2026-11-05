"""XGB binary classifier and rank:pairwise ranker on the 100-d abl_md features.

Run in its own process (see worker.py): xgboost and torch crash when loaded together.
Scores are margins / probabilities used only as relative scores.
"""

from __future__ import annotations

import numpy as np
from xgboost import XGBClassifier, XGBRanker

from util import val_within_auc

# Tree hyperparameters copied from dsm/model.py XGBClassifierModel.DEFAULTS.
XGB_PARAMS = dict(n_estimators=1000, learning_rate=0.05, max_depth=6, subsample=0.85,
                  colsample_bytree=0.85, reg_lambda=1.0, tree_method="hist", n_jobs=-1)
XGB_ES = 50


def fit_xgb_clf(d: dict, seed: int):
    y = d["y_inner"].astype(np.float32)
    spw = float((y == 0).sum() / max((y == 1).sum(), 1))
    m = XGBClassifier(objective="binary:logistic", eval_metric="auc", scale_pos_weight=spw,
                      early_stopping_rounds=XGB_ES, random_state=seed, **XGB_PARAMS)
    m.fit(d["X_inner"], y, eval_set=[(d["X_val"], d["y_val"].astype(np.float32))], verbose=False)
    val = m.predict_proba(d["X_val"])[:, 1]
    info = {"best_epoch": int(m.best_iteration), "val_within_auc": val_within_auc(val, d["y_val"], d["drug_val"])}
    return (lambda X: m.predict_proba(X)[:, 1]), info


def _sort_by_group(X, y, drug):
    y = y.astype(np.float32)
    order = np.argsort(drug, kind="stable")
    d = drug[order]
    _, qid = np.unique(d, return_inverse=True)
    return X[order], y[order], qid


def fit_xgb_rank(d: dict, seed: int, step: int = 10):
    """rank:pairwise ranker. XGBoost's built-in grouped `auc` is flat (~0.52) while the
    pooled within-drug AUC on val still climbs, so early stopping on it halts at tree 1.
    Instead grow all trees and keep the prefix (checked every `step` trees) with the best
    val pooled within-drug AUC (val only; test untouched)."""
    X, y, q = _sort_by_group(d["X_inner"], d["y_inner"], d["drug_inner"])
    Xv, yv, _ = _sort_by_group(d["X_val"], d["y_val"], d["drug_val"])
    dv = np.sort(d["drug_val"], kind="stable")
    m = XGBRanker(objective="rank:pairwise", lambdarank_pair_method="mean",
                  lambdarank_num_pair_per_sample=8, random_state=seed, **XGB_PARAMS)
    m.fit(X, y, qid=q, verbose=False)
    ks = list(range(step, XGB_PARAMS["n_estimators"] + 1, step))
    aucs = [val_within_auc(m.predict(Xv, iteration_range=(0, k)), yv, dv) for k in ks]
    best = int(np.nanargmax(aucs))
    k = ks[best]
    return (lambda Xt: m.predict(Xt, iteration_range=(0, k))), \
        {"best_epoch": k, "val_within_auc": float(aucs[best])}
