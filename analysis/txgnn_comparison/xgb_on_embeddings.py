#!/usr/bin/env python3
"""Stage 4c — XGBoost trained on TxGNN node embeddings, vs the same learner on our own features.

    uv run python analysis/txgnn_comparison/xgb_on_embeddings.py

Train: dataset rows (split != test) whose drug is in TxGNN and whose ICD set maps to >=1 TxGNN disease node.
Test:  the same covered (drug, ICD-set) pairs as run.py (pairs.csv), so every model scores identical pairs.

Feature sets, each on unmasked (ctrl) and strong-masked embeddings (embed_txgnn.py):
  A  [drug, disease]                 B  [drug, disease, drug*disease]  (primary)    C  [disease]  (ablation)
  disease = mean embedding of the ICD set's mapped nodes (the aggregation used throughout).
Control `own`: our pipeline's 100 features (PCA-50 molecule + SVD-50 ICD) with the same learner and grid, trained
on the same covered rows, which separates "TxGNN embeddings vs our features" from "learner / training subset".

Hyper-parameters (depth x colsample) are picked by 3-fold drug-grouped CV on training rows only, scoring pooled
within-drug AUC on out-of-fold predictions; the test pairs are never used for selection. Final scores are the mean
of 5 seeds. Writes xgb_scores.csv (per test pair) and xgb_cv.csv (selection log).
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import per_drug_stats, pooled_auc  # noqa: E402

CACHE, OUT, OUT_CV = HERE / "cache", HERE / "xgb_scores.csv", HERE / "xgb_cv.csv"
GRID = list(itertools.product([3, 6], [0.2, 0.6]))          # (max_depth, colsample_bytree)
SEEDS = range(5)
BASE = dict(objective="binary:logistic", eval_metric="auc", n_estimators=1000, learning_rate=0.05,
            subsample=0.85, reg_lambda=1.0, tree_method="hist", n_jobs=-1, early_stopping_rounds=50)


def fit_predict(X, y, groups, Xte, depth, colsample, seed) -> np.ndarray:
    """Early stopping on a drug-grouped 15% slice of the training data (as the repo's XGB wrapper does)."""
    tr, va = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed).split(X, y, groups))
    clf = XGBClassifier(**BASE, max_depth=depth, colsample_bytree=colsample, random_state=seed,
                        scale_pos_weight=float((y[tr] == 0).sum() / max(1, (y[tr] == 1).sum())))
    clf.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    return clf.predict_proba(Xte)[:, 1]


def select(X, y, groups, drugs, name, log) -> tuple:
    """Grouped-CV choice of (depth, colsample) by pooled within-drug AUC of out-of-fold predictions."""
    best = None
    for depth, cs in GRID:
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(3).split(X, y, groups):
            oof[te] = fit_predict(X[tr], y[tr], groups[tr], X[te], depth, cs, 0)
        auc = pooled_auc(per_drug_stats(pd.DataFrame({"drug": drugs, "label": y, "s": oof}), ["s"]), "s")
        log.append({"features": name, "max_depth": depth, "colsample": cs, "cv_within_drug_auc": auc})
        print(f"  {name:11s} depth={depth} colsample={cs}: cv {auc:.3f}", flush=True)
        if best is None or auc > best[0]:
            best = (auc, depth, cs)
    return best[1], best[2]


def main() -> None:
    rows = pd.read_csv(HERE / "xgb_rows.csv", keep_default_na=False)
    pairs = pd.read_csv(HERE / "pairs.csv", keep_default_na=False)
    cov = (rows.tx_drug != "") & (rows.tx_nodes != "")
    train = rows[cov & (rows.split != "test")].reset_index(drop=True)
    test = pairs[(pairs.tx_drug != "") & (pairs.tx_nodes != "")].reset_index(drop=True)
    print(f"train {len(train)} rows / {train.drug.nunique()} drugs (pos {train.label.mean():.3f});  "
          f"test {len(test)} pairs / {test.drug.nunique()} drugs", flush=True)
    y, groups, drugs = train.label.values, train.drug.values, train.drug.values

    log, scores = [], test[["drug", "icd_key"]].copy()

    def run(name, Xtr, Xte):
        t0 = time.time()
        depth, cs = select(Xtr, y, groups, drugs, name, log)
        scores[name] = np.mean([fit_predict(Xtr, y, groups, Xte, depth, cs, s) for s in SEEDS], axis=0)
        print(f"{name}: chose depth={depth} colsample={cs}  ({time.time() - t0:.0f}s)", flush=True)

    for graph in ("strong", "ctrl"):                         # headline first
        z = np.load(CACHE / f"emb_{graph}.npz")
        dv = dict(zip(z["drug_ids"], z["drug"]))
        nv = dict(zip(z["dis_ids"], z["dis"]))

        def feats(df):
            d = np.stack([dv[x] for x in df.tx_drug])
            e = np.stack([np.mean([nv[n] for n in s.split("|")], axis=0) for s in df.tx_nodes])
            return d, e

        (dtr, etr), (dte, ete) = feats(train), feats(test)
        sets = {"B": (np.hstack([dtr, etr, dtr * etr]), np.hstack([dte, ete, dte * ete])),
                "A": (np.hstack([dtr, etr]), np.hstack([dte, ete])),
                "C": (etr, ete)}
        for k, (Xtr, Xte) in sets.items():
            run(f"xgb_{k}_{graph}", Xtr, Xte)
        scores.to_csv(OUT, index=False)

    # control: our own features, same learner / grid / covered training rows
    import os
    os.environ.setdefault("DSM_ARTIFACT", "repro/models/molecule_disease.pkl")
    from dsm.datasets import materialize
    from dsm.experiments import DATASETS
    from dsm.serve import load_predictor
    pipe = load_predictor()["pipeline"]
    df = pd.read_parquet(materialize(DATASETS["ours_di"]))
    assert len(df) == len(rows) and (df["label"].astype(int).values == rows.label.values).all()
    first_test = rows[rows.split == "test"].drop_duplicates(["drug", "icd_key"]).set_index(["drug", "icd_key"])["row"]
    te_rows = [first_test[(d, k)] for d, k in zip(test.drug, test.icd_key)]

    def own(idx):
        sub = df.iloc[list(idx)]
        return pipe.transform(pd.DataFrame({"smiles": sub["smiles"].values, "icd_codes": list(sub["icd_codes"])}))

    run("xgb_own", own(train["row"]).astype(np.float32), own(te_rows).astype(np.float32))

    scores.to_csv(OUT, index=False)
    pd.DataFrame(log).to_csv(OUT_CV, index=False)
    print(f"wrote {OUT}, {OUT_CV}")


if __name__ == "__main__":
    main()
