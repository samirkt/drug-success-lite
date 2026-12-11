#!/usr/bin/env python3
"""E2 step 2: L2 logistic regression on the released molecule + disease features (PROTOCOL 1.2).

Features: repro FeaturePipeline (molecule + disease groups, 50 components each), imported read-only from repro/src.
Model: StandardScaler -> LogisticRegression(l2, lbfgs, class_weight="balanced").
C is chosen by 5-fold StratifiedGroupKFold (groups = drug, seed 0) over the 11,497 training-period programs, criterion
mean AUROC; the feature pipeline is refit inside each fold. The final model is fit on all training programs and scores
the test set. Its out-of-fold training scores at the chosen C feed a Platt calibrator (used only for Brier/ECE).

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/e2/train_logreg.py
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "repro" / "src"))
from calibration import PlattCalibrator  # noqa: E402
from config import PCA_COMPONENTS, SEED, TEST_PATH, TRAIN_PATH, VALIDATION_PATH  # noqa: E402
from data import load_split  # noqa: E402
from features import FeaturePipeline  # noqa: E402

FEATURES = ("molecule", "disease")
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]


def clf(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, solver="lbfgs", class_weight="balanced",
                                                              max_iter=5000))


def main() -> None:
    pool = pd.concat([load_split(TRAIN_PATH), load_split(VALIDATION_PATH)], ignore_index=True)
    test = load_split(TEST_PATH)
    assert len(pool) == 11497 and len(test) == 2637
    y = pool["label"].to_numpy(dtype=int)
    drug = pool["candidate_id"].str.split("__").str[0].to_numpy()

    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(pool, y, drug))
    oof = {C: np.zeros(len(pool)) for C in C_GRID}
    rows = []
    for k, (a, b) in enumerate(folds):
        A, B = pool.iloc[a].reset_index(drop=True), pool.iloc[b].reset_index(drop=True)
        pipe = FeaturePipeline.fit(A, FEATURES, seed=SEED, n_components=PCA_COMPONENTS)
        XA, XB = pipe.transform(A), pipe.transform(B)
        for C in C_GRID:
            s = clf(C).fit(XA, y[a]).decision_function(XB)
            oof[C][b] = s
            rows.append({"fold": k, "C": C, "auroc": roc_auc_score(y[b], s)})
        print(f"fold {k}: done", flush=True)
    cv = pd.DataFrame(rows)
    summ = cv.groupby("C")["auroc"].agg(["mean", "std"]).reset_index()
    best_C = float(summ.loc[summ["mean"].idxmax(), "C"])
    print(summ.to_string(index=False), f"\nchosen C = {best_C}")

    pipe = FeaturePipeline.fit(pool, FEATURES, seed=SEED, n_components=PCA_COMPONENTS)
    model = clf(best_C).fit(pipe.transform(pool), y)
    raw = model.decision_function(pipe.transform(test))
    cal = PlattCalibrator.fit(oof[best_C], y)

    out = HERE / "predictions"
    out.mkdir(exist_ok=True)
    pd.DataFrame({"candidate_id": test["candidate_id"], "label": test["label"].astype(int), "y_score": raw,
                  "y_proba_calibrated": cal.predict(raw)}).to_parquet(out / "logreg_md.parquet", index=False)
    (HERE / "results").mkdir(exist_ok=True)
    summ.assign(chosen=summ["C"] == best_C).to_csv(HERE / "results" / "logreg_cv.csv", index=False)
    print(f"test AUROC {roc_auc_score(test['label'], raw):.4f}")


if __name__ == "__main__":
    main()
