"""Base-classifier scores for reranker training, built without validation leakage.

Per seed: (1) hold out 15% of training DRUGS as validation before any model is
fit; (2) 5-fold drug-grouped out-of-fold scores for the remaining ("reranker-train")
drugs, each fold refit on the other folds only; (3) one more model on all
reranker-train drugs scores the validation drugs. Recipe = dsm.model.XGBClassifierModel
(the abl_md classifier): scale_pos_weight = n_neg/n_pos, early stopping on a
drug-grouped 10% inner slice. Scores are raw probabilities (abl_md's y_proba is raw too).

Features = runs/abl_md/model.joblib pipeline output: cols 0-49 molecule PCA,
50-99 disease SVD. Cached to cache/ (features.npz, oof_s<seed>.npz).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
sys.path.insert(0, str(HERE.parents[1]))          # analysis/ -> common.py
sys.path.insert(0, str(HERE.parents[2]))          # repo root -> dsm
from common import DATASET, RUNS  # noqa: E402

VAL_FRAC = 0.15
N_FOLDS = 5
INNER_VAL = 0.10
EPS = 1e-6


def drug_of(ids) -> np.ndarray:
    return pd.Series(ids).astype(str).str.split("__").str[0].to_numpy()


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def load_data(rebuild: bool = False) -> dict:
    """Train (train+valid) and test rows: example_id, drug, label, phase, 100-d pipeline features."""
    f = CACHE / "features.npz"
    if f.exists() and not rebuild:
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}
    import joblib
    df = pd.read_parquet(DATASET)
    tr = df[df["split"].isin(["train", "valid"])].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    pipe = joblib.load(RUNS / "abl_md" / "model.joblib")["pipeline"]
    out = {}
    for k, d in (("train", tr), ("test", te)):
        out[f"X_{k}"] = np.asarray(pipe.transform(d), dtype=np.float32)
        out[f"id_{k}"] = d["example_id"].astype(str).to_numpy()
        out[f"drug_{k}"] = drug_of(d["example_id"])
        out[f"y_{k}"] = d["label"].to_numpy(dtype=int)
        out[f"phase_{k}"] = d["phase"].astype(str).to_numpy()
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(f, **out)
    return out


def _fit_base(X, y, drug, seed):
    """Fit the abl_md XGB recipe on (X, y); early-stop on a drug-grouped inner slice."""
    from sklearn.model_selection import GroupShuffleSplit
    from dsm.model import XGBClassifierModel
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=INNER_VAL, random_state=seed)
                  .split(X, y, groups=drug))
    spw = float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
    m = XGBClassifierModel(scale_pos_weight=spw, random_state=seed)
    m.fit(X[tr], y[tr].astype(np.float32), X_val=X[va], y_val=y[va].astype(np.float32))
    return lambda Xq: m.predict_proba(Xq)[:, 1]


def build_seed(data: dict, seed: int, n_folds: int = N_FOLDS, rebuild: bool = False) -> dict:
    """-> dict(rt_idx, val_idx, oof_rt (logit), base_val (logit)). Indices are into the train arrays."""
    f = CACHE / f"oof_s{seed}_k{n_folds}.npz"
    if f.exists() and not rebuild:
        z = np.load(f)
        return {k: z[k] for k in z.files}
    X, y, drug = data["X_train"], data["y_train"], data["drug_train"]
    rng = np.random.default_rng(seed)
    drugs = rng.permutation(np.unique(drug))
    n_val = int(round(VAL_FRAC * len(drugs)))
    val_drugs, rt_drugs = set(drugs[:n_val]), drugs[n_val:]
    val_idx = np.flatnonzero(np.isin(drug, list(val_drugs)))
    rt_idx = np.flatnonzero(~np.isin(drug, list(val_drugs)))
    fold_of = {d: i % n_folds for i, d in enumerate(rt_drugs)}   # rt_drugs already shuffled
    fold = np.array([fold_of[d] for d in drug[rt_idx]])

    oof = np.full(len(rt_idx), np.nan)
    for k in range(n_folds):
        fit, hold = rt_idx[fold != k], rt_idx[fold == k]
        assert not (set(drug[fit]) & set(drug[hold])), "OOF fold shares a drug"
        assert not (set(drug[fit]) & val_drugs) and not (set(drug[hold]) & val_drugs), \
            "validation drug leaked into an OOF fit"
        predict = _fit_base(X[fit], y[fit], drug[fit], seed * 100 + k)
        oof[fold == k] = logit(predict(X[hold]))
    assert not np.isnan(oof).any()

    assert not (set(drug[rt_idx]) & val_drugs)
    predict = _fit_base(X[rt_idx], y[rt_idx], drug[rt_idx], seed * 100 + n_folds)
    base_val = logit(predict(X[val_idx]))                        # val drugs never in this fit
    out = dict(rt_idx=rt_idx, val_idx=val_idx, oof_rt=oof, base_val=base_val)
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(f, **out)
    return out
