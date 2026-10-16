"""Additive vs interactive model pairs over identical molecule / disease blocks.

Blocks (fit on the training rows only): molecule = PCA-K of ECFP4+MACCS,
disease = TruncatedSVD-K of the ICD-hierarchy multi-hot (same construction as
the `abl_md` run). Every model sees the same X = [mol | dis].

  xgb_add  XGB with interaction_constraints=[mol, dis]: trees never mix the two
           blocks, so the margin is exactly f(mol) + g(dis).
  xgb_int  identical XGB, unconstrained.
  xgb_dis / xgb_mol   single-block controls.
  lr_add   logistic regression on [mol, dis] (additive in the logit).
  lr_int   same + all pairwise mol_i x dis_j cross-features (bilinear).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from dsm.encoders import MultiHot  # noqa: E402
from dsm.icd_hierarchy import icd_ancestor_tokens  # noqa: E402
from dsm.model import build_model  # noqa: E402
from dsm.models.sklearn_adapter import MoleculeFP  # noqa: E402

K_XGB = 50     # block width for the tree models (as in abl_md)
K_LR = 20      # block width for the logistic pair (20x20 = 400 cross terms)

XGB_MODELS = ("xgb_add", "xgb_int", "xgb_dis", "xgb_mol")
LR_MODELS = ("lr_add", "lr_int")
ALL_MODELS = XGB_MODELS + LR_MODELS


def molecule_matrix(df: pd.DataFrame) -> np.ndarray:
    return MoleculeFP().transform(df)


def fit_blocks(train_df, test_df, mol_train, mol_test, k: int, seed: int):
    """-> (Mtr, Dtr, Mte, Dte): molecule PCA-k and disease SVD-k blocks fit on train."""
    from sklearn.decomposition import PCA, TruncatedSVD

    enc = MultiHot("icd_codes", prefix="icd", top_k=None, token_fn=icd_ancestor_tokens)
    enc.fit(train_df)
    Dtr_raw, Dte_raw = enc.transform(train_df), enc.transform(test_df)
    pca = PCA(n_components=k, random_state=seed).fit(mol_train)
    svd = TruncatedSVD(n_components=k, random_state=seed).fit(Dtr_raw)
    return (pca.transform(mol_train), svd.transform(Dtr_raw),
            pca.transform(mol_test), svd.transform(Dte_raw))


def _inner_split(drugs: np.ndarray, seed: int, frac: float = 0.1):
    """Drug-grouped inner-val split for early stopping (no drug leaks across it)."""
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    return next(gss.split(np.zeros(len(drugs)), groups=drugs))


def _fit_xgb(X, y, drugs, cols, constraints, seed, n_estimators):
    inner, val = _inner_split(drugs, seed)
    n_pos = int(y[inner].sum())
    spw = (len(inner) - n_pos) / max(n_pos, 1)
    kw = dict(scale_pos_weight=spw, random_state=seed, n_estimators=n_estimators)
    if constraints is not None:
        kw["interaction_constraints"] = str(constraints)  # string form: index-based
    clf = build_model("xgb", **kw)
    clf.fit(X[inner][:, cols], y[inner], X_val=X[val][:, cols], y_val=y[val])
    return clf


def _lr_features(Mtr, Dtr, Mte, Dte, interact: bool):
    from sklearn.preprocessing import StandardScaler
    sm, sd = StandardScaler().fit(Mtr), StandardScaler().fit(Dtr)

    def f(M, D):
        M, D = sm.transform(M), sd.transform(D)
        parts = [M, D]
        if interact:
            parts.append((M[:, :, None] * D[:, None, :]).reshape(len(M), -1))
        return np.hstack(parts)

    return f(Mtr, Dtr), f(Mte, Dte)


def fit_predict(train_df, test_df, mol_train, mol_test, *, seed: int = 0,
                n_estimators: int = 1000, keep_models: bool = False) -> dict:
    """Train every model on train_df and score test_df. -> {model: scores}
    (+ '_xgb_add_model' / blocks when keep_models, for the additivity check)."""
    y = train_df["label"].to_numpy(dtype=int)
    drugs = train_df["drug"].to_numpy()
    out: dict = {}

    Mtr, Dtr, Mte, Dte = fit_blocks(train_df, test_df, mol_train, mol_test, K_XGB, seed)
    X, Xte = np.hstack([Mtr, Dtr]), np.hstack([Mte, Dte])
    mcols, dcols = list(range(K_XGB)), list(range(K_XGB, 2 * K_XGB))
    spec = {"xgb_add": (mcols + dcols, [mcols, dcols]),
            "xgb_int": (mcols + dcols, None),
            "xgb_dis": (dcols, None),
            "xgb_mol": (mcols, None)}
    for name, (cols, cons) in spec.items():
        clf = _fit_xgb(X, y, drugs, cols, cons, seed, n_estimators)
        out[name] = clf.predict_proba(Xte[:, cols])[:, 1]
        if keep_models and name == "xgb_add":
            out["_xgb_add"] = (clf, Mte, Dte)

    Mtr, Dtr, Mte, Dte = fit_blocks(train_df, test_df, mol_train, mol_test, K_LR, seed)
    from sklearn.linear_model import LogisticRegression
    for name, inter in (("lr_add", False), ("lr_int", True)):
        A, B = _lr_features(Mtr, Dtr, Mte, Dte, inter)
        lr = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced")
        lr.fit(A, y)
        out[name] = lr.predict_proba(B)[:, 1]
    return out


def additivity_check(clf, Mte, Dte, n_mol: int = 200, seed: int = 0) -> float:
    """Max over drug-pairs of |[m(a,d1)-m(a,d2)] - [m(b,d1)-m(b,d2)]| in XGB margin
    space; ~0 iff the constrained model is exactly additive."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Mte), size=min(n_mol, len(Mte)), replace=False)
    d1, d2 = Dte[idx[0]], Dte[idx[1]]
    booster = clf._clf

    def margin(M, d):
        return booster.predict(np.hstack([M, np.tile(d, (len(M), 1))]), output_margin=True)

    diff = margin(Mte[idx], d1) - margin(Mte[idx], d2)
    return float(np.abs(diff - diff[0]).max())
