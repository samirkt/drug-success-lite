"""The model adapter: canonical example parquet in -> canonical predictions parquet out.

Builds the requested feature groups from whatever the canonical frame carries:
  - molecule : ECFP4(2048)+MACCS(167) from the canonical `smiles` column (rdkit).
  - disease  : multi-hot over the canonical `icd_codes`, expanded through the
               ICD-10-CM hierarchy.
  - admet / target / pathway / target_genes : the rich composite groups
               (`features.py`), read off the passthrough columns.

Trains on split == "train" (carving its own stratified inner-val for xgb early
stopping), predicts on split == "test", writes
`runs/<exp>/predictions.parquet` with columns example_id, label, phase, y_proba.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .encoders import MultiHot
from .evaluate import metrics
from .features import CompositeGroup, build_group
from .icd_hierarchy import icd_ancestor_tokens
from .model import build_model

logger = logging.getLogger(__name__)

ECFP_BITS = 2048
MACCS_BITS = 167


class MoleculeFP:
    """ECFP4(2048)+MACCS(167) over a row's canonical `smiles` list (bit-union for
    multi-drug rows). Deterministic — `fit` is a no-op."""

    name = "molecule"

    def fit(self, df: pd.DataFrame, y=None) -> None:  # noqa: D401 - deterministic
        return None

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem, MACCSkeys

        RDLogger.DisableLog("rdApp.*")
        out = np.zeros((len(df), ECFP_BITS + MACCS_BITS), dtype=np.float32)
        for i, smiles in enumerate(df["smiles"].values):
            ecfp = np.zeros(ECFP_BITS, dtype=np.float32)
            maccs = np.zeros(MACCS_BITS, dtype=np.float32)
            for smi in (smiles if smiles is not None else []):
                m = Chem.MolFromSmiles(str(smi))
                if m is None:
                    continue
                ecfp = np.maximum(ecfp, np.array(
                    AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=ECFP_BITS), dtype=np.float32))
                maccs = np.maximum(maccs, np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.float32))
            out[i, :ECFP_BITS] = ecfp
            out[i, ECFP_BITS:] = maccs
        return out

    def feature_names(self) -> list[str]:
        return [f"ecfp4_{i}" for i in range(ECFP_BITS)] + [f"maccs_{i}" for i in range(MACCS_BITS)]


def _make_encoders(features: list[str], df: pd.DataFrame) -> list:
    """Map requested feature names to encoders, dispatching on available columns."""
    encs = []
    for name in features:
        n = name.lower()
        if n in ("molecule", "mol"):
            encs.append(MoleculeFP())
        elif n in ("disease", "icd"):
            # Multi-hot over each ICD code AND its ICD-10-CM hierarchy ancestors (category / block /
            # chapter) — no top-K cap (every train token kept; no "other"-bucketing), so distinct
            # diseases stay distinct while sharing signal up the hierarchy. The high-dim sparse block
            # is compressed by TruncatedSVD downstream (see fit_encoders_clf).
            encs.append(MultiHot("icd_codes", prefix="icd", top_k=None, token_fn=icd_ancestor_tokens))
        elif n in ("admet", "target", "pathway", "target_genes"):
            if not build_group(n).is_available(df):
                raise ValueError(
                    f"feature group {n!r} needs rich columns absent from this dataset"
                )
            encs.append(build_group(n))
        else:
            raise ValueError(f"unknown feature {name!r}")
    return encs


class FeaturePipeline:
    """Encoders (+ optional per-group PCA) -> feature matrix."""

    def __init__(self, encoders, pcas=None):
        self.encoders = encoders
        self.pcas = pcas  # list aligned to encoders, or None for raw (full-dimensional) features

    def transform(self, df) -> np.ndarray:
        blocks = []
        for i, e in enumerate(self.encoders):
            b = e.transform(df)
            if self.pcas is not None:
                b = self.pcas[i].transform(b)
            blocks.append(b)
        blocks = [b for b in blocks if b.shape[1] > 0]
        if not blocks:
            raise ValueError("no feature group produced any columns")
        return np.hstack(blocks).astype(np.float32)


def _takes_y(encoder) -> bool:
    """CompositeGroup.fit accepts (df, y); leaf encoders accept (df)."""
    return isinstance(encoder, CompositeGroup)


def fit_encoders_clf(train_df, features, *, model: str = "xgb", seed: int = 0,
                     inner_val_size: float = 0.1, pca: int | None = None):
    """Fit a feature pipeline + classifier on a train frame.

    Carves a stratified inner-val for early stopping; fits encoders (and, when `pca` is set, a
    per-group PCA-<pca> bottleneck) on the inner-train slice only.
    """
    from sklearn.model_selection import train_test_split

    y_train = train_df["label"].to_numpy(dtype=int)
    inner_idx, val_idx = train_test_split(
        np.arange(len(train_df)), test_size=inner_val_size,
        stratify=y_train, random_state=seed,
    )
    inner_df = train_df.iloc[inner_idx].reset_index(drop=True)
    val_df = train_df.iloc[val_idx].reset_index(drop=True)
    y_inner, y_val = y_train[inner_idx], y_train[val_idx]

    encoders = _make_encoders(features, train_df)
    for e in encoders:
        e.fit(inner_df, y_inner) if _takes_y(e) else e.fit(inner_df)

    pcas = None
    if pca:
        from sklearn.decomposition import PCA, TruncatedSVD
        pcas = []
        for e in encoders:
            mat = e.transform(inner_df)
            n_comp = min(pca, mat.shape[1] - 1)
            # disease is a high-dim sparse multi-hot -> TruncatedSVD (works on sparse, no centering);
            # dense groups (e.g. the molecule fingerprint) keep PCA.
            is_disease = isinstance(e, MultiHot) and e.column == "icd_codes"
            reducer = (TruncatedSVD(n_components=n_comp, random_state=seed) if is_disease
                       else PCA(n_components=n_comp, random_state=seed))
            reducer.fit(mat)
            pcas.append(reducer)
    pipeline = FeaturePipeline(encoders, pcas)

    X_inner = pipeline.transform(inner_df)
    X_val = pipeline.transform(val_df)
    logger.info("features %s -> X_inner=%s (pca=%s)", features, X_inner.shape, pca)

    n_pos = int(y_inner.sum())
    spw = (len(y_inner) - n_pos) / n_pos if n_pos else 1.0
    clf = build_model(model, scale_pos_weight=spw, random_state=seed)
    clf.fit(X_inner, y_inner, X_val=X_val, y_val=y_val)
    return pipeline, clf


def run(*, dataset_path: Path, features: list[str], out_path: Path,
        model: str = "xgb", seed: int = 0, inner_val_size: float = 0.1,
        pca: int | None = None) -> Path:
    df = pd.read_parquet(dataset_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    y_test = test_df["label"].to_numpy(dtype=int)

    pipeline, clf = fit_encoders_clf(
        train_df, features, model=model, seed=seed, inner_val_size=inner_val_size, pca=pca)
    y_proba = clf.predict_proba(pipeline.transform(test_df))[:, 1]

    preds = pd.DataFrame({
        "example_id": test_df["example_id"].astype(str).values,
        "label": y_test.astype(np.int8),
        "phase": test_df["phase"].astype(str).values,
        "y_proba": y_proba.astype(float),
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out_path, index=False)
    m = metrics(y_test, y_proba)
    logger.info("%s on %s: ROC-AUC=%.4f PR-AUC=%.4f F1=%.4f -> %s",
                model, dataset_path.stem, m["roc_auc"], m["pr_auc"], m["f1"], out_path)
    return out_path
