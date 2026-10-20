"""Feature blocks for the bilinear interaction test — the production abl_md inputs.

Mirrors dsm.models.sklearn_adapter.fit_encoders_clf exactly (seed 0): stratified
10% inner-val carved from train+valid, encoders fit on the inner-train slice,
molecule (ECFP4+MACCS) -> PCA-50, disease (ICD-ancestor multi-hot) ->
TruncatedSVD-50. When runs/abl_md/model.joblib exists its fitted pipeline is
used directly (exact reuse); otherwise the blocks are refit with the same rule
(molecule identical; disease SVD agrees to |r| > 0.9999 per component —
randomized-SVD numerics). Each block is then standardized (fit on inner-train).

Cached to cache/features.npz: fingerprinting ~14k rows is the slow step.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import DATASET, REPO, RUNS  # noqa: E402

sys.path.insert(0, str(REPO))
from dsm.encoders import MultiHot  # noqa: E402
from dsm.models.sklearn_adapter import _make_encoders  # noqa: E402
from dsm.stratify import seen_lookup  # noqa: E402

CACHE = HERE / "cache" / "features.npz"
K = 50
SEED = 0              # feature pipeline + inner split seed; matches the abl_* runs
INNER_VAL = 0.1
GROUPS = ("molecule", "disease")


def _blocks(train_df, inner_df, frames):
    """Fit encoders + per-group reducer on inner_df (production rule) -> per-frame (Xd, Xs)."""
    from sklearn.decomposition import PCA, TruncatedSVD

    encs = _make_encoders(list(GROUPS), train_df)
    out = {k: [] for k in frames}
    for e in encs:
        e.fit(inner_df)
        mat = e.transform(inner_df)
        n_comp = min(K, mat.shape[1] - 1)
        is_disease = isinstance(e, MultiHot) and e.column == "icd_codes"
        red = (TruncatedSVD(n_components=n_comp, random_state=SEED) if is_disease
               else PCA(n_components=n_comp, random_state=SEED)).fit(mat)
        for k, f in frames.items():
            out[k].append(red.transform(e.transform(f)).astype(np.float32))
    return out


def build() -> dict:
    """-> dict of arrays: Xd/Xs for inner/val/test, y_*, test example_id/drug/seen."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    df = pd.read_parquet(DATASET)
    train_df = df[df["split"].isin(["train", "valid"])].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    y = train_df["label"].to_numpy(dtype=int)
    inner_idx, val_idx = train_test_split(np.arange(len(train_df)), test_size=INNER_VAL,
                                          stratify=y, random_state=SEED)
    frames = {"inner": train_df.iloc[inner_idx].reset_index(drop=True),
              "val": train_df.iloc[val_idx].reset_index(drop=True),
              "test": test_df}
    saved = RUNS / "abl_md" / "model.joblib"
    if saved.exists():
        import joblib
        pipe = joblib.load(saved)["pipeline"]
        blocks = {k: [b[:, :K], b[:, K:]] for k, b in
                  ((k, pipe.transform(f)) for k, f in frames.items())}
        source = str(saved.relative_to(REPO))
    else:
        blocks = _blocks(train_df, frames["inner"], frames)
        source = "refit"

    out: dict = {}
    for b, name in enumerate(("d", "s")):  # d = drug/molecule, s = disease
        sc = StandardScaler().fit(blocks["inner"][b])
        for k in frames:
            out[f"X{name}_{k}"] = sc.transform(blocks[k][b]).astype(np.float32)
            out[f"raw{name}_{k}"] = blocks[k][b]
    for k, f in frames.items():
        out[f"y_{k}"] = f["label"].to_numpy(dtype=int)
    ids = test_df["example_id"].astype(str)
    lookup = seen_lookup(df, "dsm")
    out["example_id"] = ids.to_numpy()
    out["drug"] = ids.str.split("__").str[0].to_numpy()
    out["seen"] = ids.map(lookup).to_numpy(dtype=bool)
    out["feature_source"] = np.array(source)
    return out


def check_alignment(data: dict) -> None:
    """Assert test rows are the 2,637 rows of runs/abl_md, in the same order."""
    preds = RUNS / "abl_md" / "predictions.parquet"
    if preds.exists():
        ref = pd.read_parquet(preds)["example_id"].astype(str).to_numpy()
        assert (ref == data["example_id"]).all(), "test rows not aligned with runs/abl_md"


def load(rebuild: bool = False) -> dict:
    if CACHE.exists() and not rebuild:
        z = np.load(CACHE, allow_pickle=True)
        return {k: z[k] for k in z.files}
    data = build()
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, **data)
    return data
