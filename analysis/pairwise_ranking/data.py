"""Features and drug-grouped splits for the pairwise-ranking experiment.

Features are the production abl_md inputs: runs/abl_md/model.joblib["pipeline"]
maps (smiles, icd_codes) -> 100 raw features (molecule PCA-50 | disease SVD-50).
If the joblib is missing, the same blocks are refit on the new inner-train
(mirrors bilinear_interaction/data.py:_blocks).

Splits: train+valid rows are split by DRUG (GroupShuffleSplit, 15% of drugs ->
val), so early stopping sees unseen drugs and enough mixed-label drugs to rank.
Test = the 2,637 temporal-test rows, asserted aligned with runs/abl_md.
Caveat: the abl_md PCA/SVD were fit (unsupervised) on a different inner-train
that overlaps the new val rows.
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

CACHE = HERE / "cache" / "features.npz"
K = 50
SEED = 0
VAL_FRAC = 0.15


def _drug(ids: pd.Series) -> np.ndarray:
    return ids.astype(str).str.split("__").str[0].to_numpy()


def _refit_blocks(inner_df, frames):
    from sklearn.decomposition import PCA, TruncatedSVD
    from dsm.encoders import MultiHot
    from dsm.models.sklearn_adapter import _make_encoders

    encs = _make_encoders(["molecule", "disease"], inner_df)
    out = {k: [] for k in frames}
    for e in encs:
        e.fit(inner_df)
        mat = e.transform(inner_df)
        n = min(K, mat.shape[1] - 1)
        is_dis = isinstance(e, MultiHot) and e.column == "icd_codes"
        red = (TruncatedSVD(n_components=n, random_state=SEED) if is_dis
               else PCA(n_components=n, random_state=SEED)).fit(mat)
        for k, f in frames.items():
            out[k].append(red.transform(e.transform(f)).astype(np.float32))
    return {k: np.hstack(v) for k, v in out.items()}


def build() -> dict:
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.preprocessing import StandardScaler
    from dsm.stratify import seen_lookup

    df = pd.read_parquet(DATASET)
    train_df = df[df["split"].isin(["train", "valid"])].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    g = _drug(train_df["example_id"])
    inner_idx, val_idx = next(GroupShuffleSplit(
        n_splits=1, test_size=VAL_FRAC, random_state=SEED).split(train_df, groups=g))
    frames = {"inner": train_df.iloc[inner_idx].reset_index(drop=True),
              "val": train_df.iloc[val_idx].reset_index(drop=True),
              "test": test_df}

    saved = RUNS / "abl_md" / "model.joblib"
    if saved.exists():
        import joblib
        pipe = joblib.load(saved)["pipeline"]
        raw = {k: np.asarray(pipe.transform(f), dtype=np.float32) for k, f in frames.items()}
        source = str(saved.relative_to(REPO))
    else:
        raw = _refit_blocks(frames["inner"], frames)
        source = "refit"

    sc = StandardScaler().fit(raw["inner"])
    out: dict = {}
    for k, f in frames.items():
        out[f"X_{k}"] = raw[k]
        out[f"Xs_{k}"] = sc.transform(raw[k]).astype(np.float32)
        out[f"y_{k}"] = f["label"].to_numpy(dtype=int)
        out[f"drug_{k}"] = _drug(f["example_id"])
    ids = test_df["example_id"].astype(str)
    out["example_id"] = ids.to_numpy()
    out["phase"] = test_df["phase"].astype(str).to_numpy()
    out["seen"] = ids.map(seen_lookup(df, "dsm")).to_numpy(dtype=bool)
    out["feature_source"] = np.array(source)
    return out


def check_alignment(data: dict) -> None:
    ref = pd.read_parquet(RUNS / "abl_md" / "predictions.parquet")
    assert (ref["example_id"].astype(str).to_numpy() == data["example_id"]).all(), \
        "test rows not aligned with runs/abl_md"


def coverage(data: dict) -> pd.DataFrame:
    """Per split: drugs, mixed-label drugs, rows in mixed drugs, within-drug pairs."""
    rows = []
    for k in ("inner", "val", "test"):
        d = pd.DataFrame({"drug": data[f"drug_{k}"], "y": data[f"y_{k}"]})
        g = d.groupby("drug")["y"].agg(["size", "sum"])
        m = g[(g["sum"] > 0) & (g["sum"] < g["size"])]
        rows.append({"split": k, "rows": len(d), "drugs": len(g), "mixed_drugs": len(m),
                     "rows_in_mixed": int(m["size"].sum()),
                     "frac_rows_in_mixed": m["size"].sum() / len(d),
                     "pairs": int((m["sum"] * (m["size"] - m["sum"])).sum())})
    return pd.DataFrame(rows)


def load(rebuild: bool = False) -> dict:
    if CACHE.exists() and not rebuild:
        z = np.load(CACHE, allow_pickle=True)
        data = {k: z[k] for k in z.files}
    else:
        data = build()
        CACHE.parent.mkdir(exist_ok=True)
        np.savez_compressed(CACHE, **data)
    check_alignment(data)
    return data
