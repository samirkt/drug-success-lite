"""ICD-10 -> ClinVec ICD-10-CM lookup (exact match after normalization; no parent/sibling fallback)."""
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).parent / "cache"
DATASET = Path(__file__).resolve().parents[2] / "data" / "datasets" / "ours_di.parquet"


def norm(code) -> str:
    """'e74.02 ' -> 'E7402' (uppercase, strip whitespace and dots) — applied to both sides."""
    return str(code).strip().upper().replace(".", "")


def load_clinvec() -> tuple[dict[str, int], np.ndarray]:
    """normalized ClinVec ICD-10-CM code -> row in the embedding matrix, and the matrix."""
    emb = pd.read_csv(CACHE / "ClinVec_icd10cm.csv", index_col=0)
    nodes = pd.read_csv(CACHE / "ClinGraph_nodes.csv", sep="\t")
    nodes = nodes[nodes["ntype"] == "ICD10CM"].set_index("node_index")
    codes = nodes.loc[emb.index, "node_id"].str.replace(":icd10cm", "", regex=False)
    index = {norm(c): i for i, c in enumerate(codes)}
    assert len(index) == len(codes), "normalization collapsed distinct ClinVec codes"
    return index, emb.to_numpy(dtype=np.float32)


def pooled(df: pd.DataFrame, index: dict[str, int], emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the ClinVec vectors of each row's exactly-matched codes.
    Returns (n, dim) matrix (zeros where nothing matched) and a boolean `covered` mask."""
    out = np.zeros((len(df), emb.shape[1]), dtype=np.float32)
    covered = np.zeros(len(df), dtype=bool)
    for i, codes in enumerate(df["icd_codes"]):
        rows = sorted({index[norm(c)] for c in codes if norm(c) in index})
        if rows:
            out[i] = emb[rows].mean(axis=0)
            covered[i] = True
    return out, covered
