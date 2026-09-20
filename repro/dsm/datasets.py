"""The single dataset materializer — the one place every modeling decision is made.

`materialize(spec)` writes `data/datasets/<name>.parquet` in the **canonical
example schema** the model adapter consumes:

    example_id : str        candidate_id
    label      : int8       0/1 — decided HERE, once, never re-derived downstream
    phase      : str        normalized vocabulary (P1/P2/P3/P4/P1P2/P2P3/EarlyP1/other)
    smiles     : list[str]  molecule input (the adapter fingerprints it)
    icd_codes  : list[str]  FLAT ICD-10 list
    split      : str        train | test  (temporal, on `earliest_start_date`)
    + passthrough           the admet/target/pathway columns the feature groups read

Label policy, temporal split, row filtering and phase normalization all happen
HERE. Nothing downstream re-labels, re-splits, re-filters, or re-normalizes.
"""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import CANDIDATE_DETAIL, DATASETS_DIR, LabelConfig

logger = logging.getLogger(__name__)

CANONICAL_CORE = ["example_id", "label", "phase", "smiles", "icd_codes", "split"]


# --------------------------------------------------------------------------- #
# Dataset spec
# --------------------------------------------------------------------------- #
@dataclass
class DatasetSpec:
    """Declarative description of one materializable dataset."""

    name: str
    time_split_year: int = 2019
    label: LabelConfig = field(default_factory=LabelConfig)

    def path(self) -> Path:
        return DATASETS_DIR / f"{self.name}.parquet"


# --------------------------------------------------------------------------- #
# Normalizers
# --------------------------------------------------------------------------- #
_PHASE_MAP = {
    "phase 1": "P1", "phase 2": "P2", "phase 3": "P3", "phase 4": "P4",
    "phase 1/phase 2": "P1P2", "phase 2/phase 3": "P2P3",
    "early phase 1": "EarlyP1",
}


def normalize_phase(raw) -> str:
    """One phase vocabulary. Unknown / N/A -> 'other'."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return "other"
    s = str(raw).strip().lower()
    if not s:
        return "other"
    return _PHASE_MAP.get(s, "other")


def _flat_icd(cell) -> list[str]:
    """Coerce any ICD cell (array / flat list-repr) into a clean FLAT list[str]."""
    if cell is None:
        return []
    if isinstance(cell, (list, tuple, np.ndarray)):
        items = list(cell)
    else:
        s = str(cell).strip()
        if not s:
            return []
        try:
            items = [ast.literal_eval(s)]
        except (ValueError, SyntaxError):
            return [s]

    out: list[str] = []

    def rec(x):
        if isinstance(x, str):
            xs = x.strip()
            if xs.startswith("[") and xs.endswith("]"):
                try:
                    rec(ast.literal_eval(xs))
                    return
                except (ValueError, SyntaxError):
                    pass
            if xs:
                out.append(xs)
        elif isinstance(x, (list, tuple, np.ndarray)):
            for e in x:
                rec(e)

    rec(items)
    # dedup preserving order
    seen, uniq = set(), []
    for c in out:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def _smiles_list(cell) -> list[str]:
    """Coerce a SMILES cell (single string or list-repr / array) into list[str]."""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return []
    if isinstance(cell, (list, tuple, np.ndarray)):
        return [str(x) for x in cell if x is not None and str(x).strip()]
    s = str(cell).strip()
    if not s:
        return []
    if s.startswith("[") and s.endswith("]"):
        try:
            v = ast.literal_eval(s)
            if isinstance(v, (list, tuple)):
                return [str(x) for x in v if x is not None and str(x).strip()]
        except (ValueError, SyntaxError):
            pass
    return [s]


# --------------------------------------------------------------------------- #
# Label
# --------------------------------------------------------------------------- #
def load_candidate_detail(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "candidate_id" not in df.columns:
        raise ValueError(f"{path} has no candidate_id column")
    return df


def binary_label_with_ongoing(df: pd.DataFrame, label: LabelConfig) -> pd.Series:
    """Float label Series (1.0 / 0.0 / nan) over ``df`` rows; nan = drop.

    Maps positive/negative outcomes, then applies ``label.ongoing_policy`` to the
    Ongoing rows ("drop" leaves them nan; "fail" labels them 0.0).
    """
    outcome = df["outcome"].astype("string")
    y = pd.Series(np.nan, index=df.index)
    y[outcome.isin(set(label.positive))] = 1.0
    y[outcome.isin(set(label.negative))] = 0.0

    ongoing = outcome.eq(label.ongoing_label)
    policy = (label.ongoing_policy or "drop").lower()
    if policy == "drop":
        pass  # ongoing stays nan -> dropped
    elif policy == "fail":
        y[ongoing] = 0.0
    else:
        raise ValueError(f"unknown ongoing_policy={policy!r} (expected drop|fail)")
    return y


def apply_label(df: pd.DataFrame, label: LabelConfig) -> pd.DataFrame:
    """Filter rows by `outcome` and attach a binary `y` column.

    Hard exclusions (`exclude_outcomes` other than the Ongoing marker) are always
    dropped. Ongoing programs are governed by `label.ongoing_policy`. Rows that end
    up unlabeled (nan) are dropped.
    """
    if "outcome" not in df.columns:
        raise ValueError("candidate_detail has no `outcome` column")

    n_before = len(df)
    hard_exclude = set(label.exclude_outcomes) - {label.ongoing_label}
    df = df[~df["outcome"].isin(hard_exclude)].copy()

    y = binary_label_with_ongoing(df, label)
    keep = y.notna()
    df = df.loc[keep].copy()
    df["y"] = y.loc[keep].astype(np.int8)

    n_pos = int(df["y"].sum())
    logger.info(
        "label: ongoing_policy=%s; filtered %d -> %d rows; positive=%d (%.1f%%) negative=%d",
        label.ongoing_policy, n_before, len(df), n_pos,
        100.0 * n_pos / max(len(df), 1), len(df) - n_pos,
    )
    return df


# --------------------------------------------------------------------------- #
# Temporal split
# --------------------------------------------------------------------------- #
def _year_of(v) -> Optional[int]:
    """Extract year from a date / datetime / pd.Timestamp / None."""
    if v is None:
        return None
    if hasattr(v, "year"):
        return int(v.year)
    return None


def temporal_split(df: pd.DataFrame, *, column: str, year: int) -> tuple[np.ndarray, np.ndarray]:
    """(train_idx, test_idx): train year <= `year` < test. Rows with no year are dropped."""
    if column not in df.columns:
        raise ValueError(f"time_split_column={column!r} not in DataFrame")
    y = df["y"].values
    years = df[column].apply(_year_of).values
    train_idx = np.flatnonzero([yr is not None and yr <= year for yr in years])
    test_idx = np.flatnonzero([yr is not None and yr > year for yr in years])
    train_y, test_y = y[train_idx], y[test_idx]
    logger.info(
        "split: temporal on %s; cutoff=%d; train=%d (pos=%d, %.1f%%) test=%d (pos=%d, %.1f%%) "
        "skipped_no_year=%d",
        column, year, len(train_idx), int(train_y.sum()),
        100.0 * train_y.mean() if len(train_y) else 0.0,
        len(test_idx), int(test_y.sum()),
        100.0 * test_y.mean() if len(test_y) else 0.0,
        len(df) - len(train_idx) - len(test_idx),
    )
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError(
            f"temporal split with cutoff={year} produced empty train ({len(train_idx)}) or "
            f"test ({len(test_idx)}) — check the year distribution of {column}"
        )
    return train_idx, test_idx


# --------------------------------------------------------------------------- #
# Materialize
# --------------------------------------------------------------------------- #
def _row_filter(smiles: pd.Series, icd: pd.Series) -> tuple[pd.Series, int, int]:
    """Keep rows with a non-empty SMILES list AND a non-empty ICD list."""
    has_smiles = smiles.map(len) > 0
    has_icd = icd.map(len) > 0
    return has_smiles & has_icd, int((~has_smiles).sum()), int((has_smiles & ~has_icd).sum())


def _from_candidate_detail(spec: DatasetSpec) -> pd.DataFrame:
    """candidate_detail.parquet -> canonical schema (+ rich passthrough)."""
    src = load_candidate_detail(CANDIDATE_DETAIL)
    src = apply_label(src, spec.label).reset_index(drop=True)
    id_col, phase_col, time_col = "candidate_id", "highest_phase", "earliest_start_date"

    smiles_col = "smiles_canonical" if "smiles_canonical" in src.columns else "smiles"
    smiles = src[smiles_col].map(_smiles_list)
    icd = src.get("icd10_codes", pd.Series([None] * len(src))).map(_flat_icd)

    keep, n_no_smi, n_no_icd = _row_filter(smiles, icd)
    src = src.loc[keep].reset_index(drop=True)
    smiles = smiles.loc[keep].reset_index(drop=True)
    icd = icd.loc[keep].reset_index(drop=True)

    train_idx, test_idx = temporal_split(src, column=time_col, year=spec.time_split_year)
    split = np.array(["__drop__"] * len(src), dtype=object)
    split[train_idx] = "train"
    split[test_idx] = "test"

    out = pd.DataFrame({
        "example_id": src[id_col].astype(str),
        "label": src["y"].astype(np.int8),
        "phase": src[phase_col].map(normalize_phase) if phase_col in src.columns else "other",
        "smiles": smiles,
        "icd_codes": icd,
        "split": split,
    })
    # rich passthrough (everything the feature groups read)
    passthrough = [c for c in src.columns if c not in out.columns]
    out = pd.concat([out, src[passthrough].reset_index(drop=True)], axis=1)

    out = out[out["split"] != "__drop__"].reset_index(drop=True)
    logger.info(
        "%s: dropped no_smiles=%d no_icd=%d; kept %d rows",
        spec.name, n_no_smi, n_no_icd, len(out),
    )
    return out


def _validate(df: pd.DataFrame, spec: DatasetSpec) -> None:
    missing = [c for c in CANONICAL_CORE if c not in df.columns]
    if missing:
        raise ValueError(f"{spec.name}: canonical columns missing {missing}")
    if not df["split"].isin({"train", "test"}).all():
        bad = set(df["split"].unique()) - {"train", "test"}
        raise ValueError(f"{spec.name}: bad split values {bad}")
    if df["example_id"].duplicated().any():
        n = int(df["example_id"].duplicated().sum())
        logger.warning("%s: %d duplicate example_id values", spec.name, n)
    if df.empty:
        raise ValueError(f"{spec.name}: materialized 0 rows")


def materialize(spec: DatasetSpec, *, force: bool = False) -> Path:
    """Build (or reuse) the canonical example parquet for `spec`."""
    out = spec.path()
    if out.exists() and not force:
        logger.info("dataset %s already materialized -> %s", spec.name, out)
        return out
    out.parent.mkdir(parents=True, exist_ok=True)

    df = _from_candidate_detail(spec)
    _validate(df, spec)
    df.to_parquet(out, index=False)
    logger.info(
        "materialized %s: %d rows (train=%d test=%d) -> %s",
        spec.name, len(df),
        int((df.split == "train").sum()), int((df.split == "test").sum()), out,
    )
    return out
