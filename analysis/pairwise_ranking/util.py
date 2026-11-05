"""Shared metric helper (no torch/xgboost: those two cannot share a process on this machine)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import per_drug_stats, pooled_auc  # noqa: E402


def val_within_auc(score, y, drug) -> float:
    """Pooled pair-weighted within-drug AUC (nan if no mixed drugs)."""
    df = pd.DataFrame({"drug": drug, "label": y, "s": score})
    st = per_drug_stats(df, ["s"])
    return pooled_auc(st, "s") if len(st) else float("nan")
