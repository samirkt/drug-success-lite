"""Paths and the label policy — the only configuration this pipeline needs.

Every other modeling decision (split, row filter, phase vocabulary) is made once
in `datasets.py`; every feature decision is made once in `features.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"

# The one immutable input: the labeled drug-indication table from the upstream
# adjudication repo, trimmed to the columns the encoders actually read.
CANDIDATE_DETAIL = DATA_ROOT / "candidate_detail.parquet"

# Materialized canonical example parquets, and per-experiment outputs.
DATASETS_DIR = DATA_ROOT / "datasets"
RUNS_DIR = PROJECT_ROOT / "runs"

# The five top-level composite feature groups (see `features.py`).
ALL_FEATURE_GROUPS: tuple[str, ...] = (
    "molecule",
    "disease",
    "admet",
    "target",
    "pathway",
)


@dataclass
class LabelConfig:
    """Binary label derived from `candidate_detail.outcome`.

    positive = {Approved, Commercialized}, negative = the three failure phases.
    Rows with outcome in `exclude_outcomes` are dropped.

    `ongoing_policy` governs right-censored `Ongoing` programs:
      "drop" - exclude them (default; reproduces the historical cohort)
      "fail" - label negative (Manski lower bound on the approval rate)
    """

    positive: tuple[str, ...] = ("Approved", "Commercialized")
    negative: tuple[str, ...] = ("Failed Phase 1", "Failed Phase 2", "Failed Phase 3")
    exclude_outcomes: tuple[str, ...] = ("Unknown", "Ongoing")
    ongoing_policy: str = "drop"  # "drop" | "fail"
    ongoing_label: str = "Ongoing"
