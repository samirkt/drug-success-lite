"""Declarative registry: the dataset and the ablation experiments.

An experiment is one (features x PCA) cell on `ours_di`. To add one, add an entry
here — no new code. Run with `python -m dsm run <name>`.

Feature vocabulary: molecule, disease, admet, target, pathway, target_genes
  molecule     = ECFP4+MACCS from the canonical SMILES
  disease      = ICD-10 multi-hot expanded through the ICD-10-CM hierarchy
  admet        = DrugBank-approved-percentile ADMET columns
  target       = engineered OpenTargets target features (MoA / genetic / LOEUF / tractability)
  target_genes = raw drug->target UniProt multi-hot (alternate target representation)
  pathway      = Reactome pathway context
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .config import ALL_FEATURE_GROUPS
from .datasets import DatasetSpec

ALL_GROUPS = ALL_FEATURE_GROUPS


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
DATASETS: dict[str, DatasetSpec] = {
    "ours_di": DatasetSpec(name="ours_di", time_split_year=2019),
}


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    model: str                          # "xgb"
    features: tuple[str, ...]
    dataset: str = "ours_di"
    pca: Optional[int] = None           # PCA-<n> per feature group (bottleneck)


def _e(*args, **kwargs) -> ExperimentSpec:
    return ExperimentSpec(*args, **kwargs)


# PCA-50-per-group ablation family on ours_di. Every feature group is reduced to <=50-d so the
# whole family shares one representation; disease uses the ICD-hierarchy encoding.
# m=molecule d=disease t=target p=pathway a=admet (mdtpa = all 5 = FULL reference).
EXPERIMENTS: dict[str, ExperimentSpec] = {s.name: s for s in [
    # single-group:
    *[_e(f"abl_{g}", "xgb", (g,), pca=50) for g in ALL_GROUPS],
    # alternate target representation: raw drug->target UniProt multi-hot vs the engineered `target`.
    _e("abl_target_genes", "xgb", ("target_genes",), pca=50),
    # cumulative (build up from md):
    _e("abl_md", "xgb", ("molecule", "disease"), pca=50),
    _e("abl_mdt", "xgb", ("molecule", "disease", "target"), pca=50),
    _e("abl_mdp", "xgb", ("molecule", "disease", "pathway"), pca=50),
    _e("abl_mda", "xgb", ("molecule", "disease", "admet"), pca=50),
    _e("abl_mdtp", "xgb", ("molecule", "disease", "target", "pathway"), pca=50),
    _e("abl_mdtpa", "xgb", ("molecule", "disease", "target", "pathway", "admet"), pca=50),
]}
