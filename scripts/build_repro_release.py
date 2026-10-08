#!/usr/bin/env python3
"""Build the publishable `repro/data/candidate_detail.parquet` from the full internal table.

    uv run python scripts/build_repro_release.py

What it does, and why:
  * keeps ALL rows, including `Ongoing`, so the attrition counts reported in the manuscript
    (55,350 source rows -> 14,134 modeled) reproduce from the released file;
  * replaces `smiles_canonical` (DrugBank-sourced structures) with `molecule_fp`, the packed
    2,215-bit ECFP4+MACCS fingerprint the models actually consume — a hashed, non-invertible
    representation, computed here with the SAME code the models use (`repro/src/features.py`);
  * replaces the DrugBank identifier embedded in `candidate_id` with an opaque per-drug key
    (`d00042__<indication slug>`), writing the key -> original map to
    `data/repro_drug_id_map.csv` in THIS repo (not shipped);
  * drops `drug_targets` (ChEMBL, CC BY-SA); it fed only the `target_genes` ablation, which
    appears in no reported table or figure;
  * restores the ClinicalTrials.gov-derived `trial_ids`, `drug_name_raw` and `indication`
    columns for interpretability;
  * carries no phase information: the study predicts final approval only, and phase columns
    invite questions it does not answer.

It asserts that the packed fingerprint round-trips to exactly the vector `MoleculeFP` computes
from SMILES, so every released model reproduces bit-for-bit on the released data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
REPRO = REPO / "repro"
SRC = REPO / "data" / "candidate_detail.parquet"
OUT = REPRO / "data" / "candidate_detail.parquet"
ID_MAP = REPO / "data" / "repro_drug_id_map.csv"

sys.path.insert(0, str(REPRO / "src"))
from features import build_group, fingerprint_from_smiles, pack_fingerprint, unpack_fingerprint  # noqa: E402
from encoders import AdmetPercentiles, MultiHot, Scalar, WeightedMap  # noqa: E402

CORE = ["candidate_id", "outcome", "earliest_start_date", "icd10_codes"]
PUBLIC_CONTEXT = ["trial_ids", "drug_name_raw", "indication"]      # ClinicalTrials.gov / AACT


def _feature_columns() -> list[str]:
    def cols_of(e):
        if isinstance(e, (MultiHot, WeightedMap)): return [e.column]
        if isinstance(e, Scalar): return list(e._columns)
        if isinstance(e, AdmetPercentiles): return list(e._all_candidate_cols)
        return []
    return [c for g in ("admet", "target", "pathway") for e in build_group(g)._encoders for c in cols_of(e)]


def main() -> None:
    src = pd.read_parquet(SRC)
    print(f"rows: {len(src)} (all outcomes kept; the label policy is applied downstream)")

    # --- molecule: SMILES -> packed fingerprint, computed with the models' own featurizer ---
    smiles = src["smiles_canonical"].map(lambda s: [str(s)] if isinstance(s, str) and s.strip() else [])
    fps = [pack_fingerprint(fingerprint_from_smiles(sl)) if sl else None for sl in smiles]
    # round-trip guarantee: what a model reads back must equal what SMILES would have produced
    for sl, buf in zip(smiles, fps):
        if sl:
            assert np.array_equal(unpack_fingerprint(buf), fingerprint_from_smiles(sl))
    print(f"fingerprints: {sum(b is not None for b in fps)} rows with a structure, "
          f"{sum(b is None for b in fps)} without (kept, filtered downstream as before)")

    # --- identifiers: opaque per-drug key, indication slug preserved ---
    drug_key = src["candidate_id"].str.split("__", n=1).str[0]
    slug = src["candidate_id"].str.split("__", n=1).str[1]
    order = pd.unique(drug_key)                                   # first-appearance order
    opaque = {k: f"d{i:05d}" for i, k in enumerate(order)}
    new_id = drug_key.map(opaque) + "__" + slug
    assert new_id.is_unique == src["candidate_id"].is_unique
    pd.DataFrame({"opaque_key": [opaque[k] for k in order], "original_key": order}) \
        .to_csv(ID_MAP, index=False)

    # --- assemble ---
    feats = _feature_columns()
    out = src[CORE + PUBLIC_CONTEXT + feats].copy()
    out["candidate_id"] = new_id.values
    out.insert(5, "molecule_fp", fps)
    assert "smiles_canonical" not in out.columns and "drug_targets" not in out.columns
    assert "drugbank_id" not in out.columns and "drug_name" not in out.columns

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False, compression="zstd")
    print(f"wrote {OUT.relative_to(REPO)}: {len(out)} rows x {out.shape[1]} columns "
          f"({OUT.stat().st_size / 1e6:.1f} MB)")
    print(f"wrote {ID_MAP.relative_to(REPO)}: {len(order)} drug keys (NOT shipped)")
    print(f"columns: {CORE} + molecule_fp + {PUBLIC_CONTEXT} + {len(feats)} feature columns")


if __name__ == "__main__":
    main()
