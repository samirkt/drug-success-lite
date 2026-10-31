#!/usr/bin/env python3
"""Stage 4a — map every dataset row (train and test) to TxGNN nodes, for the XGBoost-on-embeddings analysis.

Same drug / disease mapping as build_pairs.py (DrugBank id; ICD-10 -> MONDO -> TxGNN disease nodes, most
specific tier wins). Writes xgb_rows.csv: one line per dataset row, `row` = positional index into the
`ours_di` frame, so later stages can recover SMILES / ICD codes without copying them.

    uv run python analysis/txgnn_comparison/xgb_prep.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_pairs as bp  # noqa: E402  (also puts the repo root on sys.path and sets DSM_ARTIFACT)
from drug_disease_scan import _key  # noqa: E402
from dsm.datasets import materialize  # noqa: E402
from dsm.experiments import DATASETS  # noqa: E402

OUT = HERE / "xgb_rows.csv"


def main() -> None:
    df = pd.read_parquet(materialize(DATASETS["ours_di"]))
    drugs_tx, code2nodes = bp.txgnn_maps()
    keys = df["icd_codes"].map(_key)
    cache = {k: bp.map_disease(k, code2nodes) for k in set(keys)}
    out = pd.DataFrame({
        "row": range(len(df)), "split": df["split"].values, "label": df["label"].astype(int).values,
        "drug": df["drugbank_id"].values, "icd_key": [";".join(k) for k in keys],
        "tx_drug": [d if d in drugs_tx else "" for d in df["drugbank_id"]],
        "tx_nodes": ["|".join(cache[k][0]) for k in keys], "map_tier": [cache[k][1] for k in keys]})
    out.to_csv(OUT, index=False)
    cov = (out.tx_drug != "") & (out.tx_nodes != "")
    print(out.assign(covered=cov).groupby("split").agg(rows=("row", "size"), covered=("covered", "sum"),
                                                        pos_rate=("label", "mean")))
    print(f"covered drugs: {out.loc[cov, 'drug'].nunique()}  (in TxGNN at all: {out.loc[out.tx_drug != '', 'drug'].nunique()})")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
