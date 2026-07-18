"""Perfect drug-level oracle baseline.

A drug that was EVER approved (any indication, anywhere in the dataset) scores 1.0 for every one of
its indications; otherwise 0.0. It nails drug-level truth but cannot separate a drug's approved
indications from its failed ones — the ceiling of a drug-level predictor (ChemAP's scope) on our
drug-indication task. It is an ORACLE (it reads the labels, over the whole dataset), not a learned
model; it just writes the same canonical predictions parquet as the other adapters so it flows
through the standard evaluation. `features` and other opts are accepted for parity and ignored.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ..evaluate import metrics

logger = logging.getLogger(__name__)


def run(*, dataset_path: Optional[Path], out_path: Path, **_ignored) -> Path:
    if dataset_path is None:
        raise ValueError("oracle adapter needs dataset_path (canonical)")
    df = pd.read_parquet(dataset_path)

    # Drug-level truth over the WHOLE dataset: approved if ANY of the drug's indications was approved.
    drug_approved = df.groupby("drugbank_id")["label"].max()
    test = df[df["split"] == "test"].reset_index(drop=True)
    y_proba = test["drugbank_id"].map(drug_approved).fillna(0).astype(float).to_numpy()
    y_test = test["label"].to_numpy(dtype=int)

    preds = pd.DataFrame({
        "example_id": test["example_id"].astype(str).values,
        "label": y_test.astype(np.int8),
        "phase": test["phase"].astype(str).values,
        "y_proba": y_proba,
    })
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out_path, index=False)
    m = metrics(y_test, y_proba)
    logger.info("oracle_drug on %s: ROC-AUC=%.4f PR-AUC=%.4f F1=%.4f (n=%d) -> %s",
                dataset_path.stem, m["roc_auc"], m["pr_auc"], m["f1"], len(y_test), out_path)
    return out_path
