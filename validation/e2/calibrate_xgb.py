#!/usr/bin/env python3
"""E2 step 3: Platt calibrators for the molecule-only and disease-only XGBoost comparators.

Same procedure as the released molecule + disease model (repro/src/calibration.py:fit_calibrator: 5-fold out-of-fold
XGBoost predictions over the 11,497 training programs). First proves the procedure by refitting the MD calibrator and
reproducing its shipped calibrated test probabilities. Calibrated probabilities are used only for Brier / ECE.

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/e2/calibrate_xgb.py
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "repro" / "src"))
from calibration import fit_calibrator  # noqa: E402
from config import PCA_COMPONENTS, RESULTS_DIR, SEED, TRAIN_PATH, VALIDATION_PATH  # noqa: E402
from data import load_split  # noqa: E402

MODELS = {"md_check": ("molecule_disease", ("molecule", "disease")),
          "molecule": ("molecule", ("molecule",)),
          "disease_xgb": ("disease", ("disease",))}


def main() -> None:
    tr, va = load_split(TRAIN_PATH), load_split(VALIDATION_PATH)
    out = None
    for key, (stem, feats) in MODELS.items():
        p = pd.read_parquet(RESULTS_DIR / f"{stem}_predictions.parquet")
        cal = fit_calibrator(tr, va, feats, seed=SEED, n_components=PCA_COMPONENTS)
        prob = cal.predict(p["y_proba"])
        if key == "md_check":
            err = float(np.abs(prob - p["y_proba_calibrated"]).max())
            print(f"MD calibrator refit reproduces shipped probabilities: max |diff| = {err:.2e}", flush=True)
            assert err <= 1e-6
            out = p[["candidate_id", "label"]].copy()
            continue
        assert (p["candidate_id"].to_numpy() == out["candidate_id"].to_numpy()).all()
        out[f"{key}_raw"] = p["y_proba"].to_numpy()
        out[f"{key}_cal"] = prob
        print(f"{key}: calibrated", flush=True)
    (HERE / "predictions").mkdir(exist_ok=True)
    out.to_parquet(HERE / "predictions" / "xgb_single_group.parquet", index=False)


if __name__ == "__main__":
    main()
