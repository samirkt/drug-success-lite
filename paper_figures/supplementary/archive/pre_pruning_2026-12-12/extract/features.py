#!/usr/bin/env python3
"""Supplementary-text numbers: feature dimensionality and annotation missingness of the released full model.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/extract/features.py [OUT_DIR]

Reads the fitted pipeline inside `repro/models/full.pkl` (nothing is refit): for each feature group, the raw
encoded dimension (and that of each encoder inside it, with its vocabulary cap), the reducer (TruncatedSVD for the
ICD-10 multi-hot, PCA otherwise), the number of components and the training variance explained.
Missingness is computed on the released split files, per group and per raw column.

Writes to OUT_DIR/text_numbers: features_dimensionality.csv, features_encoders.csv,
features_missingness_by_group.csv, features_missingness_by_column.csv.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "repro" / "src"))
DATA = REPO / "repro" / "data"
MODEL = REPO / "repro" / "models" / "full.pkl"
LABELS = {"molecule": "Molecule (ECFP4 + MACCS)", "disease": "Disease (ICD-10 multi-hot + ancestors)",
          "target": "Target (Open Targets)", "pathway": "Pathway (Reactome)", "admet": "ADMET (ADMET-AI percentiles)"}


def _is_list_present(v) -> bool:
    """True when a cell holds a value: non-null, and non-empty if it is a list/array/bytes."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return False
    return len(v) > 0 if hasattr(v, "__len__") and not isinstance(v, str) else True


def main(out: Path) -> None:
    art = joblib.load(MODEL)
    pipe = art["pipeline"]
    train = pd.read_parquet(DATA / "train.parquet")
    assert len(train) == art["n_train"] == 10_347, "model was not fit on the released train split"
    probe = train.head(5)

    dims, encs = [], []
    for name, e, red in zip(art["features"], pipe.encoders, pipe.reducers):
        raw = e.transform(probe).shape[1]
        evr = getattr(red, "explained_variance_ratio_", None)
        dims.append({"group": name, "label": LABELS[name], "raw_dim": raw, "reducer": type(red).__name__,
                     "components": red.n_components, "variance_explained": float(np.sum(evr)) if evr is not None
                     else np.nan, "fit_on": f"train split ({len(train):,} programs)"})
        for sub in getattr(e, "_encoders", [e]):
            d = sub.transform(probe).shape[1]
            encs.append({"group": name, "encoder": type(sub).__name__,
                         "column": getattr(sub, "column", None) or ",".join(getattr(sub, "columns", []) or []),
                         "top_k": getattr(sub, "top_k", None), "dim": d,
                         "vocab_size": len(getattr(sub, "vocab", []) or []) if hasattr(sub, "vocab") else None})
    dims = pd.DataFrame(dims)
    dims.loc[len(dims)] = {"group": "total", "label": "Total model input", "raw_dim": dims["raw_dim"].sum(),
                           "reducer": "", "components": dims["components"].sum(), "variance_explained": np.nan,
                           "fit_on": ""}

    # ---- missingness on the released splits
    tr = pd.concat([train, pd.read_parquet(DATA / "validation.parquet")], ignore_index=True)
    te = pd.read_parquet(DATA / "test.parquet")
    splits = {"all": pd.concat([tr, te], ignore_index=True), "training period (<= 2019)": tr, "test (>= 2020)": te}
    admet_cols = [c for c in te.columns if c.startswith("admet_")]
    missing = {
        "molecule": lambda d: d["molecule_fp"].isna(),
        "disease": lambda d: ~d["icd_codes"].map(_is_list_present),
        "admet": lambda d: d[admet_cols].isna().any(axis=1),
        "target": lambda d: ~d["has_target_data"].fillna(0).astype(bool),
        "pathway": lambda d: ~d["reactome_has_data"].fillna(0).astype(bool),
    }
    rule = {"molecule": "no fingerprint", "disease": "no ICD-10 code",
            "admet": "any of the 52 ADMET percentiles missing",
            "target": "has_target_data = 0 (no Open Targets target)", "pathway": "reactome_has_data = 0"}
    handling = {"molecule": "all-zero bit vector", "disease": "all-zero multi-hot",
                "admet": "per-column median imputation (fit on train)",
                "target": "all-zero vectors plus explicit availability flags; scalars median-imputed",
                "pathway": "all-zero vectors plus explicit availability flags; scalars median-imputed"}
    grp = []
    for g, f in missing.items():
        for s, d in splits.items():
            m = f(d)
            grp.append({"group": g, "split": s, "n_programs": len(d), "n_missing": int(m.sum()),
                        "pct_missing": 100 * m.mean(), "missing_rule": rule[g], "handling": handling[g]})
    grp = pd.DataFrame(grp)

    feat_cols = [c for c in te.columns if c not in ("candidate_id", "label", "earliest_start_date", "trial_ids",
                                                     "drug_name_raw", "indication")]
    col = []
    for c in feat_cols:
        for s, d in splits.items():
            v = d[c]
            miss = ~v.map(_is_list_present) if v.dtype == object else v.isna()
            col.append({"column": c, "split": s, "n_programs": len(d), "pct_missing": 100 * float(miss.mean())})
    col = pd.DataFrame(col)

    tn = out / "text_numbers"
    tn.mkdir(parents=True, exist_ok=True)
    dims.to_csv(tn / "features_dimensionality.csv", index=False)
    pd.DataFrame(encs).to_csv(tn / "features_encoders.csv", index=False)
    grp.to_csv(tn / "features_missingness_by_group.csv", index=False)
    col.to_csv(tn / "features_missingness_by_column.csv", index=False)
    print(dims.to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
