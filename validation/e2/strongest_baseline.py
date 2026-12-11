#!/usr/bin/env python3
"""E2 step 1: choose the strongest historical-rate baseline WITHOUT touching the test set (PROTOCOL 1.3).

Training-period programs only (repro train + validation, starts <= 2019, 11,497). 5-fold StratifiedKFold (seed 0);
in each fold the drug, disease and combined rates are refit on the other folds (core.baselines, M = 1) and scored by
the approval rate among the top 10% of the held-out fold (tie-fractional, core.metrics_weighted). The candidate with
the highest mean wins; if the best two are within 1.0 pp, the combined rate is chosen.

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/e2/strongest_baseline.py    # writes strongest_baseline.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "analysis" / "baseline_incremental_value"))
import core as C  # noqa: E402

CANDIDATES = ["drug_rate", "disease", "combined"]
TIE_PP = 1.0
M = 1


def load_train() -> pd.DataFrame:
    d = REPO / "repro" / "data"
    cols = ["candidate_id", "label", "icd_codes", "earliest_start_date"]
    tr = pd.concat([pd.read_parquet(d / f"{s}.parquet", columns=cols) for s in ("train", "validation")],
                   ignore_index=True)
    assert (pd.to_datetime(tr["earliest_start_date"]).dt.year <= 2019).all(), "test-period row in training data"
    assert len(tr) == 11497
    tr["drug"] = tr["candidate_id"].str.split("__").str[0]
    tr["cat"] = tr["icd_codes"].map(C.flat).map(C.cat_key)
    tr["label"] = tr["label"].astype(int)
    return tr


def top10(y: np.ndarray, s: np.ndarray) -> float:
    order, ys, starts = C.prep(y.astype(float), s.astype(float))
    return float(C.metrics_weighted(ys, starts, np.ones(len(y)))[C.METRICS.index("rate10")])


def main() -> None:
    tr = load_train()
    y = tr["label"].to_numpy()
    rows = []
    for fold, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(tr, y)):
        A, B = tr.iloc[a].reset_index(drop=True), tr.iloc[b].reset_index(drop=True)
        sc, _ = C.baselines(A, B, M, grouped=False, seed=0)
        for m in CANDIDATES:
            rows.append({"fold": fold, "method": m, "top10": top10(B["label"].to_numpy(), sc[m].to_numpy())})
    res = pd.DataFrame(rows)
    mean = res.groupby("method")["top10"].mean().sort_values(ascending=False)
    best, second = mean.index[0], mean.index[1]
    gap_pp = 100 * (mean.iloc[0] - mean.iloc[1])
    chosen = "combined" if (gap_pp < TIE_PP and "combined" in (best, second)) else best
    out = {
        "strongest_baseline": chosen,
        "rule": "max mean top-10% approval rate in 5-fold StratifiedKFold (seed 0) over training-period programs "
                f"(n=11,497), rates refit per fold, M={M}; if best two within {TIE_PP} pp choose combined",
        "cv_mean_top10": {k: round(float(v), 6) for k, v in mean.items()},
        "cv_folds": res.pivot(index="fold", columns="method", values="top10").round(6).to_dict(orient="index"),
        "best_minus_second_pp": round(float(gap_pp), 3),
        "test_set_loaded": False,
    }
    (HERE / "strongest_baseline.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
