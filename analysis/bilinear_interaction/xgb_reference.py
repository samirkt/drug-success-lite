#!/usr/bin/env python3
"""Collect previously computed XGBoost reference numbers on the ours_di test set.

Reads existing outputs only (runs/<abl>/metrics.json and stratified.json,
analysis/conditional_ablation/results.csv, analysis/interaction_test/results.csv
and deltas.csv). Nothing is trained or re-evaluated. Writes one tidy CSV here:

    uv run python analysis/bilinear_interaction/xgb_reference.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE / "xgb_reference.csv"

RUNS = ["abl_molecule", "abl_disease", "abl_md"]
SCENARIOS = {"A_temporal/all": "all", "A_temporal/seen_drugs": "seen",
             "A_temporal/unseen_drugs": "unseen"}
INTERACTION_MODELS = {"xgb_add", "xgb_int", "xgb_dis", "xgb_mol"}
NAN = float("nan")
COLS = ["source", "model", "subset", "metric", "value", "lo", "hi"]


def _row(source, model, subset, metric, value, lo=NAN, hi=NAN):
    return {"source": source, "model": model, "subset": subset, "metric": metric,
            "value": value, "lo": lo, "hi": hi}


def _run_rows(run: str) -> list[dict]:
    rows = []
    src = f"runs/{run}/metrics.json"
    overall = json.loads((REPO / src).read_text())["overall"]
    for metric in ("roc_auc", "pr_auc"):
        rows.append(_row(src, run, "all", metric, overall[metric],
                         overall.get(f"{metric}_lo", NAN), overall.get(f"{metric}_hi", NAN)))

    src = f"runs/{run}/stratified.json"
    strat = json.loads((REPO / src).read_text())
    for subset in ("seen", "unseen"):
        for metric in ("roc_auc", "pr_auc"):
            block = strat[subset]
            rows.append(_row(src, run, subset, metric, block[metric],
                             block.get(f"{metric}_lo", NAN), block.get(f"{metric}_hi", NAN)))
    return rows


def _conditional_rows() -> list[dict]:
    src = "analysis/conditional_ablation/results.csv"
    res = pd.read_csv(REPO / src)
    res = res[res["run"].isin(RUNS)]  # full model (abl_mdtpa) is not an XGB ablation in scope
    return [_row(src, r["run"], "all", "within_auc", r["within_drug_auc"],
                 r["auc_lo"], r["auc_hi"]) for _, r in res.iterrows()]


def _interaction_rows() -> list[dict]:
    src = "analysis/interaction_test/results.csv"
    res = pd.read_csv(REPO / src)
    res = res[res["scenario"].isin(SCENARIOS) & res["model"].isin(INTERACTION_MODELS)]
    rows = []
    for _, r in res.iterrows():
        subset = SCENARIOS[r["scenario"]]
        rows.append(_row(src, r["model"], subset, "roc_auc", r["overall_auc"]))
        rows.append(_row(src, r["model"], subset, "pr_auc", r["overall_pr"]))
        rows.append(_row(src, r["model"], subset, "within_auc", r["within_auc"],
                         r["within_lo"], r["within_hi"]))
    return rows


def _delta_rows() -> list[dict]:
    src = "analysis/interaction_test/deltas.csv"
    res = pd.read_csv(REPO / src)
    res = res[res["scenario"].isin(SCENARIOS) & (res["family"] == "xgb")]
    rows = []
    for _, r in res.iterrows():
        subset = SCENARIOS[r["scenario"]]
        model = "xgb_int-xgb_add"
        rows.append(_row(src, model, subset, "d_roc_auc", r["d_overall"],
                         r["d_overall_lo"], r["d_overall_hi"]))
        rows.append(_row(src, model, subset, "d_within_auc", r["d_within"],
                         r["d_within_lo"], r["d_within_hi"]))
    return rows


def collect() -> pd.DataFrame:
    rows = []
    for run in RUNS:
        rows += _run_rows(run)
    rows += _conditional_rows()
    rows += _interaction_rows()
    rows += _delta_rows()
    return pd.DataFrame(rows, columns=COLS)


def main() -> None:
    df = collect()
    df.to_csv(OUT, index=False)
    print(df.to_string(index=False))
    print(f"\n{len(df)} rows -> {OUT.relative_to(REPO).as_posix()}")


if __name__ == "__main__":
    main()
