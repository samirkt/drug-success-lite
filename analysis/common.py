"""Shared helpers for the post-hoc disease-selection analyses.

Read-only over runs/<exp>/predictions.parquet and data/datasets/ours_di.parquet.
Within-drug AUC math mirrors disease_scan_case_studies.pooled_auc (pooled
pair-weighted concordance); eligibility = the Table S7 rule (a drug with at
least one approved AND one failed indication in the test set).

The cluster bootstrap resamples drugs, not rows. Every statistic here reduces
to per-drug values (AUC via per-drug conc/tie/pair counts), so replicates are
plain row-resampling of a one-row-per-drug frame — fast, and one resample
serves every model column, making between-model deltas paired for free.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
# DSM_RUNS=runs_repro re-points every analysis at a staged run tree (see
# scripts/stage_repro_runs.py) without touching the published runs/.
RUNS = REPO / os.environ.get("DSM_RUNS", "runs")
DATASET = REPO / "data" / "datasets" / "ours_di.parquet"

N_BOOT = 1000
SEED = 0
LEVEL = 0.95


def load_preds(exps) -> pd.DataFrame:
    """One frame over the aligned test rows: example_id, drug, label + a score
    column per experiment. Asserts every runs/<exp>/predictions.parquet covers
    the same rows in the same order."""
    exps = list(exps)
    frames = {e: pd.read_parquet(RUNS / e / "predictions.parquet") for e in exps}
    base = frames[exps[0]]
    out = pd.DataFrame({
        "example_id": base["example_id"].astype(str),
        "drug": base["example_id"].astype(str).map(lambda s: s.split("__")[0]),
        "label": base["label"].astype(int),
    })
    for e, df in frames.items():
        if not (df["example_id"].astype(str).to_numpy() == out["example_id"].to_numpy()).all():
            raise ValueError(f"runs/{e}/predictions.parquet rows are not aligned with runs/{exps[0]}")
        out[e] = df["y_proba"].astype(float).to_numpy()
    return out


def eligible(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of drugs with >=1 approved AND >=1 failed indication (Table S7 rule)."""
    g = df.groupby("drug")["label"]
    keep = g.transform("max").eq(1) & g.transform("min").eq(0)
    return df[keep]


def per_drug_stats(df: pd.DataFrame, score_cols) -> pd.DataFrame:
    """One row per eligible drug: pair counts, per-model conc/tie counts and
    top-1 hit flags, plus the analytic random hit rate (n_pos / n_rows)."""
    score_cols = list(score_cols)
    rows = []
    for drug, g in df.groupby("drug"):
        pos = g["label"].to_numpy() == 1
        if not pos.any() or pos.all():
            continue
        row: dict = {"drug": drug, "pairs": int(pos.sum() * (~pos).sum()),
                     "random_hit": float(pos.mean())}
        for e in score_cols:
            s = g[e].to_numpy()
            d = s[pos][:, None] - s[~pos][None, :]
            row[f"conc:{e}"] = int((d > 0).sum())
            row[f"tie:{e}"] = int((d == 0).sum())
            row[f"hit:{e}"] = int(pos[np.argmax(s)])
        rows.append(row)
    return pd.DataFrame(rows)


def pooled_auc(stats: pd.DataFrame, exp: str) -> float:
    """Pooled pair-weighted within-drug AUC from a per-drug stats frame."""
    pairs = stats["pairs"].sum()
    if not pairs:
        return float("nan")
    return float((stats[f"conc:{exp}"].sum() + 0.5 * stats[f"tie:{exp}"].sum()) / pairs)


def attach_start_year(df: pd.DataFrame) -> pd.DataFrame:
    """Add `start_year` (from ours_di earliest_start_date) to an aligned
    predictions frame. Positional join, guarded by example_id equality."""
    test = pd.read_parquet(DATASET, columns=["example_id", "split", "earliest_start_date"])
    test = test[test["split"] == "test"]
    if not (test["example_id"].astype(str).to_numpy() == df["example_id"].to_numpy()).all():
        raise ValueError("dataset test rows are not aligned with the predictions frame")
    out = df.copy()
    out["start_year"] = pd.to_datetime(test["earliest_start_date"].to_numpy()).year
    return out


def cluster_bootstrap_rows(df: pd.DataFrame, stat_fn, *, n_boot: int = N_BOOT,
                           seed: int = SEED, level: float = LEVEL) -> dict:
    """Percentile CIs for row-level statistics (e.g. global ROC/PR) under a
    drug-cluster bootstrap: resample drugs with replacement, concatenate their
    member rows, recompute. stat_fn(resampled_df) -> dict of scalars (NaN for
    an undefined replicate, e.g. single-class). Returns {key: (lo, hi)}."""
    rng = np.random.default_rng(seed)
    idx_by_drug = df.reset_index(drop=True).groupby("drug").indices
    drugs = np.array(list(idx_by_drug))
    samples: dict = {}
    for _ in range(n_boot):
        pick = rng.choice(drugs, size=len(drugs), replace=True)
        idx = np.concatenate([idx_by_drug[d] for d in pick])
        for k, v in stat_fn(df.iloc[idx]).items():
            samples.setdefault(k, []).append(v)
    a = (1.0 - level) / 2.0
    return {k: (float(np.nanquantile(v, a)), float(np.nanquantile(v, 1.0 - a)))
            for k, v in samples.items()}


def cluster_bootstrap(stats: pd.DataFrame, stat_fn, *, n_boot: int = N_BOOT,
                      seed: int = SEED, level: float = LEVEL) -> dict:
    """Percentile CIs by resampling the per-drug stats rows with replacement.

    stat_fn(resampled_stats) -> dict of scalars. Returns {key: (lo, hi)}.
    """
    rng = np.random.default_rng(seed)
    n = len(stats)
    samples: dict = {}
    for _ in range(n_boot):
        boot = stats.iloc[rng.integers(0, n, n)]
        for k, v in stat_fn(boot).items():
            samples.setdefault(k, []).append(v)
    a = (1.0 - level) / 2.0
    return {k: (float(np.nanquantile(v, a)), float(np.nanquantile(v, 1.0 - a)))
            for k, v in samples.items()}
