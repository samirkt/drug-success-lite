#!/usr/bin/env python3
"""Temporal test (2,637 programs >= 2020): released repro models vs cheap historical baselines.

    PYTHONDONTWRITEBYTECODE=1 uv run python analysis/baseline_incremental_value/run.py     # ~1 min, no training

Models: repro/results/{full,molecule_disease}_predictions.parquet (seed 0 = the released models; raw y_proba).
Baselines: fit on repro train + validation (starts <= 2019), see core.py. Output: results_temporal.csv.
Variants: all; dedup (drop test programs whose drug AND exact ICD set also occur in training); drug_available
(drug has >= 1 training program); drug_unavailable; drug_available_dedup. Pseudocount M in {0, 1, 5, 10}; M = 1 primary.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
import core as C  # noqa: E402

M_LEVELS = [0, 1, 5, 10]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = REPO / "repro" / "data"
    cols = ["candidate_id", "label", "icd_codes"]
    train = pd.concat([pd.read_parquet(d / f"{s}.parquet", columns=cols) for s in ("train", "validation")], ignore_index=True)
    test = pd.read_parquet(d / "test.parquet", columns=cols)
    for df in (train, test):
        codes = df["icd_codes"].map(C.flat)
        df["drug"] = df["candidate_id"].str.split("__").str[0]
        df["cat"] = codes.map(C.cat_key)
        df["exact"] = codes.map(C.exact_key)
        df["label"] = df["label"].astype(int)
    for name, f in (("full", "full"), ("md", "molecule_disease")):
        p = pd.read_parquet(REPO / "repro" / "results" / f"{f}_predictions.parquet")
        assert (p["candidate_id"].to_numpy() == test["candidate_id"].to_numpy()).all()
        assert (p["label"].to_numpy() == test["label"].to_numpy()).all()
        test[name] = p["y_proba"].to_numpy()
    return train, test


def main() -> None:
    train, test = load()
    print(f"train {len(train)} programs (mean {train.label.mean():.3f}); test {len(test)} programs, "
          f"{test.drug.nunique()} drugs, base rate {test.label.mean():.3f}")
    dup = test.set_index(["drug", "exact"]).index.isin(set(zip(train["drug"], train["exact"])))
    rows = []
    for M in M_LEVELS:
        b, lr = C.baselines(train, test, M, grouped=False, seed=0)
        print(f"M={M}: combined logit coefficients disease {lr.coef_[0][0]:.3f}, drug {lr.coef_[0][1]:.3f}")
        t = pd.concat([test, b], axis=1)
        avail = t["n_drug"].to_numpy() > 0
        variants = {"all": np.ones(len(t), bool), "dedup": ~dup, "drug_available": avail,
                    "drug_unavailable": ~avail, "drug_available_dedup": avail & ~dup}
        if M == 1:
            print(f"drug history available for {avail.mean():.1%} of test programs; {dup.mean():.1%} duplicate a training (drug, ICD set)")
        for name, mask in variants.items():
            u = t[mask].reset_index(drop=True)
            if u["label"].nunique() < 2:
                continue
            pt, bt, ppt, pbt = C.bootstrap([u], C.SCORERS, C.PAIRS, seed=0)
            rows += C.tidy([C.unit_meta(u)], C.SCORERS, C.PAIRS, pt, bt, ppt, pbt,
                           setting="temporal", design="temporal", variant=name, M=M)
        print(f"M={M} done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "results_temporal.csv", index=False)
    print(f"wrote {HERE / 'results_temporal.csv'}")


if __name__ == "__main__":
    main()
