#!/usr/bin/env python3
"""E1 step 1: restricted training sets and size-matched random subsamples (PROTOCOL 2, E1).

Restricted R_T (T = 2, 3, 5 years; C = 2019-12-31): training programs (repro train + validation, 11,497) whose every
linked trial has an *actual* completion date <= C - T. Actual completion (proxy, DEVIATIONS D8): trial status
Completed / Terminated / Withdrawn, completion date present, completion <= last update.
Programs link to trials through their own `trial_ids` (nct_id in ../drug-success-report/outputs/trial_detail.parquet).
Control S_T,s (s = 0..19): random draws of |R_T| programs from the full training set, numpy default_rng(s), no
replacement; size-matched only (positives not matched, by decision recorded in plans/E1_temporal_leakage.md).

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/e1/build_sets.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TRIALS = REPO.parent / "drug-success-report" / "outputs" / "trial_detail.parquet"
C = pd.Timestamp("2019-12-31")
TS = (2, 3, 5)
N_SUB = 20
ACTUAL_STATUS = ("Completed", "Terminated", "Withdrawn")


def main() -> None:
    d = REPO / "repro" / "data"
    cols = ["candidate_id", "label", "trial_ids", "earliest_start_date"]
    tr = pd.concat([pd.read_parquet(d / f"{s}.parquet", columns=cols) for s in ("train", "validation")],
                   ignore_index=True)
    te = pd.read_parquet(d / "test.parquet", columns=["candidate_id"])
    assert len(tr) == 11497 and not tr["candidate_id"].isin(te["candidate_id"]).any()

    t = pd.read_parquet(TRIALS, columns=["nct_id", "trial_status", "trial_completion_date",
                                         "trial_last_update_submitted_date"]).set_index("nct_id")
    assert t.index.is_unique
    comp = pd.to_datetime(t["trial_completion_date"])
    upd = pd.to_datetime(t["trial_last_update_submitted_date"])
    actual = t["trial_status"].isin(ACTUAL_STATUS) & comp.notna() & (comp <= upd)

    ids = tr["trial_ids"].map(lambda x: sorted(set(x)))
    assert all(i in t.index for x in ids for i in x), "trial id missing from trial_detail"
    tr["n_trials"] = ids.map(len)
    tr["all_actual"] = ids.map(lambda x: bool(actual.loc[x].all()))
    tr["max_completion"] = ids.map(lambda x: comp.loc[x].max())
    tr["start_year"] = pd.to_datetime(tr["earliest_start_date"]).dt.year
    tr["drug"] = tr["candidate_id"].str.split("__").str[0]

    mem = tr[["candidate_id", "label", "drug", "start_year", "n_trials", "all_actual", "max_completion"]].copy()
    rows = [{"set": "full", "T": 0, "seed": -1, "kind": "full", "n": len(tr), "n_approved": int(tr.label.sum()),
             "prevalence": tr.label.mean(), "n_drugs": tr.drug.nunique(),
             "start_q1": tr.start_year.quantile(.25), "start_median": tr.start_year.median(),
             "start_q3": tr.start_year.quantile(.75), "excl_not_actual": 0, "excl_too_late": 0}]
    for T in TS:
        cut = C - pd.DateOffset(years=T)
        keep = tr["all_actual"] & (tr["max_completion"] <= cut)
        assert (tr.loc[keep, "max_completion"] <= cut).all()
        mem[f"R{T}"] = keep.to_numpy()
        s = tr[keep]
        rows.append({"set": f"R{T}", "T": T, "seed": -1, "kind": "restricted", "n": len(s),
                     "n_approved": int(s.label.sum()), "prevalence": s.label.mean(), "n_drugs": s.drug.nunique(),
                     "start_q1": s.start_year.quantile(.25), "start_median": s.start_year.median(),
                     "start_q3": s.start_year.quantile(.75),
                     "excl_not_actual": int((~tr["all_actual"]).sum()),
                     "excl_too_late": int((tr["all_actual"] & (tr["max_completion"] > cut)).sum())})
        for seed in range(N_SUB):
            pick = np.zeros(len(tr), bool)
            pick[np.random.default_rng(seed).choice(len(tr), size=int(keep.sum()), replace=False)] = True
            mem[f"S{T}_{seed}"] = pick
            s = tr[pick]
            rows.append({"set": f"S{T}_{seed}", "T": T, "seed": seed, "kind": "subsample", "n": len(s),
                         "n_approved": int(s.label.sum()), "prevalence": s.label.mean(),
                         "n_drugs": s.drug.nunique(), "start_q1": s.start_year.quantile(.25),
                         "start_median": s.start_year.median(), "start_q3": s.start_year.quantile(.75),
                         "excl_not_actual": np.nan, "excl_too_late": np.nan})
    (HERE / "sets").mkdir(exist_ok=True)
    (HERE / "results").mkdir(exist_ok=True)
    mem.to_parquet(HERE / "sets" / "membership.parquet", index=False)
    att = pd.DataFrame(rows)
    att.to_csv(HERE / "results" / "attrition.csv", index=False)
    print(att[att.kind != "subsample"].to_string(index=False))
    print(att[att.kind == "subsample"].groupby("T")[["n", "n_approved", "prevalence", "start_median"]]
          .agg(["mean", "min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
