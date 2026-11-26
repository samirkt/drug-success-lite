#!/usr/bin/env python3
"""run.py restricted to unseen diseases, the disease-side twin of unseen.py.

Purely unseen disease = neither the disease name (candidate_id suffix) nor the model's disease input (the exact set of
full ICD codes) occurs in the training rows. Groups (candidate level):
  * purely unseen disease
  * unseen name, ICD-code set in training (a renamed / synonymous indication)
  * seen name
Each drug's candidates are restricted to the group and the drug kept if still mixed-outcome (as in buckets.py).
Inside "purely unseen", the 3-character base rate can still be informative (the coarser category set may have
history); rows where it is not (no 3-char match -> training mean) are counted in the printout.
  * temporal - training = split "train" (starts <= 2019).
  * cv       - per repeat x fold, training = the other folds; per-drug hits averaged over repeats where eligible.
Same selectors, tie-averaged top-1 and drug-cluster bootstrap as run.py.

    uv run python analysis/disease_base_rate_selection/unseen_disease.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import run as R
from common import DATASET
from unseen import stats_for


def full_key(codes) -> str:
    return ";".join(sorted({str(c).strip().upper() for c in codes if str(c).strip()}))


def name(ids: pd.Series) -> pd.Series:
    return ids.astype(str).str.split("__", n=1).str[1]


def groups(scored: pd.DataFrame, name_seen: np.ndarray, icd_seen: np.ndarray) -> dict:
    return {"purely unseen disease": scored[~name_seen & ~icd_seen],
            "unseen name, ICD set in training": scored[~name_seen & icd_seen],
            "seen name": scored[name_seen]}


def temporal_groups(scored: pd.DataFrame) -> dict:
    ds = pd.read_parquet(DATASET, columns=["example_id", "split", "icd_codes"])
    ds["name"], ds["fkey"] = name(ds["example_id"]), ds["icd_codes"].map(full_key)
    train, test = ds[ds["split"] == "train"], ds[ds["split"] == "test"]
    assert (test["example_id"].astype(str).to_numpy() == scored["example_id"].to_numpy()).all()
    return groups(scored, test["name"].isin(set(train["name"])).to_numpy(),
                  test["fkey"].isin(set(train["fkey"])).to_numpy())


def cv_scored_with_flags() -> pd.DataFrame:
    oof = pd.read_parquet(R.OOF).rename(columns={v: k for k, v in R.CV_COLS.items()})
    oof["label"] = oof["label"].astype(int)
    oof["cat"] = oof["key"].str.split(";").map(R.cat_key)
    oof["fkey"] = oof["key"].str.split(";").map(full_key)
    oof["name"] = name(oof["candidate_id"])
    parts = []
    for (r, k), te in oof.groupby(["repeat", "fold_unseen"]):
        tr = oof[(oof["repeat"] == r) & (oof["fold_unseen"] != k)]
        te = R.add_base_rates(te, tr)
        te["name_seen"] = te["name"].isin(set(tr["name"]))
        te["icd_seen"] = te["fkey"].isin(set(tr["fkey"]))
        parts.append(te)
    out = pd.concat(parts)
    return out[out["mixed"] == 1]


def main() -> None:
    _, t_scored = R.temporal()
    c = cv_scored_with_flags()
    assert R.per_drug_hits(c[c["repeat"] == 0], R.COLS).shape[0] == 711
    rows = []
    for setting, grp in (("temporal test", temporal_groups(t_scored)),
                         ("cross-validation", groups(c, c["name_seen"].to_numpy(), c["icd_seen"].to_numpy()))):
        for gname, sub in grp.items():
            st = stats_for(sub)
            no_cat = float((sub["n_match"] == 0).mean()) if len(sub) else float("nan")
            print(f"{setting} / {gname}: {len(sub)} candidate rows, {len(st)} eligible drugs, "
                  f"{no_cat:.0%} of rows with no 3-char base-rate match")
            if len(st) < 2:
                continue
            rows.append(R.summarise(st, setting).assign(disease_group=gname, pct_rows_no_3char_match=no_cat))
    res = pd.concat(rows)
    res.to_csv(R.HERE / "results_unseen_disease.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["setting", "disease_group", "selector", "n_drugs", "top1_hit_rate", "lo", "hi",
            "delta_full_minus", "delta_full_lo", "delta_full_hi", "delta_md_minus", "delta_md_lo", "delta_md_hi"]
    print(res[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
