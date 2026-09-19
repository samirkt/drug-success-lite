#!/usr/bin/env python3
"""Outcome-maturity / censoring sensitivity analysis (reviewer response).

Recent programs have had less time to resolve, so resolved post-2019 programs
are a selected subset ("informative censoring"). This script (1) tabulates the
test set and the Ongoing-exclusions by program-start year, and (2) recomputes
the main ROC-AUC / PR-AUC on cumulatively mature test subsets (start year <=
cut), with drug-cluster bootstrap CIs. Outcomes are observed through
2026-05-07 (max registry update in the adjudication inputs).

    uv run python analysis/outcome_maturity/run.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import REPO, attach_start_year, cluster_bootstrap_rows, load_preds

# ── config (edit freely) ─────────────────────────────────────────────────────
MODELS = {                       # display label -> run name
    "ChemAP (transfer)":  "chemap_di_2019",
    "HINT adapted":       "hint_di_2019",
    "molecule only":      "abl_molecule",
    "molecule + disease": "abl_md",
    "full model":         "abl_mdtpa",
}
CUTS = [2021, 2022, 2023, 2024, 2026]   # cumulative: start year <= cut (2026 = full test)
PRIMARY_CUT = 2021                       # 2020-21 starts -> >= ~4.4y follow-up at cutoff

OUT_DIR = Path(__file__).parent
COUNTS_OUT = OUT_DIR / "counts_by_year.csv"
RESULTS_OUT = OUT_DIR / "results.csv"


def counts_tables(df: pd.DataFrame) -> pd.DataFrame:
    """Test-set label counts by start year + candidate-level Ongoing exclusions."""
    test = (df.groupby("start_year")
              .agg(n=("label", "size"), n_pos=("label", "sum"))
              .assign(pos_rate=lambda t: t["n_pos"] / t["n"], table="test_set")
              .reset_index().rename(columns={"start_year": "year"}))

    cand = pd.read_parquet(REPO / "data" / "candidate_detail.parquet",
                           columns=["outcome", "earliest_start_date"])
    cand["year"] = pd.to_datetime(cand["earliest_start_date"]).dt.year
    cand = cand[cand["year"] >= 2015]
    cat = cand["outcome"].map(lambda o: "ongoing" if o == "Ongoing"
                              else ("approved" if o in ("Approved", "Commercialized") else "failed"))
    excl = (pd.crosstab(cand["year"], cat)
              .assign(n=lambda t: t.sum(axis=1),
                      pct_ongoing=lambda t: t["ongoing"] / t.sum(axis=1))
              .reset_index().assign(table="candidate_outcomes"))
    return pd.concat([test, excl], ignore_index=True)


def main() -> None:
    df = attach_start_year(load_preds(MODELS.values()))
    counts = counts_tables(df)
    counts.to_csv(COUNTS_OUT, index=False)
    print(counts.to_string(index=False))

    rows = []
    for cut in CUTS:
        sub = df[df["start_year"] <= cut]

        def stat_fn(s):
            out = {}
            for e in MODELS.values():
                single = s["label"].nunique() < 2
                out[f"roc:{e}"] = float("nan") if single else roc_auc_score(s["label"], s[e])
                out[f"pr:{e}"] = float("nan") if single else average_precision_score(s["label"], s[e])
            return out

        point = stat_fn(sub)
        ci = cluster_bootstrap_rows(sub, stat_fn)
        for label, e in MODELS.items():
            rows.append({
                "model": label, "run": e, "max_start_year": cut,
                "primary": cut == PRIMARY_CUT,
                "n": len(sub), "n_pos": int(sub["label"].sum()),
                "base_rate": sub["label"].mean(),
                "roc_auc": point[f"roc:{e}"],
                "roc_lo": ci[f"roc:{e}"][0], "roc_hi": ci[f"roc:{e}"][1],
                "pr_auc": point[f"pr:{e}"],
                "pr_lo": ci[f"pr:{e}"][0], "pr_hi": ci[f"pr:{e}"][1],
            })
        print(f"cut <= {cut} done (n={len(sub)})")

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_OUT, index=False)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nwrote {COUNTS_OUT} and {RESULTS_OUT}")


if __name__ == "__main__":
    main()
