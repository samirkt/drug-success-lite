#!/usr/bin/env python3
"""B. Novel-molecule slice — within-drug AUC for seen vs unseen drugs.

Question: does the disease-selection signal generalize to molecules not
represented during training?

    uv run python analysis/novel_molecule_slice/run.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import DATASET, REPO, cluster_bootstrap, load_preds, per_drug_stats, pooled_auc

sys.path.insert(0, str(REPO))
from dsm.stratify import seen_lookup

# ── model under test (edit freely; name = runs/<name>/predictions.parquet) ──
MODEL = "abl_mdtpa"

OUT = Path(__file__).parent / "results.csv"


def main() -> None:
    df = load_preds([MODEL])
    lookup = seen_lookup(pd.read_parquet(DATASET), "dsm")
    df["seen"] = df["example_id"].map(lookup)
    assert df["seen"].notna().all(), "some test rows missing from the dataset seen-lookup"
    print(f"rows: seen={int(df['seen'].sum())} unseen={int((~df['seen']).sum())}")

    # a drug's rows are all one stratum (membership is keyed on the drug), so
    # per-drug stats inherit a clean seen flag
    stats = per_drug_stats(df, [MODEL])
    drug_seen = df.groupby("drug")["seen"].first()
    stats["seen"] = stats["drug"].map(drug_seen)

    def stat_fn(s):
        seen_auc = pooled_auc(s[s["seen"]], MODEL)
        unseen_auc = pooled_auc(s[~s["seen"]], MODEL)
        return {"seen": seen_auc, "unseen": unseen_auc, "delta": seen_auc - unseen_auc}

    point = stat_fn(stats)
    ci = cluster_bootstrap(stats, stat_fn)

    rows = []
    for name, sub in (("seen", stats[stats["seen"]]), ("unseen", stats[~stats["seen"]])):
        rows.append({"stratum": name, "run": MODEL, "within_drug_auc": point[name],
                     "auc_lo": ci[name][0], "auc_hi": ci[name][1],
                     "n_drugs": len(sub), "n_pairs": int(sub["pairs"].sum())})
    rows.append({"stratum": "seen - unseen", "run": MODEL, "within_drug_auc": point["delta"],
                 "auc_lo": ci["delta"][0], "auc_hi": ci["delta"][1],
                 "n_drugs": len(stats), "n_pairs": int(stats["pairs"].sum())})

    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
