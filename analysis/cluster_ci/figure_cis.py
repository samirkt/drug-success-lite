#!/usr/bin/env python3
"""Frozen drug-cluster CI table for the figures_v2 figure-3/4 legends.

One row per key: every run the figures reference, plus the abl_mdtpa
seen/unseen strata. figures_v2/make_curves_fig3_4.py reads figure_cis.csv so
it never bootstraps at plot time. Separate from run.py/results.csv so the
reviewer-facing Table-2 artifact is not churned.

    uv run python analysis/cluster_ci/figure_cis.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import DATASET, REPO, cluster_bootstrap_rows, load_preds

sys.path.insert(0, str(REPO))
from dsm.stratify import seen_lookup

# ── runs the figures reference (edit freely) ─────────────────────────────────
RUNS_NEEDED = [
    "chemap_di_2019", "hint_di_2019",                            # transfers (fig 3)
    "abl_molecule", "abl_md", "abl_mdtpa",                       # fig 3 + fig 4
    "abl_pathway", "abl_target", "abl_disease", "abl_admet", "abl_mdt",  # fig 4
]
STRATA_RUN = "abl_mdtpa"          # seen/unseen panel model

OUT = Path(__file__).parent / "figure_cis.csv"


def metrics_row(key: str, sub: pd.DataFrame, score_col: str) -> dict:
    def stat_fn(s):
        single = s["label"].nunique() < 2
        return {"roc": float("nan") if single else roc_auc_score(s["label"], s[score_col]),
                "pr": float("nan") if single else average_precision_score(s["label"], s[score_col])}

    point = stat_fn(sub)
    ci = cluster_bootstrap_rows(sub, stat_fn)
    return {"key": key,
            "roc_auc": point["roc"], "roc_lo": ci["roc"][0], "roc_hi": ci["roc"][1],
            "pr_auc": point["pr"], "pr_lo": ci["pr"][0], "pr_hi": ci["pr"][1]}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT,
                    help="where to write the CI table (default: the frozen figure_cis.csv)")
    out = ap.parse_args().out

    df = load_preds(RUNS_NEEDED)
    rows = [metrics_row(e, df, e) for e in RUNS_NEEDED]

    lookup = seen_lookup(pd.read_parquet(DATASET), "dsm")
    seen = df["example_id"].map(lookup)
    assert seen.notna().all(), "some test rows missing from the dataset seen-lookup"
    rows.append(metrics_row("seen", df[seen], STRATA_RUN))
    rows.append(metrics_row("unseen", df[~seen], STRATA_RUN))

    res = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
