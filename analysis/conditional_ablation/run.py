#!/usr/bin/env python3
"""A. Conditional ablation — within-drug AUC per feature-ablated model.

Question: is disease-selection performance more than molecule quality or
general disease success propensity?

    uv run python analysis/conditional_ablation/run.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import cluster_bootstrap, load_preds, per_drug_stats, pooled_auc

# ── models under test (edit freely; names = runs/<name>/predictions.parquet) ──
MODELS = {                       # display label -> run name
    "molecule only":      "abl_molecule",
    "disease only":       "abl_disease",
    "molecule + disease": "abl_md",
    "full model":         "abl_mdtpa",
}
REFERENCE = "abl_mdtpa"          # deltas computed against this one

OUT = Path(__file__).parent / "results.csv"


def main() -> None:
    stats = per_drug_stats(load_preds(MODELS.values()), MODELS.values())
    n_drugs, n_pairs = len(stats), int(stats["pairs"].sum())

    def stat_fn(s):
        aucs = {e: pooled_auc(s, e) for e in MODELS.values()}
        return {**aucs, **{f"delta:{e}": aucs[REFERENCE] - aucs[e]
                           for e in MODELS.values() if e != REFERENCE}}

    point = stat_fn(stats)
    ci = cluster_bootstrap(stats, stat_fn)

    rows = []
    for label, e in MODELS.items():
        rows.append({
            "model": label, "run": e,
            "within_drug_auc": point[e], "auc_lo": ci[e][0], "auc_hi": ci[e][1],
            "n_drugs": n_drugs, "n_pairs": n_pairs,
            "delta_vs_reference": point.get(f"delta:{e}", float("nan")),
            "delta_lo": ci.get(f"delta:{e}", (float("nan"),) * 2)[0],
            "delta_hi": ci.get(f"delta:{e}", (float("nan"),) * 2)[1],
        })
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nreference = {REFERENCE}; wrote {OUT}")


if __name__ == "__main__":
    main()
