#!/usr/bin/env python3
"""C. Selection simulation — top-1 disease pick per drug, approval hit rate.

Question: does the signal actually improve the disease-selection decision?
For each eligible (mixed-outcome) drug, each selector picks its highest-scored
indication; a hit = that indication was actually approved. The random baseline
is the analytic expectation n_approved / n_indications per drug (no sampling
noise). Disease-only uses the disease-only model's scores rather than raw
historical base rates, which are computed over all splits and could leak test
labels.

    uv run python analysis/selection_simulation/run.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import cluster_bootstrap, load_preds, per_drug_stats

# ── selectors (edit freely; names = runs/<name>/predictions.parquet) ─────────
SELECTORS = {                    # display label -> run name
    "full model":         "abl_mdtpa",
    "molecule + disease": "abl_md",
    "disease only":       "abl_disease",
    "molecule only":      "abl_molecule",
}
REFERENCE = "abl_mdtpa"          # deltas computed against this one
# a "random" analytic baseline is always included

OUT = Path(__file__).parent / "results.csv"


def main() -> None:
    stats = per_drug_stats(load_preds(SELECTORS.values()), SELECTORS.values())
    n_drugs = len(stats)

    def stat_fn(s):
        rates = {e: float(s[f"hit:{e}"].mean()) for e in SELECTORS.values()}
        rates["random"] = float(s["random_hit"].mean())
        deltas = {f"delta:{k}": rates[REFERENCE] - rates[k]
                  for k in rates if k != REFERENCE}
        return {**rates, **deltas}

    point = stat_fn(stats)
    ci = cluster_bootstrap(stats, stat_fn)

    labels = {**{e: lab for lab, e in SELECTORS.items()}, "random": "random"}
    rows = []
    for key, label in labels.items():
        rows.append({
            "selector": label, "run": key,
            "top1_hit_rate": point[key], "lo": ci[key][0], "hi": ci[key][1],
            "n_drugs": n_drugs,
            "delta_vs_reference": point.get(f"delta:{key}", float("nan")),
            "delta_lo": ci.get(f"delta:{key}", (float("nan"),) * 2)[0],
            "delta_hi": ci.get(f"delta:{key}", (float("nan"),) * 2)[1],
        })
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nreference = {REFERENCE}; wrote {OUT}")


if __name__ == "__main__":
    main()
