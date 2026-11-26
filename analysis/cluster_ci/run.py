#!/usr/bin/env python3
"""Drug-cluster bootstrap CIs for the main test-set metrics (reviewer response).

The published Table-2 ROC/PR CIs bootstrap the 2,637 held-out rows i.i.d.
(dsm/evaluate.py), but the rows cluster into 1,137 drugs. This recomputes the
CIs by resampling drugs (clusters) with replacement, and reports paired
drug-cluster deltas vs the full model for valid model-comparison statements.

    uv run python analysis/cluster_ci/run.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import RUNS, cluster_bootstrap_rows, load_preds

# ── config (edit freely) ─────────────────────────────────────────────────────
MODELS = {                       # display label -> run name
    "ChemAP (transfer)":  "chemap_di_2019",
    "HINT adapted":       "hint_di_2019",
    "molecule only":      "abl_molecule",
    "molecule + disease": "abl_md",
    "full model":         "abl_mdtpa",
}
REFERENCE = "abl_mdtpa"          # paired deltas computed against this one

OUT = Path(__file__).parent / "results.csv"


def published_overall(df: pd.DataFrame, e: str) -> dict:
    """Row-iid bootstrap CIs (1,000 resamples, percentile, seed 0) as in dsm/evaluate.py. Read from the run's
    metrics.json when it carries them (HINT/ChemAP, the original runs); the released repro models' metrics.json
    has point estimates only, so recompute the same row-level bootstrap from their predictions."""
    o = json.loads((RUNS / e / "metrics.json").read_text())["overall"]
    if "roc_auc_lo" in o:
        return o
    rng = np.random.default_rng(0)
    y, s = df["label"].to_numpy(), df[e].to_numpy()
    roc, pr = [], []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        roc.append(roc_auc_score(y[i], s[i]))
        pr.append(average_precision_score(y[i], s[i]))
    return {**o, "roc_auc_lo": float(np.quantile(roc, 0.025)), "roc_auc_hi": float(np.quantile(roc, 0.975)),
            "pr_auc_lo": float(np.quantile(pr, 0.025)), "pr_auc_hi": float(np.quantile(pr, 0.975))}


def main() -> None:
    df = load_preds(MODELS.values())

    def stat_fn(s):
        single = s["label"].nunique() < 2
        out = {}
        for e in MODELS.values():
            out[f"roc:{e}"] = float("nan") if single else roc_auc_score(s["label"], s[e])
            out[f"pr:{e}"] = float("nan") if single else average_precision_score(s["label"], s[e])
        for e in MODELS.values():
            if e != REFERENCE:
                out[f"droc:{e}"] = out[f"roc:{REFERENCE}"] - out[f"roc:{e}"]
                out[f"dpr:{e}"] = out[f"pr:{REFERENCE}"] - out[f"pr:{e}"]
        return out

    point = stat_fn(df)
    ci = cluster_bootstrap_rows(df, stat_fn)

    rows = []
    for label, e in MODELS.items():
        pub = published_overall(df, e)
        nan2 = (float("nan"),) * 2
        rows.append({
            "model": label, "run": e,
            "roc_auc": point[f"roc:{e}"],
            "roc_iid_lo": pub["roc_auc_lo"], "roc_iid_hi": pub["roc_auc_hi"],
            "roc_cluster_lo": ci[f"roc:{e}"][0], "roc_cluster_hi": ci[f"roc:{e}"][1],
            "roc_width_ratio": (ci[f"roc:{e}"][1] - ci[f"roc:{e}"][0])
                               / (pub["roc_auc_hi"] - pub["roc_auc_lo"]),
            "pr_auc": point[f"pr:{e}"],
            "pr_iid_lo": pub["pr_auc_lo"], "pr_iid_hi": pub["pr_auc_hi"],
            "pr_cluster_lo": ci[f"pr:{e}"][0], "pr_cluster_hi": ci[f"pr:{e}"][1],
            "pr_width_ratio": (ci[f"pr:{e}"][1] - ci[f"pr:{e}"][0])
                              / (pub["pr_auc_hi"] - pub["pr_auc_lo"]),
            "d_roc_vs_ref": point.get(f"droc:{e}", float("nan")),
            "d_roc_lo": ci.get(f"droc:{e}", nan2)[0], "d_roc_hi": ci.get(f"droc:{e}", nan2)[1],
            "d_pr_vs_ref": point.get(f"dpr:{e}", float("nan")),
            "d_pr_lo": ci.get(f"dpr:{e}", nan2)[0], "d_pr_hi": ci.get(f"dpr:{e}", nan2)[1],
        })
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)
    with pd.option_context("display.width", 250):
        print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nreference = {REFERENCE}; wrote {OUT}")


if __name__ == "__main__":
    main()
