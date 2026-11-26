"""Plotting plugin: compact / TxGNN-fused feature sets vs baseline A (fixed-hyperparameter run). See analysis/plotkit.py.

Reads significance.csv from compact_fixed.py; the superseded results.csv (per-model tuning) is ignored.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "TxGNN compact: do compressed or TxGNN-fused features beat our baseline?"
DESCRIPTION = (
    "Difference vs baseline A (our 100 features) on the TxGNN-covered set (146 drugs). B32 = ours compressed to 32 dims; "
    "C = ours + TxGNN embeddings (PCA-32 / PCA-50 / raw); T = TxGNN embeddings only. Error bars: 95% drug-cluster bootstrap CI; "
    "* = significant after Holm adjustment across all tests. No variant beats A; only T32's ROC-AUC loss survives Holm."
)
MODELS = ["B32", "C32", "C50", "C_raw", "T32", "T50", "T_raw"]
METRICS = [("wd", "within-drug AUROC"), ("roc", "ROC-AUC")]


def plot():
    df = pd.read_csv(HERE / "significance.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    for ax, (m, ttl) in zip(axes, METRICS):
        rr = [pk.row(df, model=x, metric=m) for x in MODELS]
        colors = [pk.GREY if x.startswith("B") else pk.AQUA if x.startswith("C") else pk.ORANGE for x in MODELS]
        pk.bar_ci(ax, MODELS, [r["diff"] for r in rr], [r["lo"] for r in rr], [r["hi"] for r in rr],
                  colors=colors, ref=0.0, ylabel="Model − A (95% CI)", annotate=False)
        for i, r in enumerate(rr):
            if r["p_holm_all"] < 0.05:
                ax.text(i, r["lo"] - 0.006, "*", ha="center", va="top", fontsize=14, color=pk.INK)
        ax.set_title(f"Δ {ttl} vs A")
        ax.set_xlabel("Feature set")
    from matplotlib.patches import Patch
    pk.legend(axes[0], handles=[Patch(color=pk.GREY, label="ours compressed"), Patch(color=pk.AQUA, label="ours + TxGNN"),
                            Patch(color=pk.ORANGE, label="TxGNN only")])
    return pk.finish(fig, TITLE, DESCRIPTION)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
