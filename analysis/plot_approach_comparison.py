"""Bar plot of pooled within-drug AUROC (95% drug-cluster bootstrap CI) for each approach.

Values are copied from the saved results:
  * txgnn_comparison/results.csv (TxGNN = weak mask: pair's own edges removed; 146 drugs / 785 comparisons; TxGNN-covered subset)
  * pairwise_ranking/results_table.md and reranker/results_table.md (212 drugs / 1,721 pairs)
The two groups are on different drug sets, so each gets its own panel with its own "Current" bar.
Run: uv run python analysis/plot_approach_comparison.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (label, auc, ci_low, ci_high)
PANELS = {
    "TxGNN-covered subset\n(146 drugs, 785 comparisons)": [
        ("Current", 0.709, 0.644, 0.774),
        ("TxGNN", 0.687, 0.603, 0.749),
        ("Fine-tuned TxGNN", 0.662, 0.580, 0.738),
    ],
    "Full test set\n(212 drugs, 1,721 pairs)": [
        ("Current", 0.677, 0.618, 0.738),
        ("Pairwise ranking", 0.677, 0.606, 0.744),
        ("Learned re-ranking", 0.670, 0.614, 0.729),
    ],
}
COLORS = {"Current": "#4c78a8"}
DEFAULT = "#9aa5b1"

fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True, gridspec_kw={"width_ratios": [1, 1]})
for ax, (title, rows) in zip(axes, PANELS.items()):
    labels = [r[0] for r in rows]
    aucs = [r[1] for r in rows]
    err = [[r[1] - r[2] for r in rows], [r[3] - r[1] for r in rows]]
    ax.bar(labels, aucs, yerr=err, capsize=5, color=[COLORS.get(l, DEFAULT) for l in labels],
           error_kw={"elinewidth": 1.5, "ecolor": "black"})
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    for i, a in enumerate(aucs):
        ax.text(i, 0.505, f"{a:.3f}", ha="center", va="bottom", fontsize=9, color="white")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Approach")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Within-drug AUROC (95% CI)")
axes[0].set_ylim(0.45, 0.85)
fig.suptitle("Disease-selection performance by approach (dashed line = chance)")
fig.tight_layout()
out = Path(__file__).parent / "approach_comparison.png"
fig.savefig(out, dpi=200)
print(out)
