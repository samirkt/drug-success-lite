"""Plotting plugin: pairwise-ranking losses and learned re-ranking vs the classifier. See analysis/plotkit.py.

Covers both pairwise_ranking/results.csv and pairwise_ranking/reranker/results.csv.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Pairwise ranking: do ranking losses or re-ranking beat the classifier?"
DESCRIPTION = (
    "Within-drug AUROC (left) and overall ROC-AUC (right) on the temporal test set (212 drugs / 1,721 pairs). "
    "abl_md = served molecule+disease classifier; others are means over seeds. Error bars: 95% drug-cluster bootstrap CI. "
    "No ranking objective beats abl_md on within-drug AUROC (xgb_rank Δ −0.000), and ranking losses cost overall ROC-AUC."
)
LABELS = {"abl_md": "abl_md\n(served)", "xgb_clf": "XGB\nclassifier", "xgb_rank": "XGB\npairwise rank",
          "mlp_bce": "MLP\nBCE", "mlp_pair": "MLP\npairwise", "mlp_combo": "MLP\nBCE+pair", "rerank": "learned\nre-rank"}


def plot():
    df = pd.read_csv(HERE / "results.csv")
    rr = pd.read_csv(HERE / "reranker" / "results.csv").set_index("metric")
    rows = [(c, r) for c, r in df.set_index("config").iterrows()]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, m, ttl in [(axes[0], "within_auc", "Within-drug AUROC"), (axes[1], "roc_auc", "Overall ROC-AUC")]:
        labels = [LABELS[c] for c, _ in rows] + [LABELS["rerank"]]
        est = [r[m] for _, r in rows] + [rr.loc[m, "rerank"]]
        lo = [r[f"{m}_lo"] for _, r in rows] + [rr.loc[m, "rerank_lo"]]
        hi = [r[f"{m}_hi"] for _, r in rows] + [rr.loc[m, "rerank_hi"]]
        colors = [pk.BLUE] + [pk.GREY] * (len(labels) - 1)
        pk.bar_ci(ax, labels, est, lo, hi, colors=colors, ref=0.5, ref_label="chance", ylim=(0.45, 0.85),
                  ylabel=f"{ttl} (95% CI)")
        ax.axhline(est[0], color=pk.BLUE, lw=0.8, ls=":", label="abl_md level")
        ax.set_title(ttl)
        pk.legend(ax)
        ax.tick_params(axis="x", labelsize=7.5)
    return pk.finish(fig, TITLE, DESCRIPTION)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
