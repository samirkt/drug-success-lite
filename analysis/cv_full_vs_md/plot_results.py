"""Plotting plugin: CV ROC-AUC / PR-AUC, full model vs molecule+disease. See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Cross-validation: full model vs molecule+disease (ROC / PR)"
DESCRIPTION = (
    "Out-of-fold ROC-AUC and PR-AUC on all 14,134 rows (10 repeats of 5-fold CV, repro training recipe); bars are the median "
    "over repeats and error bars the median 95% drug-cluster CI. Left: unseen-drug CV (drug-grouped folds). Right: random row-level CV "
    "(about 12% of held-out rows are unseen drugs; includes twin-row leakage). Pooled full minus molecule+disease (paired CI): unseen-drug ROC +0.018 [+0.009, +0.026], PR +0.021 [+0.011, +0.030]; "
    "random-row ROC +0.007 [+0.003, +0.012], PR +0.001 [-0.007, +0.009] (spans 0)."
)

LABELS = {"md": "molecule+disease", "full": "full", "prior": "disease prior"}


def plot():
    s = pd.read_csv(HERE / "summary.csv")
    s = s[s.subset == "all"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, (design, title) in zip(axes, [("unseen_drug_grouped", "Unseen-drug CV (drug-grouped folds)"),
                                          ("random_row", "Random row-level CV (~12% unseen drugs)")]):
        d = s[s.design == design].copy()
        d["kind"] = d.model.str.split("_").str[0]
        kinds = [k for k in ("md", "full", "prior") if k in set(d.kind)]
        series = {}
        for metric, name in (("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")):
            g = d[d.metric == metric].set_index("kind").loc[kinds]
            series[name] = (g["median"], g["median_ci_lo"], g["median_ci_hi"])
        pk.grouped_bar_ci(ax, [LABELS[k] for k in kinds], series, colors=[pk.BLUE, pk.ORANGE],
                          ylabel="AUC (median over 10 repeats, 95% cluster CI)", ylim=(0, 0.95), annotate=True)
        ax.set_title(title)
    return pk.finish(fig, TITLE, DESCRIPTION)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
