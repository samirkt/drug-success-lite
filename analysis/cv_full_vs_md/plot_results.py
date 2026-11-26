"""Plotting plugin: CV ROC-AUC / PR-AUC, full model vs molecule+disease. See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Cross-validation: full model vs molecule+disease vs disease prior (ROC / PR)"
DESCRIPTION = (
    "Out-of-fold ROC-AUC and PR-AUC on all 14,134 rows (10 repeats of 5-fold CV, repro training recipe). Bars: metric "
    "per repeat averaged over the 10 repeats (pooled); error bars: 95% drug-cluster bootstrap CI with one drug resample "
    "shared by all models and repeats, so comparisons are paired. Disease prior = training-fold approval rate of the "
    "identical ICD set (pseudocount 10). Left: unseen-drug CV (drug-grouped folds). Right: random row-level CV (about "
    "12% of held-out rows are unseen drugs; includes twin-row leakage, so an upper bound). Brackets: two-sided paired "
    "bootstrap p (* < 0.05, ** < 0.01, *** < 0.001; 1,000 resamples resolve p to about 0.002), unadjusted; "
    "n.s. = p >= 0.05."
)

KINDS = {"md": "molecule+disease", "full": "full", "prior": "disease prior"}
COLORS = [pk.AQUA, pk.BLUE, pk.GREY]
METRICS = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}
BRACKETS = [("full", "md"), ("full", "prior"), ("md", "prior")]   # adjacent pairs first, long span on top


def plot():
    s = pd.read_csv(HERE / "pooled.csv")
    s = s[s.subset == "all"].assign(kind=lambda d: d.model.str.split("_").str[0])
    c = pd.read_csv(HERE / "pooled_comparisons.csv")
    c = c[c.subset == "all"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    for ax, (design, title) in zip(axes, [("unseen_drug_grouped", "Unseen-drug CV (drug-grouped folds)"),
                                          ("random_row", "Random row-level CV (~12% unseen drugs)")]):
        d = s[s.design == design]
        series = {}
        for k, name in KINDS.items():
            g = d[d.kind == k].set_index("metric").loc[list(METRICS)]
            series[name] = (g["estimate"].to_numpy(), g["lo"].to_numpy(), g["hi"].to_numpy())
        xs = pk.grouped_bar_ci(ax, list(METRICS.values()), series, colors=COLORS, ylim=(0, 1.0), annotate=True,
                               ylabel="AUC (mean over 10 repeats, 95% cluster CI)", show_legend=False)
        pk.legend(ax, ncol=3)
        for j, metric in enumerate(METRICS):
            items = []
            for a, b in BRACKETS:
                r = c[(c.design == design) & (c.metric == metric) & (c.model == a) & (c.reference == b)].iloc[0]
                items.append((xs[KINDS[a]][j], xs[KINDS[b]][j], pk.stars(r.p_boot_two_sided)))
            top = max(series[n][2][j] for n in series)
            pk.sig_brackets(ax, items, y0=top + 0.065, step=0.055)
        ax.set_title(title)
    return pk.finish(fig, TITLE, DESCRIPTION)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
