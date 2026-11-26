"""Plotting plugin: seen − unseen gap and unseen − prior by architecture. See analysis/plotkit.py.

A simple bar summary of summary_full.csv; the detailed figures stay in plot.py.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Architecture gap: is the seen/unseen drug gap specific to XGBoost?"
DESCRIPTION = (
    "Drug-grouped CV × 10 repeats. Bar = median pooled within-drug AUROC difference; error bars = median of the per-repeat "
    "95% drug-cluster bootstrap CIs; k/10 = repeats whose CI excludes 0. Left: seen (twins purged) − unseen on paired comparisons. "
    "Right: unseen − disease prior. RF shows a gap like XGBoost's, logistic regression almost none; no architecture beats the prior on unseen drugs."
)
ARCH = [("xgb", "XGBoost"), ("rf", "random forest"), ("logreg", "logistic\nregression")]
FEAT = [("md", "molecule + disease"), ("full", "full features")]


def _panel(ax, df, basis, metric_fmt, ylabel, title):
    series, ks = {}, {}
    for f, flbl in FEAT:
        rr = [pk.row(df, basis=basis, metric=metric_fmt.format(a=a, f=f)) for a, _ in ARCH]
        series[flbl] = ([r["median"] for r in rr], [r["median_ci_lo"] for r in rr], [r["median_ci_hi"] for r in rr])
        ks[flbl] = [(r["ci_excludes_0_pos"], r["ci_excludes_0_neg"]) for r in rr]
    pk.grouped_bar_ci(ax, [lbl for _, lbl in ARCH], series, colors=[pk.BLUE, pk.ORANGE], ref=0.0, ylabel=ylabel)
    ylo, yhi = ax.get_ylim()
    for i, flbl in enumerate(series):
        for j, (pos, neg) in enumerate(ks[flbl]):
            x = j - 0.4 + 0.4 * (i + 0.5)
            k = int(pos) if series[flbl][0][j] >= 0 else int(neg)
            ax.text(x, yhi - 0.03 * (yhi - ylo), f"{k}/10", ha="center", va="top", fontsize=7, color=pk.MUTED)
    ax.set_title(title)


def plot():
    df = pd.read_csv(HERE / "summary_full.csv")
    df = df[df["subset"] == "all"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    _panel(a1, df, "paired", "{a}_{f}_seenp-{a}_{f}_unseen", "Seen (purged) − unseen (95% CI)",
           "Seen − unseen gap (paired comparisons)")
    _panel(a2, df, "all", "{a}_{f}_unseen-prior_unseen", "Unseen − disease prior (95% CI)",
           "Unseen drugs vs disease prior")
    pk.legend(a2)
    return pk.finish(fig, TITLE, DESCRIPTION)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
