"""Plotting plugin: ROC/PR on cumulatively mature test subsets. See analysis/plotkit.py.

Line plot rather than bars: the result is a trend across start-year cutoffs.
counts_by_year.csv is deliberately not used (its pct_ongoing column is halved by a bug in run.py).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Outcome maturity: is performance robust to censoring of recent programs?"
DESCRIPTION = (
    "ROC-AUC and PR-AUC on test subsets restricted to program start year ≤ cutoff (2026 = full test set). "
    "Error bars: 95% drug-cluster bootstrap CI; points are offset horizontally for readability. ROC-AUC is stable or "
    "higher on mature subsets and molecule+disease stays within 0.01 of the full model (ahead on ROC at every cutoff; PR-AUC order swaps at early cutoffs, within CIs); "
    "PR-AUC falls in line with the base rate (dashed)."
)
ORDER = ["full model", "molecule + disease", "molecule only", "HINT adapted", "ChemAP (transfer)"]
COLORS = dict(zip(ORDER, [pk.BLUE, pk.AQUA, pk.PURPLE, pk.ORANGE, pk.GREY]))


def plot():
    df = pd.read_csv(HERE / "results.csv")
    years = sorted(df["max_start_year"].unique())
    x = np.arange(len(years))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, m, title in [(axes[0], "roc", "ROC-AUC"), (axes[1], "pr", "PR-AUC")]:
        for i, model in enumerate(ORDER):
            g = df[df["model"] == model].set_index("max_start_year").loc[years]
            off = (i - 2) * 0.07
            est = g[f"{m}_auc"].to_numpy()
            yerr = [est - g[f"{m}_lo"].to_numpy(), g[f"{m}_hi"].to_numpy() - est]
            ax.errorbar(x + off, est, yerr=yerr, marker="o", ms=4, lw=1.4, capsize=3, color=COLORS[model], label=model)
        if m == "roc":
            pk.ref_line(ax, 0.5, "chance")
        else:
            base = df.drop_duplicates("max_start_year").set_index("max_start_year").loc[years, "base_rate"]
            ax.plot(x, base.to_numpy(), ls="--", color=pk.MUTED, lw=1, label="base rate (chance PR-AUC)")
        n = df.drop_duplicates("max_start_year").set_index("max_start_year").loc[years, "n"]
        ax.set_xticks(x, [(f"≤{y}" if y != 2026 else "all (≤2026)") + f"\nn={ni:,}" for y, ni in zip(years, n)])
        ax.set_xlabel("Max program start year")
        ax.set_ylabel(f"{title} (95% CI)")
        ax.set_title(title)
    pk.legend(axes[0], ncol=3)
    pk.legend(axes[1], ncol=3)
    return pk.finish(fig, TITLE, DESCRIPTION)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
