"""Plotting plugin: top-1 indication hit rate by selector. See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Selection simulation: does the model pick an approved indication?"
DESCRIPTION = (
    "For each of 212 eligible drugs, each selector picks its top-scored indication; bar = share of drugs where that "
    "indication was approved. Random = analytic per-drug n_approved / n_indications. Error bars: 95% drug-cluster "
    "bootstrap CI. The full model beats disease-only, molecule-only and random (paired deltas exclude 0); its edge over molecule+disease (+1.4 pp [-4.3, +6.6]) includes 0."
)
COLORS = {"full model": pk.BLUE, "molecule + disease": pk.AQUA, "disease only": pk.ORANGE,
          "molecule only": pk.PURPLE, "random": pk.GREY}


def plot():
    df = pd.read_csv(HERE / "results.csv")
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    pk.bar_ci(ax, df["selector"].tolist(), df["top1_hit_rate"], df["lo"], df["hi"],
              colors=[COLORS.get(s, pk.GREY) for s in df["selector"]], fmt="{:.1%}",
              ylabel="Top-1 hit rate (95% CI)", ylim=(0, 0.85))
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Selector")
    return pk.finish(fig, TITLE, DESCRIPTION, wrap=125)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
