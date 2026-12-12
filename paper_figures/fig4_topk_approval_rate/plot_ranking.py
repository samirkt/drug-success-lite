#!/usr/bin/env python3
"""Figure 4b: overall within-drug ranking performance (reads ranking_metrics.csv from run_ranking.py).

Horizontal dot plot: within-drug ROC-AUC, MAP and MRR per method with 95% drug-cluster bootstrap CIs; the expected
value under random ranking is a dashed segment across each metric group. Colors and labels match Fig 4a (plot.py).

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/fig4_topk_approval_rate/plot_ranking.py   # fig4b_ranking_metrics.{svg,png}
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "analysis"))
import plotkit as pk  # noqa: E402

_spec = importlib.util.spec_from_file_location("fig4_plot", HERE / "plot.py")
p4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p4)

ORDER = [p4.FULL, p4.MD, p4.TX, p4.BR]  # same order as the 4a bars
METRICS = {"auc": "Within-drug\nROC-AUC", "ap": "Mean average\nprecision (MAP)", "rr": "Mean reciprocal\nrank (MRR)"}
ROW = 0.17  # vertical spacing between methods within a group


def main() -> None:
    res = pd.read_csv(HERE / "ranking_metrics.csv").set_index(["metric", "method"])
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    offsets = [(len(ORDER) - 1) / 2 * ROW - i * ROW for i in range(len(ORDER))]
    for g, metric in enumerate(METRICS):
        y0 = len(METRICS) - 1 - g  # first metric at the top
        for m, dy in zip(ORDER, offsets):
            r = res.loc[(metric, m)]
            color = p4.STYLE[m][1]
            ax.errorbar(r["estimate"], y0 + dy, xerr=[[r["estimate"] - r["lo"]], [r["hi"] - r["estimate"]]],
                        fmt="o", ms=5.5, color=color, ecolor=color, elinewidth=1.4, capsize=2.5, zorder=3,
                        label=p4.BAR_LABELS[m] if g == 0 else None)
        rnd = res.loc[(metric, p4.RND), "estimate"]
        half = (len(ORDER) - 1) / 2 * ROW + 0.12
        ax.plot([rnd, rnd], [y0 - half, y0 + half], color=pk.MUTED, ls="--", lw=1.1, zorder=2,
                label="Random ranking" if g == 0 else None)
    ax.set_yticks(range(len(METRICS)))
    ax.set_yticklabels([METRICS[k] for k in reversed(METRICS)])
    ax.set_ylim(-0.55, len(METRICS) - 0.45)
    ax.set_xlim(0.45, 0.75)
    ax.set_xlabel("Score (mean over drugs; 95% CI)")
    ax.set_title("Overall ranking of diseases within each drug", fontsize=10)
    h, lab = ax.get_legend_handles_labels()
    h, lab = h[1:] + h[:1], lab[1:] + lab[:1]  # methods first, random last
    ax.legend(h, lab, loc="upper left", bbox_to_anchor=(-0.02, -0.15), ncol=2, fontsize=8, frameon=False)
    for ext in ("svg", "png"):
        out = HERE / f"fig4b_ranking_metrics.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None, bbox_inches="tight")
        print(out.relative_to(HERE))
    plt.close(fig)


if __name__ == "__main__":
    main()
