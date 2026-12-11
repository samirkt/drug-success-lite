#!/usr/bin/env python3
"""Draw the selection curves from curves.csv and curves_2020_2021.csv (written by run.py), and grouped bar charts at
a few thresholds with significance brackets from comparisons{,_2020_2021}.csv.

    uv run python paper_figures/selection_curve/plot.py
    # writes selection_curve{,_2020_2021}.{png,pdf,svg} and selection_bars{,_2020_2021}.{png,pdf,svg}
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, PercentFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "analysis"))
import plotkit as pk  # noqa: E402

STYLE = {  # method -> (color, linestyle, linewidth, zorder); legend order = dict order
    "full": (pk.BLUE, "-", 2.2, 6),
    "md": (pk.AQUA, "-", 1.8, 5),
    "combined": (pk.PURPLE, "-", 1.6, 4),
    "drug_rate": (pk.ORANGE, "-", 1.6, 3),
    "disease": (pk.GOLD, "-", 1.6, 2),
    "random": (pk.GREY, "--", 1.4, 1),
}


def plot(suffix: str = "") -> plt.Figure:
    cur = pd.read_csv(HERE / f"curves{suffix}.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.grid(axis="x", visible=False)

    for m, (color, ls, lw, z) in STYLE.items():
        d = cur[cur["method"] == m]
        if m != "random":
            ax.fill_between(d["pct_selected"], d["lo"], d["hi"], color=color, alpha=0.08, lw=0, zorder=z - 0.5)
        ax.plot(d["pct_selected"], d["approval_rate"], color=color, ls=ls, lw=lw, zorder=z,
                label=d["label"].iloc[0], solid_capstyle="round")

    base = cur.loc[(cur["method"] == "random") & (cur["pct_selected"] == 100), "approval_rate"].iloc[0]
    ax.text(99, base - 0.015, f"Overall approval rate {base:.1%} (all curves meet here at 100%)",
            color=pk.MUTED, fontsize=7.8, ha="right", va="top")

    ax.set_xlim(0, 100.5)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Programs selected (top % by each method's score)")
    ax.set_ylabel("FDA approval rate among selected programs")
    pk.legend(ax, ncol=3)
    ax.set_title(ax.get_title(), pad=6 + 15 * 2)
    fig.tight_layout()
    return fig


THRESHOLDS = [5, 10, 20, 50]  # must match run.THRESHOLDS
MODELS = ["full", "md"]
BAR_BASELINES = ["txgnn", "drug_rate", "disease"]  # combined rate left out of the bars for now
BAR_LABELS = {"full": "Our model (full)", "md": "Our model (molecule + disease)", "txgnn": "TxGNN",
              "drug_rate": "Historical drug rate", "disease": "Historical disease rate"}
BAR_COLORS = {**{m: v[0] for m, v in STYLE.items()}, "txgnn": "#b0486f"}  # TxGNN as in paper_figures/brier_score
def sig_p(p: float, n_boot: int = 1000) -> float:
    """Unadjusted bootstrap p for the stars, floored at the smallest value 1,000 draws can resolve (~0.002):
    2 * k / n becomes 2 * (1 + k) / (n + 1), so a p of 0 is not drawn as p < 0.001."""
    return min(1.0, (p * n_boot + 2) / (n_boot + 1))


COHORT_TITLE = {"": "1,564 held-out programs TxGNN can score (start 2020 or later)",
                "_2020_2021": "878 held-out programs TxGNN can score, started in 2020-2021"}


def plot_bars(suffix: str = "") -> plt.Figure:
    """Bars on the programs TxGNN can score (curves_txgnn*.csv), every method ranked within them."""
    cur = pd.read_csv(HERE / f"curves_txgnn{suffix}.csv")
    comp = pd.read_csv(HERE / f"comparisons_txgnn{suffix}.csv")
    assert sorted(comp["pct_selected"].unique()) == THRESHOLDS, "rerun run.py"
    cur = cur[cur["pct_selected"].isin(THRESHOLDS)].set_index(["method", "pct_selected"]).sort_index()
    sel = MODELS + BAR_BASELINES
    series = {BAR_LABELS[m]: tuple(cur.loc[[(m, t) for t in THRESHOLDS], c].to_numpy() for c in ("approval_rate", "lo", "hi"))
              for m in sel}

    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    ax.grid(axis="x", visible=False)
    pos = pk.grouped_bar_ci(ax, [f"Top {t}%" for t in THRESHOLDS], series, colors=[BAR_COLORS[m] for m in sel],
                            ylim=(0, 1.0), show_legend=False, width=0.84)
    pos = {m: pos[BAR_LABELS[m]] for m in sel}
    base = cur.loc[("random", THRESHOLDS[0]), "approval_rate"]  # random = overall rate at every threshold
    pk.ref_line(ax, base, f"Random selection ({base:.1%})")

    # per group: brackets from the full model to each baseline only (the molecule + disease ablation's comparisons
    # are in comparisons_txgnn*.csv but not drawn), shortest spans at the bottom
    pairs = [("full", b) for b in BAR_BASELINES]
    step = 0.05
    for g, t in enumerate(THRESHOLDS):
        top = max(cur.loc[(m, t), "hi"] for m in sel)
        items = []
        for m, b in pairs:
            r = pk.row(comp, model=m, baseline=b, pct_selected=t)
            items.append((pos[m][g], pos[b][g], pk.stars(sig_p(r["p"]))))
        pk.sig_brackets(ax, items, y0=top + 0.035, step=step, fontsize=7.5)

    ax.yaxis.set_major_locator(FixedLocator(np.arange(0, 1.01, 0.2)))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Programs selected (top % by each method's score)")
    ax.set_ylabel("FDA approval rate among selected programs")
    ax.set_title(COHORT_TITLE[suffix], fontsize=10)
    pk.legend(ax, ncol=3)
    ax.set_title(ax.get_title(), pad=6 + 15 * 2)
    fig.text(0.5, 0.0, f"Bars: 95% CI (drug-cluster bootstrap, 1,000 resamples). Brackets: our full model vs. TxGNN or a "
             f"historical rate; * p < 0.05, ** p < 0.01,\nn.s. not significant (two-sided paired bootstrap, "
             "unadjusted)", ha="center", va="top", fontsize=7.8, color=pk.MUTED)
    fig.tight_layout()
    return fig


def save(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf", "svg"):
        out = HERE / f"{stem}.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None, bbox_inches="tight")
        print(out)
    plt.close(fig)


def main() -> None:
    for suffix in ("", "_2020_2021"):
        save(plot(suffix), f"selection_curve{suffix}")
        save(plot_bars(suffix), f"selection_bars{suffix}")


if __name__ == "__main__":
    main()
