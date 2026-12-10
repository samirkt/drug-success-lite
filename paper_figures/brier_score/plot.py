#!/usr/bin/env python3
"""Figure: Brier scores of calibrated models vs baselines, programs starting 2020-2021 only.

Reads analysis/brier_comparison/{results,comparisons}.csv (run that analysis first).

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/brier_score/plot.py    # brier_score_2020_2021.{png,pdf,svg}
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent.parent / "analysis"
sys.path.insert(0, str(ANALYSIS))
import plotkit as pk  # noqa: E402

WINDOW = "2020-2021"
MODELS = ["full", "md"]
STYLE = {  # method -> (label, color); colors follow paper_figures/selection_curve
    "full": ("Our model\n(full)", pk.BLUE),
    "md": ("Our model\n(molecule +\ndisease)", pk.AQUA),
    "combined": ("Historical\ncombined\nrate", pk.PURPLE),
    "drug_rate": ("Historical\ndrug\nrate", pk.ORANGE),
    "disease": ("Historical\ndisease\nrate", pk.GOLD),
    "txgnn": ("TxGNN", "#b0486f"),
}
PANELS = [  # cohort, title, baselines tested, (programs, drugs, approved)
    ("all", "a  All programs", ["combined", "drug_rate", "disease"], (1486, 798, 210)),
    ("txgnn_covered", "b  Programs TxGNN can score", ["txgnn"], (878, 512, 126)),
]

FOOTNOTE = ("* p < 0.05, ** p < 0.01, *** p < 0.001 (two-sided paired drug-cluster bootstrap, "
            "Holm-adjusted over the 8 comparisons shown)")


def plot() -> plt.Figure:
    L = pd.read_csv(ANALYSIS / "brier_comparison" / "results.csv").query("window == @WINDOW")
    K = pd.read_csv(ANALYSIS / "brier_comparison" / "comparisons.csv").query("window == @WINDOW")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True, gridspec_kw={"width_ratios": [5, 3.6]})
    for ax, (cohort, title, tested, expected) in zip(axes, PANELS):
        lv = L[L["cohort"] == cohort].set_index("method")
        size = tuple(int(lv[c].iloc[0]) for c in ("n_programs", "n_drugs", "n_approved"))
        assert size == expected, (cohort, size)
        sel = [m for m in STYLE if m in MODELS + tested]
        d = lv.loc[sel]
        pk.bar_ci(ax, [STYLE[m][0] for m in sel], d["brier"], d["lo"], d["hi"],
                  colors=[STYLE[m][1] for m in sel], ylim=(0, 0.285), annotate=False)
        for i, m in enumerate(sel):  # at the bar base, clear of the dashed line and the intervals
            ax.text(i, 0.006, f"{d.loc[m, 'brier']:.3f}", ha="center", va="bottom", fontsize=8.5, color=pk.INK,
                    fontweight="semibold", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        ref = lv.loc["constant", "brier"]
        pk.ref_line(ax, ref)
        items = []
        for b in tested:
            for m in MODELS:
                r = pk.row(K[K["cohort"] == cohort], model=m, baseline=b)
                assert r["primary"] and pd.notna(r["p_holm"])
                items.append((sel.index(m), sel.index(b), pk.stars(r["p_holm"])))
        pk.sig_brackets(ax, items, y0=float(d["hi"].max()) + 0.022, step=0.02)
        ax.set_title(f"{title} (n = {size[0]:,}; {size[2] / size[0]:.1%} approved)", loc="left")
        ax.tick_params(axis="x", labelsize=7.8)
    axes[0].set_ylabel("Brier score (lower is better)")
    axes[1].tick_params(axis="y", labelleft=True)
    fig.legend(handles=[plt.Line2D([], [], color=pk.MUTED, ls="--", lw=1,
                                  label="Same prediction for every program (training approval rate)")],
               loc="lower center", bbox_to_anchor=(0.5, 0.045), fontsize=8, frameon=False)
    fig.text(0.5, 0.015, FOOTNOTE, ha="center", va="bottom", fontsize=8, color=pk.MUTED)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig


def main() -> None:
    fig = plot()
    for ext in ("png", "pdf", "svg"):
        out = HERE / f"brier_score_2020_2021.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None, bbox_inches="tight")
        print(out)
    plt.close(fig)


if __name__ == "__main__":
    main()
