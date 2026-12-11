#!/usr/bin/env python3
"""Figures: FDA approval rate among the top k diseases selected per drug (reads results.csv / comparisons.csv).
A line plot over k = 1..10, and grouped bars at a few k with significance brackets.

    uv run python paper_figures/fig4_topk_approval_rate/plot.py   # topk_approval_rate{,_bars}.{png,pdf}
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "analysis"))
import plotkit as pk  # noqa: E402

K_SHOW = 10
MD, FULL, TX, BR, RND = "molecule + disease", "full model", "TxGNN (weak mask)", "base rate (M=1)", "random"
STYLE = {  # selector: (label, color, linestyle, marker)
    FULL: ("Our model (full)", pk.BLUE, "-", "o"),
    MD: ("Our model (molecule + disease)", pk.AQUA, "-", "o"),
    TX: ("TxGNN", pk.ORANGE, "-", "s"),
    BR: ("Historical disease approval rate", pk.GREY, "-", "D"),
    RND: ("Random selection", pk.GREY, "--", None),
}


K_BARS = [1, 2, 3, 5]
BAR_LABELS = {FULL: "Our model (full)", MD: "Our model (molecule + disease)", TX: "TxGNN",
              BR: "Historical disease approval rate"}


def sig_p(p: float, n_boot: int = 1000) -> float:
    """Unadjusted bootstrap p for the stars, floored at the smallest value 1,000 draws can resolve (~0.002):
    2 * k / n becomes 2 * (1 + k) / (n + 1), so a p of 0 is not drawn as p < 0.001."""
    return min(1.0, (p * n_boot + 2) / (n_boot + 1))


def plot_bars() -> plt.Figure:
    """Grouped bars at K_BARS. Brackets: the full model vs. TxGNN and vs. the historical rate (the molecule + disease
    ablation's comparisons are in comparisons.csv but not drawn). The star key is a footnote; the methods go in the
    caption (README.md, "Draft caption (bar chart)")."""
    res = pd.read_csv(HERE / "results.csv")
    comp = pd.read_csv(HERE / "comparisons.csv")
    sel = [FULL, MD, TX, BR]
    refs = [TX, BR]

    def get(m, k):
        return pk.row(res, k=k, selector=m)

    series = {BAR_LABELS[m]: tuple(np.array([get(m, k)[c] * 100 for k in K_BARS]) for c in ("estimate", "lo", "hi"))
              for m in sel}
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    ax.grid(axis="x", visible=False)
    width = 0.82
    pos = pk.grouped_bar_ci(ax, [f"Best {k}\n{int(get(MD, k)['picks']):,} pairs" for k in K_BARS], series,
                            colors=[STYLE[m][1] for m in sel], ylim=(0, 75), show_legend=False, width=width)
    pos = {m: pos[BAR_LABELS[m]] for m in sel}
    for g, k in enumerate(K_BARS):  # random selection changes with k: a dashed segment across each group
        y = get(RND, k)["estimate"] * 100
        ax.plot([g - width / 2 - 0.03, g + width / 2 + 0.03], [y, y], color=pk.MUTED, ls="--", lw=1.1, zorder=3,
                label="Random selection" if g == 0 else None)

    # brackets: full model vs. each reference only, shortest span at the bottom
    for g, k in enumerate(K_BARS):
        top = max(get(m, k)["hi"] for m in sel) * 100
        items = [(pos[FULL][g], pos[r][g],
                  pk.stars(sig_p(pk.row(comp, k=k, kind="diff", selector=f"{FULL} - {r}")["p"]))) for r in refs]
        pk.sig_brackets(ax, items, y0=top + 2.0, step=3.2, fontsize=7.5)

    ax.set_ylim(0, 75)
    ax.set_yticks(range(0, 71, 10))
    ax.set_xlim(-0.5, len(K_BARS) - 0.5)
    ax.set_xlabel("Number of diseases selected per drug")
    ax.set_ylabel("Selected diseases achieving FDA approval (%)")
    ax.set_title("Which method best prioritizes diseases for a selected drug?", fontsize=11)
    leg = ax.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.95, edgecolor="none",
                    handlelength=1.6, borderaxespad=0.4)
    for t in leg.get_texts():
        if t.get_text() == BAR_LABELS[FULL]:
            t.set_fontweight("bold")
    fig.text(0.5, 0.0, "* p < 0.05, ** p < 0.01, n.s. not significant (two-sided paired bootstrap, unadjusted)",
             ha="center", va="top", fontsize=7.8, color=pk.MUTED)
    fig.tight_layout()
    return fig


def main() -> None:
    fig = plot_bars()
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"topk_approval_rate_bars.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", HERE / "topk_approval_rate_bars.png")
    plt.close(fig)

    res = pd.read_csv(HERE / "results.csv")
    res = res[res["k"] <= K_SHOW]

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for sel, (label, color, ls, marker) in STYLE.items():
        r = res[res["selector"] == sel].sort_values("k")
        k, est, lo, hi = r["k"], r["estimate"] * 100, r["lo"] * 100, r["hi"] * 100
        if sel != RND:
            ax.fill_between(k, lo, hi, color=color, alpha=0.10, lw=0)
        ax.plot(k, est, ls=ls, marker=marker, ms=4.5 if marker else 0, lw=1.8 if sel != RND else 1.3,
                color=color, label=label, zorder=3 if sel in (FULL, MD) else 2)

    picks = res[res["selector"] == MD].sort_values("k")["picks"].to_numpy()
    ax.set_xticks(range(1, K_SHOW + 1))
    ax.set_xticklabels([f"{k}\n{p:,}" for k, p in zip(range(1, K_SHOW + 1), picks)], fontsize=7.5)
    ax.text(-0.015, -0.062, "pairs", transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=pk.MUTED)
    ax.set_xlim(0.6, K_SHOW + 0.4)
    ax.set_xlabel("Number of diseases selected per drug (k)")
    ax.set_ylabel("FDA approval rate among selected pairs (%)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Approval rate of top-k selected diseases (512 drugs, drug-disjoint CV)", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"topk_approval_rate.{ext}", dpi=300)
    print("wrote", HERE / "topk_approval_rate.png")


if __name__ == "__main__":
    main()
