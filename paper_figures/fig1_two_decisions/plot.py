#!/usr/bin/env python3
"""Figure 1: two critical drug development decisions (overview schematic). Nothing is recomputed: the two headline
numbers are read from the Figure 3 and Figure 4 results, so they always match those figures.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/fig1_two_decisions/plot.py   # fig1.{png,pdf,svg}

Decision 1 (Figure 3): full model vs the historical drug approval rate, approval rate among the top 10% of the 2,637
temporally held-out programs (../fig3_program_prioritization/data/comparisons.csv).
Decision 2 (Figure 4): full model vs TxGNN, approval rate of each drug's highest-ranked disease (k = 1), 512 drugs,
drug-disjoint cross-validation (../fig4_topk_approval_rate/{results,comparisons}.csv).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent
sys.path.insert(0, str(FIGS.parent / "analysis"))
import plotkit as pk  # noqa: E402

W, H = 7.2, 7.4  # inches; drawing coordinates are inches too
LINE = "#c9ced6"      # card borders, dividers, connectors
CARD = "#f7f8fa"      # card fill
BOX = "white"         # schematic boxes
GOOD = "#2f9e44"      # selected item and headline numbers
GOOD_FILL = "#e8f5eb"


# ---------------------------------------------------------------- numbers (read from Figures 3 and 4)

def decision1() -> dict:
    c = pd.read_csv(FIGS / "fig3_program_prioritization" / "data" / "comparisons.csv")
    r = pk.row(c, model="full", baseline="drug_rate", pct_selected=10)
    return {"pp": r["pp_gap"], "lo": r["pp_lo"], "hi": r["pp_hi"], "model": r["model_rate"], "base": r["baseline_rate"]}


def decision2() -> dict:
    d = FIGS / "fig4_topk_approval_rate"
    c = pd.read_csv(d / "comparisons.csv")
    r = pk.row(c, k=1, kind="diff", selector="full model - TxGNN (weak mask)")
    res = pd.read_csv(d / "results.csv")
    m = pk.row(res, k=1, selector="full model")
    b = pk.row(res, k=1, selector="TxGNN (weak mask)")
    assert int(m["drugs_with_k_candidates"]) == 512
    assert abs((m["estimate"] - b["estimate"]) - r["estimate"]) < 1e-9
    return {"pp": r["estimate"], "lo": r["lo"], "hi": r["hi"], "model": m["estimate"], "base": b["estimate"]}


# ---------------------------------------------------------------- drawing helpers

def rbox(ax, x, y, w, h, *, fc=BOX, ec=LINE, lw=1.0, r=0.07, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z))


def check(ax, cx, cy, s=0.13, lw=2.4):
    ax.plot([cx - s, cx - s * 0.3, cx + s], [cy, cy - s * 0.7, cy + s * 0.8], color=GOOD, lw=lw,
            solid_capstyle="round", solid_joinstyle="round", zorder=4)


def arrow(ax, x, y0, y1):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>,head_length=0.09,head_width=0.05",
                                 mutation_scale=40, color=pk.MUTED, lw=0.9, shrinkA=0, shrinkB=0))


def programs_schematic(ax, x, w, top):
    """Decision 1: a ranked list of drug-disease programs; the top one is selected."""
    rows, rh, gap = 5, 0.38, 0.1
    for i in range(rows):
        y = top - (i + 1) * rh - i * gap
        sel = i == 0
        rbox(ax, x, y, w, rh, fc=GOOD_FILL if sel else BOX, ec=GOOD if sel else LINE, lw=1.4 if sel else 1.0)
        ax.text(x + 0.18, y + rh / 2, f"Drug {'ABCDE'[i]} + Disease {i + 1}", fontsize=10.5, color=pk.INK,
                va="center", zorder=3)
        if sel:
            check(ax, x + w - 0.3, y + rh / 2, s=0.11)


def disease_schematic(ax, cx, top):
    """Decision 2: one drug and its candidate diseases; one disease is selected."""
    dw, dh = 1.25, 0.44
    rbox(ax, cx - dw / 2, top - dh, dw, dh)
    ax.text(cx, top - dh / 2, "Drug A", fontsize=11, color=pk.INK, ha="center", va="center", zorder=3)
    bw, bh, bgap = 0.82, 0.66, 0.14
    centers = [cx + (i - 1) * (bw + bgap) for i in range(3)]
    branch, btop = top - dh - 0.32, top - dh - 0.62
    ax.plot([cx, cx], [top - dh, branch], color=pk.MUTED, lw=1.0, zorder=1)
    ax.plot([centers[0], centers[-1]], [branch, branch], color=pk.MUTED, lw=1.0, zorder=1)
    for i, c in enumerate(centers):
        sel = i == 1
        ax.plot([c, c], [branch, btop], color=pk.MUTED, lw=1.0, zorder=1)
        rbox(ax, c - bw / 2, btop - bh, bw, bh, fc=GOOD_FILL if sel else BOX, ec=GOOD if sel else LINE,
             lw=1.4 if sel else 1.0)
        ax.text(c, btop - bh / 2, f"Disease\n{i + 1}", fontsize=10, color=pk.INK, ha="center", va="center",
                linespacing=1.25, zorder=3)
    check(ax, centers[1], btop - bh - 0.27, s=0.12)


def card(ax, x, w, top, bottom, *, label, question, schematic, res, over, detail, eval_label, eval_value):
    rbox(ax, x, bottom, w, top - bottom, fc=CARD, ec=LINE, r=0.1, z=0)
    px, inner = x + 0.22, w - 0.44
    ax.text(px, top - 0.3, label, fontsize=8.5, color=pk.MUTED, va="center")
    ax.text(px, top - 0.6, question, fontsize=11, color=pk.INK, fontweight="semibold", va="center")
    schematic(px, inner, top - 0.88)
    divider = top - 3.5
    ax.plot([px, px + inner], [divider, divider], color=LINE, lw=0.8)
    ax.text(px, divider - 0.42, f"{res['pp'] * 100:+.1f} pp", fontsize=24, color=GOOD, fontweight="bold",
            va="center")
    ax.text(px, divider - 0.92, f"improvement over {over}", fontsize=10, color=pk.INK, va="center",
            linespacing=1.35)
    ax.text(px, divider - 1.45, detail.format(model=res["model"], base=res["base"], lo=res["lo"] * 100,
                                              hi=res["hi"] * 100),
            fontsize=8, color=pk.MUTED, va="center", linespacing=1.4)
    foot = divider - 1.85
    ax.plot([px, px + inner], [foot, foot], color=LINE, lw=0.8)
    ax.text(px, foot - 0.22, eval_label, fontsize=8.5, color=pk.MUTED, va="center")
    ax.text(px, foot - 0.48, eval_value, fontsize=10, color=pk.INK, fontweight="semibold", va="center")


def plot() -> plt.Figure:
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # header and connector
    hx, htop, hh = 0.1, H - 0.08, 0.68
    rbox(ax, hx, htop - hh, W - 2 * hx, hh, fc=CARD, ec=LINE, r=0.1, z=0)
    ax.text(W / 2, htop - 0.24, "Improving clinical development success", fontsize=12, color=pk.INK,
            fontweight="semibold", ha="center", va="center")
    ax.text(W / 2, htop - 0.48, "Where should limited development resources be invested?", fontsize=9.5,
            color=pk.MUTED, ha="center", va="center")
    gap = 0.2
    cw = (W - 2 * hx - gap) / 2
    xs = [hx, hx + cw + gap]
    ctop, cbottom = htop - hh - 0.5, 0.08
    mid = htop - hh - 0.2
    ax.plot([W / 2, W / 2], [htop - hh, mid], color=pk.MUTED, lw=0.9)
    ax.plot([xs[0] + cw / 2, xs[1] + cw / 2], [mid, mid], color=pk.MUTED, lw=0.9)
    for x in xs:
        arrow(ax, x + cw / 2, mid, ctop + 0.02)

    card(ax, xs[0], cw, ctop, cbottom, label="Decision 1", question="Which programs should we pursue?",
         schematic=lambda px, w, top: programs_schematic(ax, px + 0.05, w - 0.1, top),
         res=decision1(), over="historical\ndrug approval rates",
         detail="Approval rate among the top 10% of programs:\n{model:.1%} vs {base:.1%} "
                "(95% CI {lo:+.1f} to {hi:+.1f} pp)",
         eval_label="Temporal holdout evaluation", eval_value="2,637 programs")
    card(ax, xs[1], cw, ctop, cbottom, label="Decision 2", question="Which disease should we target?",
         schematic=lambda px, w, top: disease_schematic(ax, px + w / 2, top),
         res=decision2(), over="TxGNN\n(therapeutic compatibility)",
         detail="Approval rate of each drug's highest-ranked disease:\n{model:.1%} vs {base:.1%} "
                "(95% CI {lo:+.1f} to {hi:+.1f} pp)",
         eval_label="Drug-disjoint cross-validation", eval_value="512 drugs")
    return fig


def main() -> None:
    fig = plot()
    for ext in ("png", "pdf", "svg"):
        out = HERE / f"fig1.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None)
        print(out.relative_to(FIGS))
    plt.close(fig)
    print(f"Decision 1: {decision1()}\nDecision 2: {decision2()}")


if __name__ == "__main__":
    main()
