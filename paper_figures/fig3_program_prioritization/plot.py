#!/usr/bin/env python3
"""Figure 3 (improved program prioritization) and its supplementary figures. Nothing is recomputed.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/fig3_program_prioritization/plot.py

Writes fig3a.{png,pdf,svg}, fig3b.{png,pdf,svg} (combined into Figure 3 by hand) and supplement/figS_{selection,brier}_with_combined.{png,pdf,svg}.

Panel A reads data/{curves,comparisons}.csv (written by run_selection.py): all 2,637 temporally held-out programs,
1,000-resample drug-cluster bootstrap. Panel B reads analysis/brier_comparison/{results,comparisons}.csv:
the 1,486 programs that started in 2020-2021, 100,000-resample drug-cluster bootstrap.
Brackets: full model vs each historical rate in Fig 3 (both models in the supplement), two-sided paired
bootstrap p, unadjusted.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FormatStrFormatter, PercentFormatter

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent.parent / "analysis"
sys.path.insert(0, str(ANALYSIS))
import plotkit as pk  # noqa: E402

MODELS = ["full", "md"]
MAIN_BASELINES = ["drug_rate", "disease"]
SUPP_BASELINES = ["combined", "drug_rate", "disease"]
STYLE = {  # method -> (legend label, short tick label, color); order = bar order
    "full": ("Full model", "Full\nmodel", pk.BLUE),
    "md": ("Molecule + disease", "Molecule\n+ disease", pk.AQUA),
    "combined": ("Historical combined rate", "Historical\ncombined", pk.PURPLE),
    "drug_rate": ("Historical drug rate", "Historical\ndrug rate", pk.ORANGE),
    "disease": ("Historical disease rate", "Historical\ndisease rate", pk.GOLD),
}
THRESHOLDS = [5, 10, 20, 50]
SEL_N = (2637, 624)  # all held-out programs, approved
SEL_COHORTS = {  # data/ file suffix -> (programs, approved, title years)
    "": (2637, 624, "2020 or later"),
    "_2020_2021": (1486, 210, "2020–2021"),  # re-ranked within this group by run_selection.py
}
BRIER = {  # window -> (programs, drugs, approved), description
    "2020-2021": ((1486, 798, 210), "2020–2021"),
    "full holdout": ((2637, 1137, 624), "2020 or later"),
}
FOOTNOTE = ["Error bars: 95% drug-cluster bootstrap CI.", "Brackets: two-sided paired bootstrap, unadjusted;",
            "* p < 0.05, ** p < 0.01, *** p < 0.001, n.s. not significant."]


def sig_p(p: float, n_boot: int = 1000) -> float:
    """Floor a 1,000-resample bootstrap p at the smallest value it can resolve (2 / 1,001 ~ 0.002), so a p of 0
    is not drawn as p < 0.001. Same rule as the archived selection_curve/plot.py."""
    return min(1.0, (p * n_boot + 2) / (n_boot + 1))


def bracket_items(x: dict, p: dict) -> list:
    """(x1, x2, stars) for every model x baseline pair, shortest spans lowest. x, p keyed by method / (model, base)."""
    items = [(x[m], x[b], pk.stars(p[(m, b)])) for (m, b) in p]
    return sorted(items, key=lambda it: (abs(it[1] - it[0]), it[0]))


def panel_selection(ax, baselines: list[str], log: list, bracket_models: list[str] = MODELS,
                    suffix: str = "") -> None:
    cur = pd.read_csv(HERE / "data" / f"curves{suffix}.csv")
    comp = pd.read_csv(HERE / "data" / f"comparisons{suffix}.csv")
    n, approved, _ = SEL_COHORTS[suffix]
    cur = cur[cur["pct_selected"].isin(THRESHOLDS)].set_index(["method", "pct_selected"]).sort_index()
    base = cur.loc[("random", THRESHOLDS[0]), "approval_rate"]
    assert np.isclose(base, approved / n), f"curves{suffix}.csv is not the {n:,}-program cohort"
    sel = MODELS + baselines
    series = {STYLE[m][0]: tuple(cur.loc[[(m, t) for t in THRESHOLDS], c].to_numpy()
                                 for c in ("approval_rate", "lo", "hi")) for m in sel}
    pos = pk.grouped_bar_ci(ax, [f"Top {t}%" for t in THRESHOLDS], series, colors=[STYLE[m][2] for m in sel],
                            ylim=(0, 1.0), show_legend=False, width=0.84)
    pos = {m: pos[STYLE[m][0]] for m in sel}
    pk.ref_line(ax, base)
    step = 0.045
    for g, t in enumerate(THRESHOLDS):
        p = {}
        for m in bracket_models:
            for b in baselines:
                raw = pk.row(comp, model=m, baseline=b, pct_selected=t)["p"]
                p[(m, b)] = sig_p(raw)
                log.append((f"A{suffix}", f"top {t}%", m, b, raw, p[(m, b)], pk.stars(p[(m, b)]) or "n.s."))
        top = max(cur.loc[(m, t), "hi"] for m in sel)
        pk.sig_brackets(ax, bracket_items({m: pos[m][g] for m in sel}, p), y0=top + 0.03, step=step, fontsize=7.5)
    ax.yaxis.set_major_locator(FixedLocator(np.arange(0, 1.01, 0.25)))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("FDA approval rate among selected programs")
    ax.set_xlabel("Programs selected (top % by each method's score)")


def panel_brier(ax, window: str, baselines: list[str], log: list, panel: str,
                bracket_models: list[str] = MODELS) -> tuple[int, int, int]:
    L = pd.read_csv(ANALYSIS / "brier_comparison" / "results.csv").query("window == @window and cohort == 'all'")
    K = pd.read_csv(ANALYSIS / "brier_comparison" / "comparisons.csv").query(
        "window == @window and cohort == 'all'")
    lv = L.set_index("method")
    size = tuple(int(lv[c].iloc[0]) for c in ("n_programs", "n_drugs", "n_approved"))
    assert size == BRIER[window][0], (window, size)
    sel = MODELS + baselines
    d = lv.loc[sel]
    pk.bar_ci(ax, [STYLE[m][1] for m in sel], d["brier"], d["lo"], d["hi"], colors=[STYLE[m][2] for m in sel],
              ylim=(0, 0.16), annotate=False, width=0.7)
    ref = lv.loc["constant", "brier"]
    pk.ref_line(ax, ref)
    p = {}
    for m in bracket_models:
        for b in baselines:
            raw = pk.row(K, model=m, baseline=b)["p"]
            p[(m, b)] = raw
            log.append((panel, window, m, b, raw, raw, pk.stars(raw) or "n.s."))
    pk.sig_brackets(ax, bracket_items({m: i for i, m in enumerate(sel)}, p),
                    y0=float(d["hi"].max()) + 0.012, step=0.012, fontsize=8)
    top_tick = np.ceil(float(d["hi"].max()) / 0.05) * 0.05  # ticks cover the bars, not the bracket area
    ax.yaxis.set_major_locator(FixedLocator(np.arange(0, top_tick + 1e-9, 0.05)))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_ylabel("Brier score (lower is better)")
    return size


def legend(ax, sel: list[str], ref_label: str, ncol: int | None = None) -> None:
    """Legend just above the plot area, left-aligned with it."""
    handles = [Patch(color=STYLE[m][2], label=STYLE[m][0]) for m in sel]
    handles.append(plt.Line2D([], [], color=pk.MUTED, ls="--", lw=1.2, label=ref_label))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=ncol or len(handles), fontsize=8,
              frameon=False, handlelength=1.4, handletextpad=0.5, columnspacing=1.2, borderaxespad=0)


# Fixed margins (inches) so 3A and 3B have plot areas of identical height and vertical position: placed side by
# side, their x axes and top edges line up exactly. Saved without bbox cropping to keep these sizes.
H, LEFT, RIGHT, BOTTOM, TOP = 5.0, 0.75, 0.12, 1.02, 0.85


def fixed_axes(width: float, height: float = H, top: float = TOP):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((LEFT / width, BOTTOM / height, 1 - (LEFT + RIGHT) / width, 1 - (BOTTOM + top) / height))
    return fig, ax


def title(fig, ax, text: str) -> None:
    """Short title just above the legend, left-aligned with the plot area. The plot area itself stays fixed."""
    w, h = fig.get_size_inches()
    fig.canvas.draw()
    top = ax.get_legend().get_window_extent().y1 / fig.dpi  # inches from the bottom
    fig.text(LEFT / w, (top + 0.08) / h, text, ha="left", va="bottom", fontsize=9.5, color=pk.INK,
             linespacing=1.3)


def footnote(fig, lines: list[str]) -> None:
    """Bracket / p-value key under the plot, left-aligned with the plot area."""
    w, h = fig.get_size_inches()
    fig.text(LEFT / w, 0.06 / h, "\n".join(lines), ha="left", va="bottom", fontsize=7.5, color=pk.MUTED,
             linespacing=1.35)


def cohort(years: str, n: int, approved: int) -> str:
    return f"Programs starting {years} (n = {n:,}; {approved / n:.1%} approved)"


def fig3a(log: list, suffix: str = "") -> plt.Figure:
    """Figure 3A: approval rate among selected programs. suffix "": all 2,637 held-out programs; "_2020_2021": the
    1,486 programs starting 2020-2021 (the Panel B cohort), ranked within that group."""
    n, approved, years = SEL_COHORTS[suffix]
    fig, ax = fixed_axes(7.0)
    ax.grid(axis="x", visible=False)
    panel_selection(ax, MAIN_BASELINES, log, bracket_models=["full"], suffix=suffix)
    legend(ax, MODELS + MAIN_BASELINES, "Random selection", ncol=3)
    title(fig, ax, cohort(years, n, approved))
    footnote(fig, [" ".join(FOOTNOTE[:2]), FOOTNOTE[2]])
    return fig


def fig3b(log: list) -> plt.Figure:
    """Calibration figure (Brier score, mature 2020-2021 cohort). Stands alone, reported separately from 3A, so it
    carries the full method legend."""
    fig, ax = fixed_axes(4.4, 5.4, top=1.12)
    ax.grid(axis="x", visible=False)
    n = panel_brier(ax, "2020-2021", MAIN_BASELINES, log, "B", bracket_models=["full"])
    ax.tick_params(axis="x", labelsize=7.8)
    legend(ax, MODELS + MAIN_BASELINES, "Constant probability", ncol=2)
    title(fig, ax, cohort("2020–2021", n[0], n[2]).replace(" (", "\n("))  # two lines: the panel is narrow
    footnote(fig, FOOTNOTE[:2] + [FOOTNOTE[2].replace(", n.s. not significant", "")])  # no n.s. brackets here
    return fig


def fig_selection_supp(log: list) -> plt.Figure:
    fig, ax = fixed_axes(8.6, 5.8)  # taller: six brackets per group
    ax.grid(axis="x", visible=False)
    panel_selection(ax, SUPP_BASELINES, log)
    legend(ax, MODELS + SUPP_BASELINES, "Random selection", ncol=3)
    title(fig, ax, cohort("2020 or later", *SEL_N))
    footnote(fig, [" ".join(FOOTNOTE[:2]), FOOTNOTE[2]])
    return fig


def fig_brier_supp(log: list) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.4), sharey=True)
    for ax, letter, window in zip(axes, "ab", BRIER):
        ax.grid(axis="x", visible=False)
        n = panel_brier(ax, window, SUPP_BASELINES, log, f"S-{letter}")
        ax.set_title(cohort(BRIER[window][1], n[0], n[2]).replace(" (", "\n("), loc="left", fontsize=9.5,
                     color=pk.INK, pad=8, linespacing=1.3)
    ymax = max(a.get_ylim()[1] for a in axes)
    ticks = max((a.yaxis.get_major_locator().locs for a in axes), key=len)
    for ax in axes:  # same y range and ticks in both panels
        ax.set_ylim(0, ymax)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.tick_params(axis="x", labelsize=7.8)
    axes[1].set_ylabel("")
    fig.legend(handles=[plt.Line2D([], [], color=pk.MUTED, ls="--", lw=1.2, label="Constant probability")],
               loc="upper right", fontsize=8, frameon=False)
    fig.text(0.01, 0.0, " ".join(FOOTNOTE[:2]) + "\n" + FOOTNOTE[2], ha="left", va="bottom", fontsize=7.5,
             color=pk.MUTED, linespacing=1.35)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    return fig


def save(fig: plt.Figure, path: Path, crop: bool = True) -> None:
    for ext in ("png", "pdf", "svg"):
        out = path.with_suffix(f".{ext}")
        fig.savefig(out, dpi=300 if ext == "png" else None, bbox_inches="tight" if crop else None)
        print(out.relative_to(HERE))
    plt.close(fig)


def main() -> None:
    log: list = []
    save(fig3a(log), HERE / "fig3a", crop=False)
    save(fig3a(log, "_2020_2021"), HERE / "fig3a_2020_2021", crop=False)
    save(fig3b(log), HERE / "fig3b", crop=False)
    n_main = len(log)
    save(fig_selection_supp(log), HERE / "supplement" / "figS_selection_with_combined", crop=False)
    save(fig_brier_supp(log), HERE / "supplement" / "figS_brier_with_combined")
    cols = ["panel", "where", "model", "baseline", "p_raw", "p_drawn", "marker"]
    print("\nFigure 3 brackets:")
    print(pd.DataFrame(log[:n_main], columns=cols).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\nSupplement brackets:")
    print(pd.DataFrame(log[n_main:], columns=cols).to_string(index=False, float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    main()
