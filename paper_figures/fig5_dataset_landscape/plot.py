#!/usr/bin/env python3
"""Figure 5: chemical and therapeutic landscape of the drug-disease development dataset.
Reads only panel_a_matrix.csv, panel_b_drugs.csv and summary.json (written by aggregate.py); no network.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/fig5_dataset_landscape/plot.py
    -> fig5a.{svg,png}, fig5b.{svg,png}, fig5.{svg,png}  (A stacked above B)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.ticker import FuncFormatter, NullLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "analysis"))
import plotkit as pk  # noqa: E402

DPI = 300
W = 7.5
H_A, H_B = 5.0, 3.9
PANEL_TITLES = {"a": "Chemical classes across disease areas",
                "b": "Approval outcomes by number of diseases investigated"}
MAX_AREA = 420.0          # marker area (pt^2) of the largest cell
SIZE_KEYS = [10, 100, 500]
# Yellow-green-blue, starting past the near-white end so low values stay visible on white.
CMAP = ListedColormap(plt.get_cmap("YlGnBu")(np.linspace(0.22, 1.0, 256)))
CAT = {  # category: (legend label, color)
    "mixed": ("Mixed outcomes", pk.BLUE),
    "approved only": ("Approved only", pk.AQUA),
    "unapproved only": ("Unapproved only", pk.GREY),
}
MAX_AREA_B = 1500.0       # bubble area (pt^2) of the most populated point
MIN_AREA_B = 5.0          # floor so single drugs stay visible (applies to points with <= 4 drugs)
SIZE_KEYS_B = [1, 10, 100, 500]


def draw_a(fig) -> None:
    m = pd.read_csv(HERE / "panel_a_matrix.csv")
    chapters = list(dict.fromkeys(m["chapter"]))  # file is written in chapter order
    tot = m.groupby("superclass")["programs"].sum()
    tail = [s for s in ("Other", "Unclassified") if s in tot.index]
    rows = list(tot.drop(tail).sort_values(ascending=False).index) + tail  # top row = most programs
    yi = {s: i for i, s in enumerate(rows)}
    xi = {c: i for i, c in enumerate(chapters)}
    scale = MAX_AREA / m["programs"].max()
    vmax = 10 * np.ceil(10 * m["approval_frac"].max())  # highest cell, rounded up to the next 10%: nothing clipped
    norm = Normalize(0, vmax)

    ax = fig.add_axes([0.27, 0.27, 0.60, 0.68])
    ax.grid(False)
    for i in range(len(chapters)):
        ax.axvline(i, color="#eeeeec", lw=0.6, zorder=0)
    for j in range(len(rows)):
        ax.axhline(j, color="#eeeeec", lw=0.6, zorder=0)
    sc = ax.scatter(m["chapter"].map(xi), m["superclass"].map(yi), s=m["programs"] * scale,
                    c=100 * m["approval_frac"], cmap=CMAP, norm=norm, edgecolors="#7f8c8d", linewidths=0.3, zorder=2)
    ax.set_xticks(range(len(chapters)), chapters, rotation=55, ha="right", rotation_mode="anchor", fontsize=7.5)
    ax.set_yticks(range(len(rows)), rows, fontsize=7.5)
    ax.set_xlim(-0.6, len(chapters) - 0.4)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(length=0)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("ICD-10 chapter", fontsize=8.5)
    ax.set_ylabel("ClassyFire superclass", fontsize=8.5)

    # legends on the right: color bar above the bubble-size key
    cax = fig.add_axes([0.895, 0.50, 0.015, 0.40])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("Approved (%)", fontsize=8)
    cb.ax.tick_params(labelsize=7.5, length=2)
    cb.outline.set_visible(False)
    handles = [ax.scatter([], [], s=k * scale, color=pk.GREY, edgecolors="white") for k in SIZE_KEYS]
    fig.legend(handles, [f"{k:,}" for k in SIZE_KEYS], title="Programs", loc="upper left",
               bbox_to_anchor=(0.875, 0.42), fontsize=7.5, title_fontsize=8, labelspacing=1.1,
               borderpad=0.2, handletextpad=0.8)


def draw_b(fig) -> None:
    """One bubble per distinct (diseases investigated, diseases approved) point; area = number of drugs there."""
    b = pd.read_csv(HERE / "panel_b_points.csv").sort_values("drugs", ascending=False)  # small bubbles on top
    s = json.loads((HERE / "summary.json").read_text())
    scale = MAX_AREA_B / b["drugs"].max()
    area = lambda n: np.maximum(n * scale, MIN_AREA_B)  # noqa: E731

    ax = fig.add_axes([0.10, 0.15, 0.60, 0.77])
    ax.scatter(b["n_diseases"], 100 * b["frac_approved"], s=area(b["drugs"]),
               color=[CAT[c][1] for c in b["category"]], alpha=0.75, edgecolors="white", linewidths=0.4, zorder=2)
    for _, r in b.iterrows():
        if np.sqrt(area(r["drugs"]) / np.pi) > 10:  # count inside bubbles large enough to hold it
            ax.text(r["n_diseases"], 100 * r["frac_approved"], f"{int(r['drugs']):,}", ha="center", va="center",
                    fontsize=7, color="white", fontweight="bold", zorder=3)
    ax.set_xscale("log")
    nmax = b["n_diseases"].max()
    ax.set_xticks([t for t in (1, 2, 5, 10, 20, 50, 100) if t <= nmax * 1.1])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(0.62, nmax * 1.25)
    ax.set_ylim(-15, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Diseases investigated per drug (log scale)", fontsize=8.5)
    ax.set_ylabel("Approved diseases (%)", fontsize=8.5)
    ax.tick_params(labelsize=7.5)

    # legends in a column on the right: outcome categories above bubble sizes
    order = ("mixed", "approved only", "unapproved only")
    ch = [ax.scatter([], [], s=40, color=CAT[c][1]) for c in order]
    fig.legend(ch, [f"{CAT[c][0]} (n = {s['drug_categories'][c]:,})" for c in order], title="Outcome",
               loc="upper left", bbox_to_anchor=(0.72, 0.90), fontsize=7.5, title_fontsize=8, handletextpad=0.4,
               alignment="left")
    sh = [ax.scatter([], [], s=area(k), color=pk.GREY, edgecolors="white") for k in SIZE_KEYS_B]
    fig.legend(sh, [f"{k:,}" for k in SIZE_KEYS_B], title="Drugs", loc="upper left",
               bbox_to_anchor=(0.72, 0.64), fontsize=7.5, title_fontsize=8, borderpad=0.2, handletextpad=1.2,
               labelspacing=1.8, alignment="left")


def header(fig, panel: str, letter: bool) -> None:
    """Panel title at the same top-left position in every panel; the bold panel letter precedes it when combined."""
    if letter:
        fig.text(0.01, 0.995, panel, fontsize=12, fontweight="bold", va="top")
    fig.text(0.055 if letter else 0.01, 0.99, PANEL_TITLES[panel], fontsize=9.5, va="top", color=pk.INK)


def save(fig, stem):
    for ext in ("svg", "png"):
        fig.savefig(HERE / f"{stem}.{ext}", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", stem)


def main():
    fa = plt.figure(figsize=(W, H_A))
    draw_a(fa)
    header(fa, "a", letter=False)
    save(fa, "fig5a")
    fb = plt.figure(figsize=(W, H_B))
    draw_b(fb)
    header(fb, "b", letter=False)
    save(fb, "fig5b")

    gap = 0.2
    fig = plt.figure(figsize=(W, H_A + H_B + 0.35 + gap))
    top, _, bot = fig.subfigures(3, 1, height_ratios=[H_A + 0.35, gap, H_B])
    draw_a(top)
    draw_b(bot)
    header(top, "a", letter=True)
    header(bot, "b", letter=True)
    save(fig, "fig5")


if __name__ == "__main__":
    main()
