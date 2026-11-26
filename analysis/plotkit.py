"""Shared helpers for the per-analysis plotting plugins (analysis/<dir>/plot_results.py).

Plugin contract (discovered and run by analysis/plot_all.py):
  * TITLE: str        - short figure title
  * DESCRIPTION: str  - 1-3 sentence caption (what is shown, what the error bars are, the headline)
  * plot() -> Figure  - builds the main-results figure from saved files next to the plugin; does not save
Each plugin can also be run on its own and then writes <dir>/main_results.png (see `standalone`).
"""

from __future__ import annotations

import math
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Palette shared with the existing analysis plot scripts.
BLUE = "#2a78d6"     # ours / primary
ORANGE = "#eb6834"
AQUA = "#1baf7a"
PURPLE = "#8a5cc2"
GOLD = "#d6a72a"
GREY = "#9aa5b1"     # baselines / random / reference
INK = "#0b0b0b"
MUTED = "#52514e"
SERIES = [BLUE, ORANGE, AQUA, PURPLE, GOLD, GREY]

DPI = 200


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e4e4e2",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "font.size": 9.5,
    })


style()


# ---------------------------------------------------------------- data helpers

def row(df: pd.DataFrame, **keys) -> pd.Series:
    """The single row of `df` matching every column == value in `keys` (asserts exactly one)."""
    m = np.ones(len(df), dtype=bool)
    for k, v in keys.items():
        m &= (df[k] == v).to_numpy()
    hit = df[m]
    if len(hit) != 1:
        raise ValueError(f"expected 1 row for {keys}, got {len(hit)}")
    return hit.iloc[0]


_CI = re.compile(r"\[\s*([-+]?[\d.eE+-]+)\s*,\s*([-+]?[\d.eE+-]+)\s*\]")


def parse_ci(s: str) -> tuple[float, float]:
    """'[0.732,0.779]' or '[-0.016,+0.017]' -> (lo, hi)."""
    m = _CI.search(str(s))
    if not m:
        raise ValueError(f"cannot parse CI string {s!r}")
    return float(m.group(1)), float(m.group(2))


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% CI for a binomial proportion k/n."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ---------------------------------------------------------------- plot helpers

def _yerr(est, lo, hi) -> np.ndarray:
    est, lo, hi = (np.asarray(a, dtype=float) for a in (est, lo, hi))
    lo = np.where(np.isnan(lo), est, lo)
    hi = np.where(np.isnan(hi), est, hi)
    err = np.vstack([np.clip(est - lo, 0, None), np.clip(hi - est, 0, None)])
    return err if np.nansum(err) > 0 else None  # no CI (e.g. counts): draw no error bars


def ref_line(ax, y: float, label: str | None = None, ls: str = "--") -> None:
    ax.axhline(y, color=MUTED, ls=ls, lw=1, zorder=1, label=label)


def stars(p) -> str:
    """Significance marker for a two-sided p-value: *** < 0.001, ** < 0.01, * < 0.05, else ''."""
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def _annotate(ax, x, est, lo, hi, fmt, fontsize=7.5, marks=None):
    span = np.diff(ax.get_ylim())[0]
    marks = list(marks) if marks is not None else [""] * len(x)
    for xi, e, l, h, m in zip(x, est, lo, hi, marks):
        if np.isnan(e):
            continue
        top = e if np.isnan(h) else h
        bot = e if np.isnan(l) else l
        val = fmt.format(e)
        if e >= 0 or ax.get_ylim()[0] >= 0:   # star on its own line above the value (keeps labels narrow)
            ax.text(xi, top + 0.012 * span, f"{m}\n{val}" if m else val, ha="center", va="bottom",
                    fontsize=fontsize, color=INK, fontweight="semibold" if m else "normal", linespacing=1.0)
        else:                                  # negative bar: star below the value
            ax.text(xi, bot - 0.012 * span, f"{val}\n{m}" if m else val, ha="center", va="top",
                    fontsize=fontsize, color=INK, fontweight="semibold" if m else "normal", linespacing=1.0)


def sig_brackets(ax, items, y0: float, step: float, fontsize: float = 8) -> None:
    """Connectors between pairs of bars, stacked upward from y0 in increments of `step`.
    items: list of (x1, x2, label); an empty label is drawn as 'n.s.'. Extends the y-limit to fit."""
    tick = step * 0.25
    for i, (x1, x2, label) in enumerate(items):
        y = y0 + i * step
        ax.plot([x1, x1, x2, x2], [y - tick, y, y, y - tick], color=INK, lw=0.9, zorder=3, clip_on=False)
        ax.text((x1 + x2) / 2, y, label or "n.s.", ha="center", va="bottom", color=INK if label else MUTED,
                fontsize=fontsize if label else fontsize - 1, fontweight="semibold" if label else "normal")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, max(hi, y0 + len(items) * step + step * 0.3))


def bar_ci(ax, labels, est, lo, hi, *, colors=None, hatches=None, ref: float | None = None,
           ref_label: str | None = None, annotate: bool = True, fmt: str = "{:.3f}",
           ylabel: str | None = None, ylim=None, width: float = 0.65, marks=None):
    """Single-series bar chart with asymmetric CI error bars. `marks`: optional per-bar strings (e.g. stars())
    appended to the value labels. Bar i is at x = i."""
    x = np.arange(len(labels))
    colors = colors or [BLUE] * len(labels)
    bars = ax.bar(x, est, width=width, yerr=_yerr(est, lo, hi), color=colors, edgecolor="white", zorder=2,
                  capsize=4, error_kw={"elinewidth": 1.2, "ecolor": INK, "capthick": 1.2})
    if hatches:
        for b, h in zip(bars, hatches):
            if h:
                b.set_hatch(h)
                b.set_edgecolor("white")
    ax.set_xticks(x, labels)
    if ref is not None:
        ref_line(ax, ref, ref_label)
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        ax.margins(y=0.12)
    if ylabel:
        ax.set_ylabel(ylabel)
    if annotate:
        _annotate(ax, x, np.asarray(est, float), np.asarray(lo, float), np.asarray(hi, float), fmt, marks=marks)
    return bars


def grouped_bar_ci(ax, groups, series: dict, *, colors=None, ref: float | None = None,
                   ref_label: str | None = None, annotate: bool = False, fmt: str = "{:.3f}",
                   ylabel: str | None = None, ylim=None, show_legend: bool = True, width: float = 0.8,
                   marks: dict | None = None):
    """Grouped bars. `series` maps legend name -> (est, lo, hi), each a sequence aligned with `groups`.
    `marks` optionally maps a series name -> per-group strings (e.g. stars()) appended to its value labels.
    Returns {series name: array of bar x positions}."""
    k = len(series)
    x = np.arange(len(groups))
    w = width / k
    colors = colors or SERIES
    for i, (name, (est, lo, hi)) in enumerate(series.items()):
        xi = x - width / 2 + w * (i + 0.5)
        ax.bar(xi, est, width=w * 0.92, yerr=_yerr(est, lo, hi), color=colors[i % len(colors)], label=name,
               edgecolor="white", zorder=2, capsize=3,
               error_kw={"elinewidth": 1.1, "ecolor": INK, "capthick": 1.1})
    ax.set_xticks(x, groups)
    if ref is not None:
        ref_line(ax, ref, ref_label)
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        ax.margins(y=0.12)
    if ylabel:
        ax.set_ylabel(ylabel)
    if annotate:
        for i, (name, (est, lo, hi)) in enumerate(series.items()):
            xi = x - width / 2 + w * (i + 0.5)
            _annotate(ax, xi, np.asarray(est, float), np.asarray(lo, float), np.asarray(hi, float), fmt, 6.5,
                      marks=(marks or {}).get(name))
    if show_legend:
        legend(ax)
    return {name: x - width / 2 + w * (i + 0.5) for i, name in enumerate(series)}


def legend(ax, handles=None, ncol: int | None = None) -> None:
    """Legend in a single band above the axes (never overlaps bars, labels or error bars)."""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    else:
        labels = [h.get_label() for h in handles]
    if not handles:
        return
    ncol = ncol or min(len(handles), 4)
    ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, fontsize=8,
              borderaxespad=0.3, handlelength=1.6, columnspacing=1.2)
    ax._pk_legend_rows = math.ceil(len(handles) / ncol)


def finish(fig, title: str, caption: str, wrap: int = 150) -> plt.Figure:
    """Add the title and a short grey caption under the axes, then lay out."""
    fig.suptitle(title, fontsize=12, color=INK, fontweight="semibold")
    for ax in fig.axes:  # make room for legends placed above the axes
        rows = getattr(ax, "_pk_legend_rows", 0)
        if rows:
            ax.set_title(ax.get_title(), pad=6 + 15 * rows)
    text = "\n".join(textwrap.fill(p, wrap) for p in caption.strip().split("\n"))
    n_lines = text.count("\n") + 1
    h_in = fig.get_size_inches()[1]
    bottom = (0.1 + 0.135 * n_lines) / h_in
    fig.text(0.5, 0.012, text, ha="center", va="bottom", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, bottom, 1, 0.96))
    return fig


def standalone(plugin_file: str, plot_fn) -> Path:
    """Save the plugin's figure as <dir>/main_results.png (used under `if __name__ == "__main__"`)."""
    out = Path(plugin_file).resolve().parent / "main_results.png"
    fig = plot_fn()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print(out)
    return out
