#!/usr/bin/env python3
"""Supplement figure for the bilinear interaction analysis.

Three panels: seed-ensemble ROC and PR curves for the four models, and a forest
plot of bilinear minus additive with paired drug-cluster bootstrap 95% CIs.
Light theme only; writes PNG (dpi 200) and PDF.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

MODELS = ("drug_only", "disease_only", "additive", "bilinear")
LABELS = {"drug_only": "Drug-only", "disease_only": "Disease-only",
          "additive": "Additive", "bilinear": "Bilinear"}
# Focal pair in saturated categorical hues; single-block models are thin neutrals.
STYLE = {
    "drug_only":    dict(color="#9a9893", lw=1.1, ls=(0, (4, 2))),
    "disease_only": dict(color="#6f6d68", lw=1.1, ls=(0, (1, 1.5))),
    "additive":     dict(color="#eb6834", lw=2.0, ls="-"),
    "bilinear":     dict(color="#2a78d6", lw=2.0, ls="-"),
}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
METRICS = [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("within_auc", "Within-drug AUC")]
SUBSETS = ("all", "seen", "unseen")
MARKERS = {"all": "o", "seen": "s", "unseen": "^"}
FOCAL = "#2a78d6"


def _ensemble(preds: pd.DataFrame, model: str) -> tuple[np.ndarray, np.ndarray]:
    d = preds[preds["model"] == model]
    g = d.groupby("example_id").agg(label=("label", "first"), score=("score", "mean"))
    return g["label"].to_numpy(), g["score"].to_numpy()


def _res(results: pd.DataFrame, subset: str, model: str) -> pd.Series:
    return results[(results["subset"] == subset) & (results["model"] == model)].iloc[0]


def _style_ax(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b9b8b2")
    ax.tick_params(colors=INK2, labelsize=8.5)


def _curve_panels(ax_roc, ax_pr, preds, results) -> None:
    models = [m for m in MODELS if m in set(preds["model"])]
    # Draw context models first so the focal pair sits on top.
    for m in models:
        y, s = _ensemble(preds, m)
        r = _res(results, "all", m)
        fpr, tpr, _ = roc_curve(y, s)
        ax_roc.plot(fpr, tpr, label=f"{LABELS[m]}  AUC {r.roc_auc:.3f} ± {r.roc_sd:.3f}",
                    zorder=3 if m in ("additive", "bilinear") else 2, **STYLE[m])
        prec, rec, _ = precision_recall_curve(y, s)
        ax_pr.plot(rec, prec, label=f"{LABELS[m]}  AP {r.pr_auc:.3f} ± {r.pr_sd:.3f}",
                   zorder=3 if m in ("additive", "bilinear") else 2, **STYLE[m])
    ax_roc.plot([0, 1], [0, 1], color="#b9b8b2", lw=0.9, ls="--", zorder=1)
    r0 = _res(results, "all", models[0])
    base = r0.n_pos / r0.n_rows
    ax_pr.axhline(base, color="#b9b8b2", lw=1.0, ls="--", zorder=1)
    ax_pr.text(0.99, base - 0.012, f"base rate {base:.2f}", ha="right", va="top",
               fontsize=8, color=INK2)
    ax_roc.set(xlim=(0, 1), ylim=(0, 1.0), xlabel="False positive rate",
               ylabel="True positive rate")
    ax_pr.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision")
    ax_roc.set_title("ROC (test, all)", loc="left", fontsize=10.5, color=INK)
    ax_pr.set_title("Precision-recall (test, all)", loc="left", fontsize=10.5, color=INK)
    ax_roc.set_aspect("equal", adjustable="box")
    for ax, loc in ((ax_roc, "lower right"), (ax_pr, "upper right")):
        _style_ax(ax)
        ax.xaxis.label.set_color(INK2)
        ax.yaxis.label.set_color(INK2)
        ax.legend(loc=loc, fontsize=8, frameon=True, framealpha=0.92, facecolor=SURFACE,
                  edgecolor="none", labelcolor=INK, handlelength=2.4)


def _forest(ax, deltas: pd.DataFrame) -> None:
    offs = {"all": -0.22, "seen": 0.0, "unseen": 0.22}
    ticks, tick_labels = [], []
    ymax = 0
    for gi, (metric, name) in enumerate(METRICS):
        base = gi * 1.3
        ticks.append(base)
        tick_labels.append(name)
        for sub in SUBSETS:
            row = deltas[(deltas["metric"] == metric) & (deltas["subset"] == sub)]
            if row.empty:
                continue
            r = row.iloc[0]
            y = base + offs[sub]
            sig = (r.lo > 0) or (r.hi < 0)
            ax.plot([r.lo, r.hi], [y, y], color=FOCAL, lw=1.4, solid_capstyle="butt", zorder=2)
            ax.plot(r.delta, y, marker=MARKERS[sub], ms=7, mec=FOCAL, mew=1.4,
                    mfc=FOCAL if sig else SURFACE, ls="none", zorder=3)
            if sub == "unseen" and metric == "within_auc":
                ax.annotate("(8 drugs, underpowered)", (r.delta, y), xytext=(0, -7),
                            textcoords="offset points", ha="center", va="top", fontsize=7.5,
                            color=INK2)
        ymax = base
    ax.axvline(0, color=INK, lw=0.9, zorder=1)
    ax.set_yticks(ticks, tick_labels)
    ax.set_ylim(ymax + 0.6, -0.6)
    ax.set_xlabel("Bilinear − additive (metric difference)")
    ax.set_title("Bilinear − additive, 95% CI", loc="left", fontsize=10.5, color=INK)
    _style_ax(ax)
    ax.grid(False, axis="y")
    ax.xaxis.label.set_color(INK2)
    ax.tick_params(axis="y", labelsize=9, colors=INK, length=0)
    handles = [Line2D([], [], marker=MARKERS[s], ls="none", ms=6.5, mfc=FOCAL, mec=FOCAL,
                      label=s) for s in SUBSETS]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3,
              fontsize=8, frameon=False, labelcolor=INK, handletextpad=0.3,
              columnspacing=1.2, borderaxespad=0)
    ax.text(0.5, -0.27, "Filled marker: 95% CI excludes 0; hollow: CI includes 0",
            transform=ax.transAxes, ha="center", va="top", fontsize=8, color=INK2)


def plot_curves(preds: pd.DataFrame, results: pd.DataFrame, deltas: pd.DataFrame,
                out_stem: Path) -> list[Path]:
    """Writes out_stem.with_suffix('.png') (dpi 200) and '.pdf'; returns both paths."""
    out_stem = Path(out_stem)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=SURFACE,
                                     gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    _curve_panels(a1, a2, preds, results)
    _forest(a3, deltas)
    fig.tight_layout(w_pad=2.0)
    paths = []
    for ext, kw in ((".png", dict(dpi=200)), (".pdf", {})):
        p = out_stem.with_suffix(ext)
        fig.savefig(p, facecolor=SURFACE, **kw)
        paths.append(p)
    plt.close(fig)
    return paths
