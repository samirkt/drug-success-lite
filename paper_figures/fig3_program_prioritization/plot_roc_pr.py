#!/usr/bin/env python3
"""Figure 3b (ROC) and 3c (precision-recall) for program prioritization. No retraining.

Cohort: all 2,637 temporally held-out programs (start >= 2020; 1,137 drugs, 624 approved), the Fig 3A cohort.
Scores come from run_selection.load_scores(): the released full and molecule + disease models, and the historical
drug and disease approval rates (training programs only, pseudocount M = 1). Curves are pooled over all programs.
Ties in a score (common for the historical rates) are handled by sklearn as diagonal (ROC) / single-step (PR)
segments, so row order cannot change a curve.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/fig3_program_prioritization/plot_roc_pr.py

Writes fig3b_roc.{svg,png} and fig3c_pr.{svg,png}.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "analysis"))
import plotkit as pk  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_selection", HERE / "run_selection.py")
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)

STYLE = {  # column -> (legend label, color); same colors as Fig 3 (plot.py STYLE)
    "full": ("Full model", pk.BLUE),
    "md": ("Molecule + disease", pk.AQUA),
    "drug_rate": ("Historical drug rate", pk.ORANGE),
    "disease": ("Historical disease rate", pk.GOLD),
}
EXPECT = (2637, 1137, 624)
SIZE = (3.6, 3.6)


def setup(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True, axis="both")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def legend(ax) -> None:
    """Below the axes, so no curve or reference line is hidden; same in every ROC / PR panel."""
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.16), fontsize=7.5, frameon=False, handlelength=1.8)


def save(fig: plt.Figure, path: Path) -> None:
    for ext in ("svg", "png"):
        out = path.with_suffix(f".{ext}")
        fig.savefig(out, dpi=300 if ext == "png" else None, bbox_inches="tight")
        print(out.relative_to(HERE))
    plt.close(fig)


def main() -> None:
    t, _ = rs.load_scores()
    assert (len(t), t["drug"].nunique(), int(t["label"].sum())) == EXPECT, "not the 2,637-program cohort"
    y = t["label"].to_numpy().astype(int)
    prev = y.mean()
    assert np.isclose(roc_auc_score(y, np.zeros(len(y))), 0.5)
    assert np.isclose(average_precision_score(y, np.zeros(len(y))), prev)
    n, nd, na = EXPECT
    title = f"Programs starting 2020 or later\n(n = {n:,}; {prev:.1%} approved)"

    fig, ax = plt.subplots(figsize=SIZE)
    for m, (label, color) in STYLE.items():
        s = t[m].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y, s)
        auc = roc_auc_score(y, s)
        print(f"ROC  {label:<26} AUC {auc:.3f}")
        ax.plot(fpr, tpr, color=color, lw=1.6, label=f"{label} (AUC {auc:.2f})")
    ax.plot([0, 1], [0, 1], color=pk.MUTED, ls="--", lw=1.1, label="Random (AUC 0.50)")
    setup(ax, "False positive rate", "True positive rate")
    ax.set_title(title, fontsize=9.5)
    legend(ax)
    save(fig, HERE / "fig3b_roc")

    fig, ax = plt.subplots(figsize=SIZE)
    for m, (label, color) in STYLE.items():
        s = t[m].to_numpy(dtype=float)
        prec, rec, _ = precision_recall_curve(y, s)
        ap = average_precision_score(y, s)
        print(f"PR   {label:<26} AP  {ap:.3f}")
        ax.step(rec, prec, where="post", color=color, lw=1.6, label=f"{label} (AP {ap:.2f})")
    ax.plot([0, 1], [prev, prev], color=pk.MUTED, ls="--", lw=1.1, label=f"Random (AP {prev:.2f})")
    setup(ax, "Recall", "Precision")
    ax.set_title(title, fontsize=9.5)
    legend(ax)
    save(fig, HERE / "fig3c_pr")


if __name__ == "__main__":
    main()
