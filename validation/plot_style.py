"""Shared figure style for every validation experiment (S0, E1-E4).

Builds on analysis/plotkit.py (the style used by the paper figures) so validation figures match the manuscript.
Each method has one fixed color across every figure; color follows the method, never its rank.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis"))
import plotkit as pk  # noqa: E402,F401  (re-exported: pk.bar_ci, pk.sig_brackets, pk.stars, ...)

INK, MUTED, GREY = pk.INK, pk.MUTED, pk.GREY
OK, BAD = "#0aac23", "#dc3c3d"   # status colors: reserved for match / mismatch, never for a method

# method key -> (label, color). Same keys as the paper figures where they overlap.
METHODS = {
    "full":        ("Full model", pk.BLUE),
    "md":          ("Molecule + disease", pk.AQUA),
    "combined":    ("Historical combined rate", pk.PURPLE),
    "drug_rate":   ("Historical drug rate", pk.ORANGE),
    "disease":     ("Historical disease rate", pk.GOLD),
    "logreg":      ("Logistic regression (L2)", "#ee7fac"),
    "molecule":    ("Molecule-only XGBoost", "#6a4ce2"),
    "disease_xgb": ("Disease-only XGBoost", "#008a17"),
    "random":      ("Random", GREY),
}


def label(m: str) -> str:
    return METHODS[m][0]


def color(m: str) -> str:
    return METHODS[m][1]


def setup() -> None:
    pk.style()


def save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=pk.DPI, bbox_inches="tight")
    plt.close(fig)
