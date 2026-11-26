"""Plotting plugin: within-drug AUROC by feature set (conditional ablation). See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Conditional ablation: is disease selection more than molecule or disease propensity?"
DESCRIPTION = (
    "Pooled within-drug AUROC (approved vs failed indications of the same drug; 212 drugs / 1,721 pairs). "
    "Error bars: 95% drug-cluster bootstrap CI. Molecule-only (hatched) is 0.5 by construction: it gives every "
    "indication of a drug the same score. The full model's gain over disease-only and molecule+disease is not significant."
)


def plot():
    df = pd.read_csv(HERE / "results.csv")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    pk.bar_ci(ax, df["model"].tolist(), df["within_drug_auc"], df["auc_lo"], df["auc_hi"],
              colors=[pk.GREY, pk.ORANGE, pk.AQUA, pk.BLUE],
              hatches=["//" if m == "molecule only" else None for m in df["model"]],
              ref=0.5, ref_label="chance (0.5)", ylabel="Within-drug AUROC (95% CI)", ylim=(0.4, 0.82))
    ax.set_xlabel("Model (feature set)")
    pk.legend(ax)
    return pk.finish(fig, TITLE, DESCRIPTION, wrap=120)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
