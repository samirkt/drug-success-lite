"""Plotting plugin: ClinVec disease embeddings vs ICD features. See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "ClinVec: do ClinVec disease embeddings improve on ICD features?"
DESCRIPTION = (
    "ClinVec − ICD baseline for four metrics in three comparisons. Bar = mean over 5 seeds; error bars = mean of the "
    "per-seed 95% drug-cluster bootstrap CI bounds. On the covered subset ClinVec roughly matches ICD; on the full "
    "cohort (missing embeddings imputed) it is clearly worse."
)
COMPARISONS = [("A:", "A: covered subset\n(train on all rows)"), ("A':", "A′: covered subset\n(train on covered rows)"),
               ("B:", "B: full cohort")]
METRICS = [("d_roc", "d_roc_ci", "ROC-AUC"), ("d_pr", "d_pr_ci", "PR-AUC"),
           ("d_wd_auc", "d_wd_auc_ci", "within-drug AUROC"), ("d_top1", "d_top1_ci", "top-1 hit rate")]


def plot():
    df = pd.read_csv(HERE / "results_all_seeds.csv")
    groups, series = [], {lbl: ([], [], []) for _, _, lbl in METRICS}
    for prefix, glabel in COMPARISONS:
        g = df[df["comparison"].str.startswith(prefix + " ")]
        assert g["seed"].nunique() == 5, prefix
        groups.append(f"{glabel}\n(n={int(g['n_eligible_drugs'].iloc[0])} drugs)")
        for col, ci, lbl in METRICS:
            cis = np.array([pk.parse_ci(s) for s in g[ci]])
            series[lbl][0].append(g[col].mean())
            series[lbl][1].append(cis[:, 0].mean())
            series[lbl][2].append(cis[:, 1].mean())
    fig, ax = plt.subplots(figsize=(11, 4.8))
    pk.grouped_bar_ci(ax, groups, series, colors=[pk.BLUE, pk.ORANGE, pk.AQUA, pk.PURPLE], ref=0.0,
                      ylabel="ClinVec − ICD (seed mean, 95% CI)")
    return pk.finish(fig, TITLE, DESCRIPTION, wrap=140)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
