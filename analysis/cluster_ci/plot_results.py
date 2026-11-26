"""Plotting plugin: main-table ROC/PR with drug-cluster CIs and CI widening. See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Cluster CIs: main-table ROC/PR with drug-level clustering"
DESCRIPTION = (
    "Left: test-set ROC-AUC and PR-AUC per model; error bars are 95% drug-cluster bootstrap CIs (resample drugs, not rows). "
    "Right: cluster CI width divided by the published row-iid CI width (1 = no change). Cluster CIs are 12-49% wider. "
    "The full model beats molecule-only, HINT and ChemAP, but is indistinguishable from molecule+disease (full − molecule+disease ΔROC −0.002 [−0.019, +0.014])."
)


def plot():
    df = pd.read_csv(HERE / "results.csv")
    labels = df["model"].str.replace(" (transfer)", "\n(transfer)", regex=False).str.replace(" + ", " +\n", regex=False).tolist()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    pk.grouped_bar_ci(a1, labels, {
        "ROC-AUC": (df["roc_auc"], df["roc_cluster_lo"], df["roc_cluster_hi"]),
        "PR-AUC": (df["pr_auc"], df["pr_cluster_lo"], df["pr_cluster_hi"]),
    }, colors=[pk.BLUE, pk.ORANGE], ylabel="AUC (95% cluster CI)", ylim=(0, 0.9), annotate=True)
    a1.set_title("Performance with drug-cluster CIs")
    pk.grouped_bar_ci(a2, labels, {
        "ROC-AUC": (df["roc_width_ratio"], df["roc_width_ratio"], df["roc_width_ratio"]),
        "PR-AUC": (df["pr_width_ratio"], df["pr_width_ratio"], df["pr_width_ratio"]),
    }, colors=[pk.BLUE, pk.ORANGE], ref=1.0, ref_label="iid width", ylabel="CI width ratio (cluster / iid)",
        ylim=(0, 1.75), annotate=True, fmt="{:.2f}")
    a2.set_title("How much wider the cluster CIs are")
    for a in (a1, a2):
        a.tick_params(axis="x", labelsize=7.5)
    return pk.finish(fig, TITLE, DESCRIPTION)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
