"""Plotting plugin: ours vs disease prior by disease KG-evidence level. See analysis/plotkit.py.

TxGNN is deliberately omitted: the saved results use the strong-mask scores (run.py: TX = "txgnn_strong"),
which are not the relevant comparison. The weak-mask comparison lives in txgnn_comparison/.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Evidence-stratified: within-drug AUROC by disease KG evidence"
DESCRIPTION = (
    "Pooled within-drug AUROC on TxGNN-covered comparisons, split by the number of non-evaluated drugs with a KG indication edge "
    "to the disease (low 0 / medium 1-4 / high 5+). Error bars: 95% drug-cluster bootstrap CI. TxGNN is omitted because the saved "
    "results use the strong mask; see the TxGNN comparison for the weak-mask result. Medium and high levels are small and their CIs are wide."
)
LEVELS = [("low", "low (0)"), ("medium", "medium (1-4)"), ("high", "high (5+)"), ("all", "all")]
METHODS = [("ours", "Ours (molecule + disease)"), ("prior", "Disease prior")]


def plot():
    df = pd.read_csv(HERE / "results.csv")
    df = df[df["analysis"] == "primary"]
    groups, series = [], {lbl: ([], [], []) for _, lbl in METHODS}
    for lv, lbl in LEVELS:
        r0 = pk.row(df, level=lv, metric="ours")
        groups.append(f"{lbl}\n({int(r0['n_drugs'])} drugs / {int(r0['n_comparisons'])} comps)")
        for m, mlbl in METHODS:
            r = pk.row(df, level=lv, metric=m)
            for i, c in enumerate(["est", "lo", "hi"]):
                series[mlbl][i].append(r[c])
    fig, ax = plt.subplots(figsize=(11, 4.8))
    pk.grouped_bar_ci(ax, groups, series, colors=[pk.BLUE, pk.GREY], ref=0.5, ref_label="chance", ylim=(0.3, 1.0),
                      ylabel="Within-drug AUROC (95% CI)", annotate=True)
    ax.set_xlabel("Disease KG-evidence level")
    pk.legend(ax)
    return pk.finish(fig, TITLE, DESCRIPTION, wrap=140)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
