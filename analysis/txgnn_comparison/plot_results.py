"""Plotting plugin: ours vs TxGNN (weak mask) vs disease prior on TxGNN-covered comparisons. See analysis/plotkit.py.

Weak mask only (the pair's own KG edge removed); the strong mask is not used.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "TxGNN comparison: ours vs TxGNN (weak mask) on TxGNN-covered comparisons"
DESCRIPTION = (
    "Pooled within-drug AUROC on comparisons TxGNN can score, overall and in KG-evidence subsets. TxGNN = weak mask "
    "(each pair's own KG edge removed). Error bars: 95% drug-cluster bootstrap CI. On the covered set TxGNN − ours is "
    "−0.022 [−0.134, +0.072]: statistically indistinguishable."
)
SUBSETS = [("covered", "all covered"), ("covered_no_kg_indication_edge", "no KG indication\nedge for pair"),
           ("covered_single_node", "disease maps to\none KG node"), ("covered_drug_has_no_kg_edges", "drug has no\nKG edges")]
METHODS = [("ours", "Ours (molecule + disease)"), ("txgnn_weak", "TxGNN (weak mask)"), ("prior", "Disease prior")]


def plot():
    df = pd.read_csv(HERE / "results.csv")
    groups, series = [], {lbl: ([], [], []) for _, lbl in METHODS}
    for s, glabel in SUBSETS:
        r0 = pk.row(df, subset=s, metric="ours")
        groups.append(f"{glabel}\n({int(r0['n_drugs'])} drugs / {int(r0['n_pairs'])} pairs)")
        for m, lbl in METHODS:
            r = pk.row(df, subset=s, metric=m)
            for i, c in enumerate(["auc", "ci_lo", "ci_hi"]):
                series[lbl][i].append(r[c])
    fig, ax = plt.subplots(figsize=(12, 5))
    pk.grouped_bar_ci(ax, groups, series, colors=[pk.BLUE, pk.ORANGE, pk.GREY], ref=0.5, ref_label="chance",
                      ylim=(0.25, 1.0), ylabel="Within-drug AUROC (95% CI)", annotate=True)
    pk.legend(ax)
    ax.tick_params(axis="x", labelsize=8)
    return pk.finish(fig, TITLE, DESCRIPTION, wrap=140)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
