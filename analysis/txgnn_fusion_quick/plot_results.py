"""Plotting plugin: quick TxGNN feature fusion (A / B / C). See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "TxGNN fusion (quick): do raw TxGNN embeddings add to our features?"
DESCRIPTION = (
    "A = our features; B = A + raw TxGNN drug/disease embeddings; C = B + drug×disease product, on the TxGNN-covered set. "
    "Error bars: 95% drug-cluster bootstrap CI. Fusion does not help: ROC-AUC drops slightly (B−A −0.021, C−A −0.025) and "
    "within-drug changes span 0."
)
MODELS = [("A", "A: ours"), ("B", "B: + TxGNN embeddings"), ("C", "C: + embeddings + product")]


def plot():
    df = pd.read_csv(HERE / "results.csv")
    series = {lbl: (df[m], df[f"{m}_lo"], df[f"{m}_hi"]) for m, lbl in MODELS}
    fig, ax = plt.subplots(figsize=(10, 4.8))
    pk.grouped_bar_ci(ax, df["metric"].tolist(), series, colors=[pk.BLUE, pk.AQUA, pk.ORANGE],
                      ylim=(0, 0.95), ylabel="Metric value (95% CI)", annotate=True)
    pk.legend(ax)
    return pk.finish(fig, TITLE, DESCRIPTION, wrap=130)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
