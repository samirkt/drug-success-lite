"""Plotting plugin: our models vs TxGNN on within-drug disease selection, by disease frequency. See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Disease selection vs TxGNN, by disease frequency in training (temporal test, TxGNN-covered pairs)"
DESCRIPTION = (
    "Top: pooled within-drug AUROC and tie-averaged top-1 hit rate over the 146 drugs / 785 comparisons TxGNN covers "
    "(txgnn_comparison basis). TxGNN = released checkpoint, weak mask (pair's own KG edges removed). Ours = released "
    "repro full and molecule + disease models. BR = training approval rate of the same 3-character ICD set (M=1). "
    "Bottom: model - TxGNN within-drug AUROC by number of training programs with the same 3-character ICD set; each "
    "drug keeps only its pairs in the bucket and must stay mixed-outcome. Error bars: 95% drug-cluster bootstrap CI. "
    "Brackets (top) and stars on difference bars (bottom): two-sided paired bootstrap p vs TxGNN (* < 0.05, ** < 0.01, "
    "*** < 0.001; 1,000 resamples resolve p to about 0.002), unadjusted; n.s. = p >= 0.05. The unseen bucket "
    "(0 training programs; 3 drugs) is not shown."
)
SEL = {"full": ("full\nmodel", pk.BLUE), "md": ("molecule\n+ disease", pk.AQUA), "txgnn": ("TxGNN\n(weak mask)", pk.PURPLE),
       "br": ("BR\nM=1", "#f08f62")}
BUCKETS = ["all", "rare (1-4)", "sparse (0-4)", "uncommon (5-19)", "common (20+)"]


def plot():
    df = pd.read_csv(HERE / "results.csv")
    fig, ax = plt.subplot_mosaic([["a", "t"], ["b", "b"]], figsize=(11, 10), height_ratios=[1, 1])
    a = df[df["bucket"] == "all"]
    for key, metric, ylabel in (("a", "auc", "Within-drug AUROC (95% CI)"), ("t", "top1", "Top-1 hit rate (95% CI)")):
        d = a[(a["metric"] == metric) & a["selector"].isin(SEL)].set_index("selector").loc[list(SEL)]
        ref = a[(a["metric"] == "top1") & (a["selector"] == "random")]["estimate"].iloc[0] if metric == "top1" else 0.5
        pk.bar_ci(ax[key], [SEL[s][0] for s in d.index], d["estimate"], d["lo"], d["hi"],
                  colors=[SEL[s][1] for s in d.index], ylim=(0.3, 0.9), ref=ref,
                  ref_label="random" if metric == "top1" else "chance", ylabel=ylabel)
        x = {s: i for i, s in enumerate(d.index)}
        items = []
        for m in ("md", "full"):   # adjacent pair first, longer span on top
            p = a[(a["metric"] == f"d{metric}") & (a["selector"] == f"{m}-txgnn")]["p"].iloc[0]
            items.append((x[m], x["txgnn"], pk.stars(p)))
        pk.sig_brackets(ax[key], items, y0=float(d["hi"].max()) + 0.05, step=0.045)
        ax[key].set_title(f"All covered pairs ({int(d['n_drugs'].iloc[0])} drugs; brackets: vs TxGNN)")

    dd = df[df["metric"] == "dauc"]
    series, marks = {}, {}
    for sel, name in (("full-txgnn", "full model − TxGNN"), ("md-txgnn", "molecule + disease − TxGNN")):
        r = dd[dd["selector"] == sel].set_index("bucket").loc[BUCKETS]
        series[name] = (r["estimate"].to_numpy(), r["lo"].to_numpy(), r["hi"].to_numpy())
        marks[name] = [pk.stars(p) for p in r["p"]]
    n = dd[dd["selector"] == "full-txgnn"].set_index("bucket").loc[BUCKETS, "n_drugs"]
    pk.grouped_bar_ci(ax["b"], [f"{b}\n{int(k)} drugs" for b, k in zip(BUCKETS, n)], series,
                      colors=[pk.BLUE, pk.AQUA], ref=0.0, annotate=True, fmt="{:+.3f}",
                      ylabel="Model − TxGNN, within-drug AUROC", marks=marks)
    ax["b"].set_xlabel("Training programs with the same 3-character ICD set")
    ax["b"].set_title("By disease history: paired difference to TxGNN (95% CI)")
    return pk.finish(fig, TITLE, DESCRIPTION, wrap=150)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
