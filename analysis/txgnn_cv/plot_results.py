"""Plotting plugin: cross-validated ours vs TxGNN (weak mask). See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "TxGNN comparison, 10-fold CV: is ours > TxGNN on single-node diseases real?"
DESCRIPTION = (
    "Every (drug, ICD set) pair in the full dataset scored out of fold: ours and the prior refit per fold; TxGNN = released "
    "checkpoint with the held-out fold's own KG edges removed. Seen drugs: each drug's indications split into two halves held out "
    "in different folds, comparisons within a half. Unseen drugs: whole drugs held out. Bar = median over 5 repeats of 10-fold CV; "
    "error bars = median of per-repeat 95% drug-cluster bootstrap CIs; k/5 = repeats whose CI excludes 0. No-KG-edge subsets "
    "are the leakage-robust view (the checkpoint was trained on KG edges)."
)
SUBSETS = [("covered", "all covered"), ("covered_single_node", "single node"),
           ("covered_single_node_no_kg_edge", "single node,\nno KG edge"),
           ("covered_single_node_no_direct_or_sibling_edge", "single node, no\ndirect/sibling edge")]
METHODS = [("ours", "Ours (molecule + disease)"), ("txgnn_weak", "TxGNN (weak mask)"), ("prior", "Disease prior")]


def plot():
    s = pd.read_csv(HERE / "summary_full.csv")
    orig = pd.read_csv(HERE.parent / "txgnn_comparison" / "results.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})

    groups, series = [], {lbl: ([], [], []) for _, lbl in METHODS}
    for sub, glbl in SUBSETS:
        d = pk.row(s, design="split", subset=sub, metric="txgnn_weak-ours")
        groups.append(f"{glbl}\n({int(d.n_drugs)} drugs / {int(d.n_pairs):,})")
        for m, lbl in METHODS:
            r = pk.row(s, design="split", subset=sub, metric=m)
            for i, c in enumerate(["median", "median_ci_lo", "median_ci_hi"]):
                series[lbl][i].append(r[c])
    pk.grouped_bar_ci(a1, groups, series, colors=[pk.BLUE, pk.ORANGE, pk.GREY], ref=0.5, ref_label="chance",
                      ylim=(0.45, 0.9), ylabel="Within-drug AUROC (95% CI)", annotate=True)
    a1.set_title("Seen drugs (half-split CV): within-drug AUROC")
    a1.tick_params(axis="x", labelsize=7.5)

    series, ks = {}, {}
    for design, lbl in (("split", "CV, seen drugs"), ("drug", "CV, unseen drugs")):
        rr = [pk.row(s, design=design, subset=sub, metric="txgnn_weak-ours") for sub, _ in SUBSETS]
        series[lbl] = ([r["median"] for r in rr], [r["median_ci_lo"] for r in rr], [r["median_ci_hi"] for r in rr])
        ks[lbl] = [(int(r.ci_excludes_0_neg), int(r.ci_excludes_0_pos), int(r.repeats)) for r in rr]
    oo = [pk.row(orig, subset=sub, metric="txgnn_weak-ours") for sub, _ in SUBSETS]
    series["original test set"] = ([r["auc"] for r in oo], [r["ci_lo"] for r in oo], [r["ci_hi"] for r in oo])
    pk.grouped_bar_ci(a2, [g.split("\n(")[0] for g in groups], series, colors=[pk.BLUE, pk.AQUA, pk.GREY], ref=0.0,
                      ylabel="TxGNN − ours (95% CI)")
    ylo, yhi = a2.get_ylim()
    for i, lbl in enumerate(ks):
        for j, (neg, pos, n) in enumerate(ks[lbl]):
            a2.text(j - 0.4 + 0.8 / 3 * (i + 0.5), yhi - 0.02 * (yhi - ylo), f"{max(neg, pos)}/{n}", ha="center",
                    va="top", fontsize=7, color=pk.MUTED)
    a2.set_title("TxGNN − ours: CV vs the original test-set estimate")
    a2.tick_params(axis="x", labelsize=7.5)
    return pk.finish(fig, TITLE, DESCRIPTION, wrap=160)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
