"""Plotting plugin: neural additive vs bilinear drug × disease model. See analysis/plotkit.py.

Uses the pre-specified w_l2=0 run (results.csv / deltas.csv), not the smoke or wl2 robustness runs.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Bilinear interaction: does a learned drug × disease term help a neural model?"
DESCRIPTION = (
    "Left: ROC-AUC and within-drug AUROC for four small nets on the full test set (mean of 5 seeds). "
    "Right: bilinear − additive difference per metric and subset (paired; identical init and batches). Error bars: 95% "
    "drug-cluster bootstrap CI. No CI excludes 0, so there is no detectable interaction gain (drug-only within-drug = 0.5 by construction)."
)
MODELS = [("drug_only", "drug only"), ("disease_only", "disease only"), ("additive", "additive"), ("bilinear", "bilinear")]
METRICS = [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("within_auc", "within-drug AUROC")]


def plot():
    res = pd.read_csv(HERE / "results.csv")
    dl = pd.read_csv(HERE / "deltas.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    rs = [pk.row(res, subset="all", model=m) for m, _ in MODELS]
    pk.grouped_bar_ci(a1, [lbl for _, lbl in MODELS], {
        "ROC-AUC": ([r["roc_auc"] for r in rs], [r["roc_lo"] for r in rs], [r["roc_hi"] for r in rs]),
        "within-drug AUROC": ([r["within_auc"] for r in rs], [r["within_lo"] for r in rs], [r["within_hi"] for r in rs]),
    }, colors=[pk.BLUE, pk.AQUA], ref=0.5, ref_label="chance", ylim=(0.4, 0.8), annotate=True,
        ylabel="AUC (95% CI)")
    a1.set_title("Model performance (all test rows)")
    subsets = ["all", "seen", "unseen"]
    series = {}
    for m, lbl in METRICS:
        rr = [pk.row(dl, subset=s, metric=m) for s in subsets]
        series[lbl] = ([r["delta"] for r in rr], [r["lo"] for r in rr], [r["hi"] for r in rr])
    n_drugs = [int(pk.row(dl, subset=s, metric="roc_auc")["n_drugs"]) for s in subsets]
    pk.grouped_bar_ci(a2, [f"{s}\n({n} drugs)" for s, n in zip(subsets, n_drugs)], series,
                      colors=[pk.BLUE, pk.ORANGE, pk.AQUA], ref=0.0, ylabel="Bilinear − additive (95% CI)")
    a2.set_title("Bilinear − additive, by test subset")
    return pk.finish(fig, TITLE, DESCRIPTION)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
