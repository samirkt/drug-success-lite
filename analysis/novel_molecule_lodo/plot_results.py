"""Plotting plugin: novel-molecule slice re-run as leave-one-drug-out CV over the whole pool. See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

RESULTS = HERE / "results_full.csv"
SLICE = HERE.parent / "novel_molecule_slice" / "results.csv"

TITLE = "Novel-molecule slice, cross-validated: leave-one-drug-out vs leave-one-pair-out"
DESCRIPTION = (
    "Pooled within-drug AUROC over all rows (14,134). Unseen = leave-one-drug-out (drug's rows all held out); seen = "
    "leave-one-pair-out (only the two compared rows held out, the drug's other rows stay in training). Left and middle: "
    "identical comparisons scored both ways. Right: the full-model unseen estimate in the temporal-test slice vs LODO "
    "over every mixed-outcome drug. Error bars: 95% drug-cluster bootstrap CI (paired). Unseen-drug selection equals the "
    "disease prior (full 0.659 vs 0.658); seen − unseen is +0.06 (full) / +0.075 (mol+dis), both CIs > 0."
)


def plot():
    df = pd.read_csv(RESULTS)
    sl = pd.read_csv(SLICE)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13.5, 4.9), gridspec_kw={"width_ratios": [1.3, 0.8, 0.9]})
    models = [("full", "full model"), ("md", "molecule + disease")]

    series = {}
    for cond, lbl in [("seen", "seen (leave-one-pair-out)"), ("unseen", "unseen (leave-one-drug-out)")]:
        rr = [pk.row(df, basis="paired", metric=f"{m}_{cond}") for m, _ in models]
        series[lbl] = ([r["auc"] for r in rr], [r["ci_lo"] for r in rr], [r["ci_hi"] for r in rr])
    pk.grouped_bar_ci(a1, [lbl for _, lbl in models], series, colors=[pk.BLUE, pk.ORANGE], ref=0.5,
                      ref_label="chance", ylim=(0.45, 0.85), ylabel="Within-drug AUROC (95% CI)", annotate=True,
                      show_legend=False)
    prior = pk.row(df, basis="paired", metric="prior_unseen")
    a1.axhline(prior["auc"], color=pk.GREY, ls=":", lw=1.2, label=f"disease prior ({prior['auc']:.3f})")
    pk.legend(a1, ncol=2)
    a1.set_title(f"Same comparisons, seen vs unseen ({int(prior['n_drugs'])} drugs / {int(prior['n_pairs']):,} pairs)")

    dd = [pk.row(df, basis="paired", metric=f"{m}_seen-{m}_unseen") for m, _ in models]
    pk.bar_ci(a2, [lbl for _, lbl in models], [r["auc"] for r in dd], [r["ci_lo"] for r in dd],
              [r["ci_hi"] for r in dd], colors=[pk.GREY, pk.GREY], ref=0.0, width=0.5,
              ylabel="Δ within-drug AUROC (95% CI)")
    a2.set_title("Seen − unseen (paired)")

    t = pk.row(sl, stratum="unseen")
    lo = pk.row(df, basis="unseen_all", metric="full_unseen")
    labels = [f"temporal test slice\n({int(t['n_drugs'])} drugs / {int(t['n_pairs'])} pairs)",
              f"leave-one-drug-out\n({int(lo['n_drugs'])} drugs / {int(lo['n_pairs']):,} pairs)"]
    pk.bar_ci(a3, labels, [t["within_drug_auc"], lo["auc"]], [t["auc_lo"], lo["ci_lo"]], [t["auc_hi"], lo["ci_hi"]],
              colors=[pk.GREY, pk.ORANGE], ref=0.5, ylim=(0.4, 1.0), ylabel="Within-drug AUROC (95% CI)", width=0.55)
    a3.set_title("Full model, unseen drugs: CI before vs after")
    return pk.finish(fig, TITLE, DESCRIPTION, wrap=160)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
