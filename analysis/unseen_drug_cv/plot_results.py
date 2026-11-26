"""Plotting plugin: within-drug disease selection on unseen drugs (drug-grouped CV). See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Unseen-drug CV: can the model select diseases for drugs it has never seen?"
DESCRIPTION = (
    "Drug-grouped 5-fold CV × 10 repeats over all rows. Bar = median pooled within-drug AUROC over repeats; error bars = "
    "median of the per-repeat 95% drug-cluster bootstrap CIs. Left: unseen drugs (711). Right: paired comparisons scored "
    "both seen and unseen (487 drugs). Unseen-drug models do not beat the disease prior; seen − unseen ≈ +0.07 (CI > 0 in 10/10 repeats)."
)


def plot():
    df = pd.read_csv(HERE / "summary_full.csv")
    df = df[df["subset"] == "all"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.2, 1]})
    items = [("md_unseen", "molecule +\ndisease"), ("full_unseen", "full model"), ("dis_unseen", "disease-only\nmodel"),
             ("prior_unseen", "disease prior\n(no model)")]
    rr = [pk.row(df, basis="all", metric=m) for m, _ in items]
    pk.bar_ci(a1, [lbl for _, lbl in items], [r["median"] for r in rr], [r["median_ci_lo"] for r in rr],
              [r["median_ci_hi"] for r in rr], colors=[pk.BLUE, pk.AQUA, pk.ORANGE, pk.GREY], ref=0.5,
              ref_label="chance", ylim=(0.45, 0.8), ylabel="Within-drug AUROC (95% CI)")
    a1.axhline(rr[-1]["median"], color=pk.GREY, ls=":", lw=1, label="disease prior level")
    pk.legend(a1)
    a1.set_title(f"Unseen drugs ({int(rr[0]['n_drugs'])} drugs)")
    series = {}
    for cond, lbl in [("seen", "seen in training"), ("unseen", "unseen")]:
        r2 = [pk.row(df, basis="paired", metric=f"{f}_{cond}") for f in ("md", "full")]
        series[lbl] = ([r["median"] for r in r2], [r["median_ci_lo"] for r in r2], [r["median_ci_hi"] for r in r2])
    pk.grouped_bar_ci(a2, ["molecule + disease", "full model"], series, colors=[pk.BLUE, pk.ORANGE], ref=0.5,
                      ylim=(0.45, 0.8), ylabel="Within-drug AUROC (95% CI)", annotate=True)
    n = int(pk.row(df, basis="paired", metric="md_seen")["n_drugs"])
    a2.set_title(f"Paired: same comparisons, seen vs unseen ({n} drugs)")
    return pk.finish(fig, TITLE, DESCRIPTION)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
