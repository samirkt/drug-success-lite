"""Plotting plugin: full-model within-drug AUROC on seen vs unseen molecules. See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Novel-molecule slice: does disease selection generalise to unseen molecules?"
DESCRIPTION = (
    "Full-model pooled within-drug AUROC for drugs seen vs unseen in training, and their difference. "
    "Error bars: 95% drug-cluster bootstrap CI. Only 8 unseen drugs (38 pairs) are eligible, so read the "
    "unseen CI, not its point estimate."
)


def plot():
    df = pd.read_csv(HERE / "results.csv")
    lv = df[df["stratum"].isin(["seen", "unseen"])]
    d = pk.row(df, stratum="seen - unseen")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4.6), gridspec_kw={"width_ratios": [2, 1]})
    labels = [f"{s}\n({int(nd)} drugs / {int(npr)} pairs)" for s, nd, npr in zip(lv["stratum"], lv["n_drugs"], lv["n_pairs"])]
    pk.bar_ci(a1, labels, lv["within_drug_auc"], lv["auc_lo"], lv["auc_hi"], colors=[pk.BLUE, pk.ORANGE],
              ref=0.5, ref_label="chance (0.5)", ylabel="Within-drug AUROC (95% CI)", ylim=(0.4, 1.0))
    a1.set_title("Within-drug AUROC by stratum")
    pk.legend(a1)
    pk.bar_ci(a2, ["seen − unseen"], [d["within_drug_auc"]], [d["auc_lo"]], [d["auc_hi"]], colors=[pk.GREY],
              ref=0.0, ylabel="Δ within-drug AUROC (95% CI)", width=0.45)
    a2.set_title("Difference")
    a2.set_xlim(-0.8, 0.8)
    return pk.finish(fig, TITLE, DESCRIPTION, wrap=130)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
