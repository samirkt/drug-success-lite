"""Plotting plugin: repro models vs historical disease / drug / combined baselines. See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Do the models add value over historical disease and drug approval rates?"
DESCRIPTION = (
    "Left/middle: temporal test (2,637 programs), models vs baselines (smoothed disease rate, smoothed drug rate, logistic "
    "combination of both); error bars are 95% drug-cluster CIs. Right: paired model − combined-baseline differences "
    "(ROC-AUC and PR-AUC) in the temporal test and in CV. The models clearly beat the disease and drug baselines; against the "
    "combined baseline ROC-AUC is about equal (CIs span 0) while PR-AUC and top-10% enrichment are higher (CIs exclude 0). "
    "In drug-grouped CV the drug rate is unavailable by construction, so the combined baseline reduces to the disease rate."
)
NAMES = {"disease": "disease\nrate", "drug_rate": "drug\nrate", "combined": "combined\nbaseline", "md": "molecule+\ndisease", "full": "full\nmodel"}
ORDER = ["disease", "drug_rate", "combined", "md", "full"]


def pick(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


def plot():
    t = pd.read_csv(HERE / "results_temporal.csv")
    c = pd.read_csv(HERE / "results_cv.csv")
    t1 = pick(t, variant="all", M=1, kind="level")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.2, 1.2, 1.1]})
    labels = [NAMES[s] for s in ORDER]

    def series(df, metrics, names):
        out = {}
        for m, n in zip(metrics, names):
            g = pick(df, metric=m).set_index("scorer").loc[ORDER]
            out[n] = (g["estimate"], g["lo"], g["hi"])
        return out

    pk.grouped_bar_ci(axes[0], labels, series(t1, ["roc", "pr"], ["ROC-AUC", "PR-AUC"]), colors=[pk.BLUE, pk.ORANGE],
                      ylabel="AUC (95% cluster CI)", ylim=(0, 0.9), annotate=True)
    axes[0].set_title("Temporal test: discrimination")
    pk.grouped_bar_ci(axes[1], labels, series(t1, ["lift10", "lift20", "lift50"], ["top 10%", "top 20%", "top 50%"]),
                      colors=[pk.BLUE, pk.AQUA, pk.GOLD], ylabel="Approval enrichment (lift over base rate)",
                      ylim=(0, 3.6), ref=1.0, ref_label="base rate", annotate=False)
    axes[1].set_title("Temporal test: enrichment in top-ranked programs")

    settings = [("temporal", "temporal", "all", t), ("CV random-row", "random_row", "all", c), ("CV drug-grouped", "drug_grouped", "all", c)]
    ser = {}
    for model, metric, color in (("full", "roc", "ROC full"), ("md", "roc", "ROC molecule+disease"),
                                 ("full", "pr", "PR full"), ("md", "pr", "PR molecule+disease")):
        est, lo, hi = [], [], []
        for _, design, variant, df in settings:
            d = df[(df.design == design) & (df.variant == variant) & (df.M == 1) & (df.kind == "delta")
                   & (df.metric == metric) & (df.scorer == f"{model} - combined")]
            if "repeat" in d and (d.repeat == -1).any():
                d = d[d.repeat == -1]
            r = d.iloc[0]
            est.append(r.estimate), lo.append(r.lo), hi.append(r.hi)
        ser[color] = (est, lo, hi)
    pk.grouped_bar_ci(axes[2], [s[0] for s in settings], ser, colors=[pk.BLUE, pk.AQUA, pk.ORANGE, pk.GOLD], ref=0.0,
                      ylabel="Δ vs combined baseline (95% CI)", annotate=False)
    axes[2].set_title("Incremental value over the combined baseline")
    for a in axes[:2]:
        a.tick_params(axis="x", labelsize=7.5)
    return pk.finish(fig, TITLE, DESCRIPTION)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
