"""Plotting plugin: top-1 hit rate, models vs 3-char ICD-set base rate at several smoothing levels. See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Disease selection: models vs historical base rate (3-character ICD set)"
DESCRIPTION = (
    "Top: share of eligible drugs whose top-scored indication was approved (ties averaged). Base rate (BR) = training "
    "approval rate of programs with the identical set of 3-character ICD categories, smoothed toward the training mean "
    "with pseudocount M; unseen sets get the mean. Error bars: 95% drug-cluster bootstrap CI. CV = 10 repeats x 5 "
    "drug-grouped folds, per-drug hits averaged over repeats. The full model's edge over BR is small and not significant on the temporal test (+3.4 to +5.1 pp, CIs include 0 at every M) "
    "and +2.5 to +3.9 pp in CV (CI excludes 0 at M=0 and 1 only); molecule + disease ties BR in both.\n"
    "Bottom: candidates restricted to each bucket, drugs kept if still mixed-outcome. The edge comes from common diseases "
    "(CV +7.7 pp [+4.5, +10.8]); in sparse diseases the model ties BR (CV \u22121.5 pp [\u22128.2, +5.1]); "
    "sparse-minus-common interaction in CV \u22129.2 pp [\u221216.9, \u22121.5]. *Unseen: BR is the training mean for "
    "every candidate, so that bar is model vs random."
)
# models keep their selection_simulation colours; base rates use one orange ramp, light -> dark as M grows
COLORS = {"full model": pk.BLUE, "molecule + disease": pk.AQUA,
          "base rate (M=0)": "#f6b899", "base rate (M=1)": "#f08f62",
          "base rate (M=5)": "#eb6834", "base rate (M=10)": "#b8481d"}
SHORT = {"full model": "full\nmodel", "molecule + disease": "molecule\n+ disease",
         "base rate (M=0)": "BR\nM=0", "base rate (M=1)": "BR\nM=1",
         "base rate (M=5)": "BR\nM=5", "base rate (M=10)": "BR\nM=10"}


BUCKETS = ["unseen (0)", "rare (1-4)", "sparse (0-4)", "uncommon (5-19)", "common (20+)"]
SETTING_COLORS = {"temporal test": pk.GREY, "cross-validation": pk.BLUE}


def plot():
    df = pd.read_csv(HERE / "results.csv")
    fig, ax_d = plt.subplot_mosaic([["t", "c"], ["b", "b"]], figsize=(11, 11), height_ratios=[1, 0.95])
    top = [ax_d["t"], ax_d["c"]]
    top[1].sharey(top[0])
    for ax, setting in zip(top, ["temporal test", "cross-validation"]):
        d = df[df["setting"] == setting]
        rnd = d[d["selector"] == "random"].iloc[0]
        d = d[d["selector"] != "random"]
        pk.bar_ci(ax, [SHORT[s] for s in d["selector"]], d["top1_hit_rate"], d["lo"], d["hi"],
                  colors=[COLORS[s] for s in d["selector"]], fmt="{:.1%}", ylim=(0, 0.8),
                  ref=rnd["top1_hit_rate"], ref_label=f"random {rnd['top1_hit_rate']:.1%}",
                  ylabel="Top-1 hit rate (95% CI)" if ax is top[0] else None)
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title(f"All diseases, {setting}\n{int(d['n_drugs'].iloc[0])} drugs; dashed = random "
                     f"{rnd['top1_hit_rate']:.1%}")

    b = pd.read_csv(HERE / "results_by_bucket.csv")
    b = b[b["selector"] == "base rate (M=1)"]
    ax = ax_d["b"]
    series = {}
    for setting, color in SETTING_COLORS.items():
        r = b[b["setting"] == setting].set_index("bucket").loc[BUCKETS]
        name = f"{setting} (drugs: " + " / ".join(str(int(n)) for n in r["n_drugs"]) + ")"
        series[name] = (r["delta_full_minus"].to_numpy(), r["delta_full_lo"].to_numpy(), r["delta_full_hi"].to_numpy())
    labels = ["unseen (0)*", "rare (1-4)", "sparse (0-4)", "uncommon (5-19)", "common (20+)"]
    pk.grouped_bar_ci(ax, labels, series, colors=list(SETTING_COLORS.values()), ref=0.0, annotate=True,
                      fmt="{:+.1%}", ylabel="Full model − base rate (M=1)")
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Training programs with the same 3-character ICD set")
    ax.set_title("By disease history: full model minus base rate, paired top-1 difference (95% CI)")
    return pk.finish(fig, TITLE, DESCRIPTION, wrap=150)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
