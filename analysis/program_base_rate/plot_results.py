"""Plotting plugin: program-level AUROC, released repro models vs a historical approval-rate baseline. See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Program-level ranking: models vs historical approval rate (temporal test)"
DESCRIPTION = (
    "Left: AUROC over all 2,637 test programs (starts >= 2020; 624 approved; 1,137 drugs). Base rate (BR) = approval "
    "rate of training programs (starts <= 2019) with the identical set of 3-character ICD categories, smoothed toward "
    "the training mean with pseudocount M; no test labels used. Right: paired full model - BR (M=1) AUROC by stratum. "
    "Error bars: 95% drug-cluster bootstrap CI. The full model beats BR at every M (+0.10 to +0.13) and on drugs unseen "
    "in training (+0.09 [+0.01, +0.16]). Ranking only: the full model is uncalibrated (slope 0.71), and on programs "
    "starting <= 2021 BR has the lower ECE (0.037 vs 0.088)."
)
COLORS = {"full model": pk.BLUE, "molecule + disease": pk.AQUA, "molecule only": pk.PURPLE, "disease only": pk.GREY,
          "base rate (M=0)": "#f6b899", "base rate (M=1)": "#f08f62", "base rate (M=5)": "#eb6834",
          "base rate (M=10)": "#b8481d"}
SHORT = {"full model": "full\nmodel", "molecule + disease": "molecule\n+ disease", "molecule only": "molecule\nonly",
         "disease only": "disease\nonly", "base rate (M=0)": "BR\nM=0", "base rate (M=1)": "BR\nM=1",
         "base rate (M=5)": "BR\nM=5", "base rate (M=10)": "BR\nM=10"}
STRATA = {"all": "all", "drug seen in training": "drug seen", "drug unseen in training": "drug unseen",
          "start <= 2021": "start\n<= 2021"}


def plot():
    df = pd.read_csv(HERE / "results.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.7, 1]})
    d = df[df["stratum"] == "all"]
    pk.bar_ci(a, [SHORT[s] for s in d["selector"]], d["auroc"], d["auroc_lo"], d["auroc_hi"],
              colors=[COLORS[s] for s in d["selector"]], ylim=(0.5, 0.85), ref=0.5, ref_label="chance",
              ylabel="AUROC (95% CI)")
    a.set_title("All test programs")
    r = df[df["selector"] == "base rate (M=1)"].set_index("stratum").loc[list(STRATA)]
    labels = [f"{STRATA[s]}\n({int(n)} prog.)" for s, n in zip(r.index, r["n_programs"])]
    pk.bar_ci(b, labels, r["dauc_full_minus"], r["dauc_full_lo"], r["dauc_full_hi"], colors=[pk.BLUE] * len(r),
              fmt="{:+.3f}", ref=0.0, ylabel="Full model − BR (M=1), AUROC")
    b.set_title("Paired difference by stratum")
    return pk.finish(fig, TITLE, DESCRIPTION, wrap=150)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
