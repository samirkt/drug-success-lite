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
    "the training mean with pseudocount M; no test labels used. Brackets: each model vs BR M=0 / M=1. Right: paired "
    "full model - BR AUROC by subset. Error bars: 95% drug-cluster bootstrap CI (1,000 resamples). Stars: two-sided "
    "paired bootstrap p (* < 0.05, ** < 0.01, *** < 0.001; with 1,000 resamples p is resolved to about 0.002), "
    "unadjusted; n.s. = p >= 0.05. Ranking only: the full model is uncalibrated (slope 0.71)."
)
MODELS = ["full model", "molecule + disease", "molecule only", "disease only"]
BRS = ["base rate (M=0)", "base rate (M=1)"]
COLORS = {"full model": pk.BLUE, "molecule + disease": pk.AQUA, "molecule only": pk.PURPLE, "disease only": pk.GREY,
          "base rate (M=0)": "#f6b899", "base rate (M=1)": "#f08f62"}
SHORT = {"full model": "full\nmodel", "molecule + disease": "molecule\n+ disease", "molecule only": "molecule\nonly",
         "disease only": "disease\nonly", "base rate (M=0)": "BR\nM=0", "base rate (M=1)": "BR\nM=1"}
STRATA = {"all": "all", "drug seen in training": "drug seen", "drug unseen in training": "drug unseen",
          "start <= 2021": "start\n<= 2021"}


def comp_p(c, stratum, model, ref):
    r = c[(c["stratum"] == stratum) & (c["metric"] == "auroc") & (c["model"] == model) & (c["reference"] == ref)]
    return r.iloc[0]


def plot():
    df = pd.read_csv(HERE / "results.csv")
    c = pd.read_csv(HERE / "comparisons.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.8), gridspec_kw={"width_ratios": [1.5, 1]})
    sel = MODELS + BRS
    d = df[df["stratum"] == "all"].set_index("selector").loc[sel]
    pk.bar_ci(a, [SHORT[s] for s in sel], d["auroc"], d["auroc_lo"], d["auroc_hi"],
              colors=[COLORS[s] for s in sel], ylim=(0.5, 0.85), ref=0.5, ref_label="chance",
              ylabel="AUROC (95% CI)")
    br_mid = (sel.index(BRS[0]) + sel.index(BRS[1])) / 2
    items = []
    for i, m in enumerate(MODELS):
        marks = [pk.stars(comp_p(c, "all", m, r)["p"]) or "n.s." for r in BRS]
        items.append((i, br_mid, " / ".join(marks)))
    pk.sig_brackets(a, items, y0=float(d["auroc_hi"].max()) + 0.035, step=0.03)
    a.set_title("All test programs (brackets: vs BR M=0 / M=1)")

    series, marks = {}, {}
    for ref, name in zip(BRS, ("full − BR (M=0)", "full − BR (M=1)")):
        r = pd.DataFrame([comp_p(c, s, "full model", ref) for s in STRATA])
        series[name] = (r["estimate"].to_numpy(), r["lo"].to_numpy(), r["hi"].to_numpy())
        marks[name] = [pk.stars(p) for p in r["p"]]
    n = df[df["selector"] == "full model"].set_index("stratum").loc[list(STRATA), "n_programs"]
    pk.grouped_bar_ci(b, [f"{STRATA[s]}\n({int(k)} prog.)" for s, k in zip(STRATA, n)], series,
                      colors=["#f6b899", "#f08f62"], ref=0.0, annotate=True, fmt="{:+.3f}",
                      ylabel="Full model − BR, AUROC (95% CI)", marks=marks)
    b.set_title("Paired difference by subset")
    return pk.finish(fig, TITLE, DESCRIPTION, wrap=150)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
