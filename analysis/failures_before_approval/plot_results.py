"""Plotting plugin: our models vs TxGNN - failed programs before a drug's first approval, by setting and list length.
See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Failed programs before the first approval: our models vs TxGNN"
DESCRIPTION = (
    "F = failed indications ranked above a drug's first approved one (ties: exact expectation over tie orders). "
    "Failures avoided = 1 - sum F / sum F under random order; top-1 = top pick approved; bottom-1 = bottom pick failed; "
    "AUROC = pooled within-drug. (e, f) absolute top-1 / bottom-1 hit rates with random order dashed; (g) bottom-1 by list "
    "length; (h) paired differences to the disease baseline. TxGNN = released checkpoint, weak mask (pair's own KG edges removed); every drug is a "
    "node in TxGNN's KG. Temporal = 146 TxGNN-covered test drugs, released repro models (start <= 2021: 50). CV = "
    "txgnn_cv folds, whole drugs held out from our models (trained on all other repro programs), 10 folds x 5 repeats, "
    "512 drugs; TxGNN keeps the drug in its graph, which favours TxGNN. Grey = disease baseline: smoothed approval rate of "
    "the 3-character ICD set (M=1) fit on training rows only (CV: refit within each fold). Error bars: 95% drug-cluster bootstrap CI. Brackets (a) and stars on difference bars "
    "(b-d, g): two-sided paired bootstrap p vs TxGNN (h: vs the baseline) (* < 0.05, ** < 0.01, *** < 0.001; 1,000 resamples resolve p to "
    "about 0.002), unadjusted; n.s. = p >= 0.05."
)
FULL, MD, TX = "full model", "molecule + disease", "TxGNN (weak mask)"
CV = "CV, drug held out"
SETTINGS = {"temporal test": "temporal\ntest", "temporal, start <= 2021": "start\n<= 2021", CV: "CV, drug\nheld out"}
BR = "base rate (M=1)"
REF = {"temporal test": BR, "temporal, start <= 2021": BR, CV: BR}
STRATA = ["all", "2 candidates", "3-4 candidates", "5+ candidates"]
DIFFS = {"full − TxGNN (temporal)": ("temporal test", FULL, pk.BLUE),
         "molecule + disease − TxGNN (temporal)": ("temporal test", MD, pk.AQUA),
         "full − TxGNN (CV, drug held out)": (CV, FULL, pk.PURPLE),
         "molecule + disease − TxGNN (CV, drug held out)": (CV, MD, pk.GOLD)}


def get(df, **k):
    m = pd.Series(True, index=df.index)
    for c, v in k.items():
        m &= df[c] == v
    return df[m]


def est(r):
    return r["estimate"].to_numpy(), r["lo"].to_numpy(), r["hi"].to_numpy()


def diff_rows(df, setting, model, metric, strata):
    return pd.concat([get(df, setting=setting, stratum=s, metric=metric, selector=f"{model} - {TX}") for s in strata])


def plot():
    df = pd.read_csv(HERE / "results.csv")
    fig, ax = plt.subplot_mosaic([["a", "b"], ["c", "d"], ["e", "f"], ["g", "h"]], figsize=(13, 22))

    sels = {FULL: pk.BLUE, MD: pk.AQUA, TX: pk.ORANGE, "reference (disease base rate, M=1)": pk.GREY}
    series = {}
    for name in sels:
        r = pd.concat([get(df, setting=st, stratum="all", metric="avoided",
                           selector=REF[st] if name.startswith("reference") else name) for st in SETTINGS])
        series[name] = est(r)
    xs = pk.grouped_bar_ci(ax["a"], list(SETTINGS.values()), series, colors=list(sels.values()), ref=0.0,
                           annotate=True, fmt="{:.0%}", ylabel="Random-order failures avoided", show_legend=False)
    pk.legend(ax["a"], ncol=2)
    for j, st in enumerate(SETTINGS):
        items = [(xs[m][j], xs[TX][j], pk.stars(diff_rows(df, st, m, "avoided", ["all"])["p"].iloc[0]))
                 for m in (MD, FULL)]
        top = max(series[m][2][j] for m in (FULL, MD, TX))
        pk.sig_brackets(ax["a"], items, y0=top + 0.06, step=0.055)
    ax["a"].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax["a"].set_title("Failures avoided vs random order (brackets: vs TxGNN)")

    mets = {"avoided": "failures\navoided", "top1": "top-1", "bottom1": "bottom-1", "auroc": "within-drug\nAUROC"}
    series, marks = {}, {}
    for name, (setting, model, _) in DIFFS.items():
        r = pd.concat([diff_rows(df, setting, model, m, ["all"]) for m in mets])
        series[name], marks[name] = est(r), [pk.stars(p) for p in r["p"]]
    pk.grouped_bar_ci(ax["b"], list(mets.values()), series, colors=[c for *_, c in DIFFS.values()], ref=0.0,
                      annotate=True, fmt="{:+.2f}", ylabel="Model − TxGNN (95% CI)", show_legend=False, marks=marks)
    pk.legend(ax["b"], ncol=1)
    ax["b"].set_title("Paired difference to TxGNN, all drugs")

    for key, met, title in (("c", "avoided", "failures avoided"), ("d", "top1", "top-1 hit rate")):
        series, marks = {}, {}
        for name, (setting, model, _) in DIFFS.items():
            r = diff_rows(df, setting, model, met, STRATA)
            series[name], marks[name] = est(r), [pk.stars(p) for p in r["p"]]
        n = {s: "/".join(str(int(get(df, setting=st, stratum=s, metric=met, selector=TX)["n_drugs"].iloc[0]))
                         for st in ("temporal test", CV)) for s in STRATA}
        pk.grouped_bar_ci(ax[key], [f"{s}\n({n[s]} drugs)" for s in STRATA], series,
                          colors=[c for *_, c in DIFFS.values()], ref=0.0, annotate=True, fmt="{:+.0%}",
                          ylabel=f"Model − TxGNN, {title}", show_legend=False, marks=marks)
        pk.legend(ax[key], ncol=1)
        ax[key].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
        ax[key].set_xlabel("Candidate indications per drug (temporal / CV drugs)")
        ax[key].set_title(f"By list length: {title}")

    # e, f: absolute hit rates; random order = dashed segment per group
    for key, met, title in (("e", "top1", "top-1 hit rate (top pick approved)"),
                            ("f", "bottom1", "bottom-1 hit rate (bottom pick failed)")):
        sel = {FULL: pk.BLUE, MD: pk.AQUA, TX: pk.ORANGE, BR: pk.GREY}
        series = {n: est(pd.concat([get(df, setting=st, stratum="all", metric=met, selector=n) for st in SETTINGS]))
                  for n in sel}
        xs = pk.grouped_bar_ci(ax[key], list(SETTINGS.values()), series, colors=list(sel.values()), annotate=True,
                               fmt="{:.2f}", ylabel=title, show_legend=False, ylim=(0, 1.08))
        rnd = pd.concat([get(df, setting=st, stratum="all", metric=met, selector="random") for st in SETTINGS])["estimate"]
        half = (xs[MD][0] - xs[FULL][0]) * 2.1
        for j, v in enumerate(rnd):
            ax[key].hlines(v, (xs[FULL][j] + xs[BR][j]) / 2 - half, (xs[FULL][j] + xs[BR][j]) / 2 + half,
                           colors=pk.INK, linestyles="--", linewidth=1.2, zorder=4,
                           label="random order" if j == 0 else None)
        pk.legend(ax[key], ncol=2)
        ax[key].set_title(f"{title.split(' (')[0].capitalize()}: models vs TxGNN vs baseline")

    # g: bottom-1 by list length (same layout as c, d)
    series, marks = {}, {}
    for name, (setting, model, _) in DIFFS.items():
        r = diff_rows(df, setting, model, "bottom1", STRATA)
        series[name], marks[name] = est(r), [pk.stars(p) for p in r["p"]]
    n = {s: "/".join(str(int(get(df, setting=st, stratum=s, metric="bottom1", selector=TX)["n_drugs"].iloc[0]))
                     for st in ("temporal test", CV)) for s in STRATA}
    pk.grouped_bar_ci(ax["g"], [f"{s}\n({n[s]} drugs)" for s in STRATA], series,
                      colors=[c for *_, c in DIFFS.values()], ref=0.0, annotate=True, fmt="{:+.0%}",
                      ylabel="Model − TxGNN, bottom-1 hit rate", show_legend=False, marks=marks)
    pk.legend(ax["g"], ncol=1)
    ax["g"].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax["g"].set_xlabel("Candidate indications per drug (temporal / CV drugs)")
    ax["g"].set_title("By list length: bottom-1 hit rate")

    # h: difference to the disease baseline, top-1 and bottom-1
    groups = [f"{m}\n{lab}" for m in ("top-1", "bottom-1") for lab in SETTINGS.values()]
    bs = {"full − baseline": (FULL, pk.BLUE), "molecule + disease − baseline": (MD, pk.AQUA),
          "TxGNN − baseline": (TX, pk.ORANGE)}
    series, marks = {}, {}
    for name, (m, _) in bs.items():
        r = pd.concat([get(df, setting=st, stratum="all", metric=met, selector=f"{m} - {BR}")
                       for met in ("top1", "bottom1") for st in SETTINGS])
        series[name], marks[name] = est(r), [pk.stars(p) for p in r["p"]]
    pk.grouped_bar_ci(ax["h"], groups, series, colors=[c for _, c in bs.values()], ref=0.0, annotate=True,
                      fmt="{:+.2f}", ylabel="Selector − disease baseline (95% CI)", show_legend=False, marks=marks)
    pk.legend(ax["h"], ncol=1)
    ax["h"].tick_params(axis="x", labelsize=8)
    ax["h"].set_title("Paired difference to the disease baseline, all drugs")
    return pk.finish(fig, TITLE, DESCRIPTION, wrap=165)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
