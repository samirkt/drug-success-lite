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
    "AUROC = pooled within-drug. TxGNN = released checkpoint, weak mask (pair's own KG edges removed); every drug is a "
    "node in TxGNN's KG. Temporal = 146 TxGNN-covered test drugs, released repro models (duplicates removed: 131; "
    "start <= 2021: 50). CV = txgnn_cv folds, whole drugs held out from our models (trained on all other repro "
    "programs), 10 folds x 5 repeats, 512 drugs; TxGNN keeps the drug in its graph, which favours TxGNN. Grey = "
    "reference (temporal: ICD-set base rate M=1; CV: disease prior). Error bars: 95% drug-cluster bootstrap CI. "
    "CV, full - TxGNN: top-1 +5.9 pp [+1.1, +10.4], bottom-1 +7.5 pp [+4.0, +11.4], failures avoided +6.9 pp "
    "[-3.9, +18.1], AUROC -0.020 [-0.055, +0.021]. Temporal: no overall difference to TxGNN excludes 0."
)
FULL, MD, TX = "full model", "molecule + disease", "TxGNN (weak mask)"
SETTINGS = {"temporal test": "temporal\ntest", "temporal, duplicates removed": "duplicates\nremoved",
            "temporal, start <= 2021": "start\n<= 2021", "CV, drug held out": "CV, drug\nheld out"}
CV = "CV, drug held out"
REF = {"temporal test": "base rate (M=1)", "temporal, duplicates removed": "base rate (M=1)",
       "temporal, start <= 2021": "base rate (M=1)", CV: "disease prior (CV)"}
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


def plot():
    df = pd.read_csv(HERE / "results.csv")
    fig, ax = plt.subplot_mosaic([["a", "b"], ["c", "d"]], figsize=(13, 11))

    sels = {FULL: pk.BLUE, MD: pk.AQUA, TX: pk.ORANGE, "reference (base rate M=1 / CV: disease prior)": pk.GREY}
    series = {}
    for name in sels:
        r = pd.concat([get(df, setting=st, stratum="all", metric="avoided",
                           selector=REF[st] if name.startswith("reference") else name) for st in SETTINGS])
        series[name] = est(r)
    pk.grouped_bar_ci(ax["a"], list(SETTINGS.values()), series, colors=list(sels.values()), ref=0.0, annotate=True,
                      fmt="{:.0%}", ylabel="Random-order failures avoided", show_legend=False)
    pk.legend(ax["a"], ncol=2)
    ax["a"].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax["a"].set_title("Failures avoided vs random order (TxGNN-covered drugs)")

    mets = {"avoided": "failures\navoided", "top1": "top-1", "bottom1": "bottom-1", "auroc": "within-drug\nAUROC"}
    series = {}
    for name, (setting, model, _) in DIFFS.items():
        series[name] = est(pd.concat([get(df, setting=setting, stratum="all", metric=m, selector=f"{model} - {TX}")
                                      for m in mets]))
    pk.grouped_bar_ci(ax["b"], list(mets.values()), series, colors=[c for *_, c in DIFFS.values()], ref=0.0,
                      annotate=True, fmt="{:+.2f}", ylabel="Model − TxGNN (95% CI)", show_legend=False)
    pk.legend(ax["b"], ncol=1)
    ax["b"].set_title("Paired difference to TxGNN, all drugs")

    for key, met, title in (("c", "avoided", "failures avoided"), ("d", "top1", "top-1 hit rate")):
        series = {}
        for name, (setting, model, _) in DIFFS.items():
            r = pd.concat([get(df, setting=setting, stratum=s, metric=met, selector=f"{model} - {TX}") for s in STRATA])
            series[name] = est(r)
        n = {s: "/".join(str(int(get(df, setting=st, stratum=s, metric=met, selector=TX)["n_drugs"].iloc[0]))
                         for st in ("temporal test", CV)) for s in STRATA}
        pk.grouped_bar_ci(ax[key], [f"{s}\n({n[s]} drugs)" for s in STRATA], series,
                          colors=[c for *_, c in DIFFS.values()], ref=0.0, annotate=True, fmt="{:+.0%}",
                          ylabel=f"Model − TxGNN, {title}", show_legend=False)
        pk.legend(ax[key], ncol=1)
        ax[key].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
        ax[key].set_xlabel("Candidate indications per drug (temporal / CV drugs)")
        ax[key].set_title(f"By list length: {title}")
    return pk.finish(fig, TITLE, DESCRIPTION, wrap=165)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
