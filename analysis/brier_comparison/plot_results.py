"""Plotting plugin: Brier scores of calibrated models vs baselines. See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Brier score: calibrated models vs historical approval rates and TxGNN (temporal test)"
DESCRIPTION = (
    "Brier score = mean squared error of the predicted approval probability; lower is better. Models are Platt-calibrated "
    "on training data. Historical rates use programs starting <= 2019 (M = 1). TxGNN (own edge masked) is "
    "Platt-calibrated on training-period pairs and covers fewer programs, so it has its own rows, with every method "
    "rescored there. Constant = training approval rate. Error bars: 95% drug-cluster bootstrap CI (100,000 resamples). "
    "Stars: two-sided paired bootstrap p, Holm-adjusted over the 8 primary tests in each time window (* < 0.05, "
    "** < 0.01, *** < 0.001; n.s. otherwise). Full holdout: later start years have inflated approval rates, because unresolved programs are excluded."
)
LABEL = {"full": "full\nmodel", "md": "molecule\n+ disease", "combined": "combined\nrate", "drug_rate": "drug\nrate",
         "disease": "disease\nrate", "txgnn": "TxGNN", "constant": "constant"}
COLOR = {"full": pk.BLUE, "md": pk.AQUA, "combined": "#f08f62", "drug_rate": "#f6b899", "disease": pk.GOLD,
         "txgnn": pk.PURPLE, "constant": pk.GREY}
MODELS = ["full", "md"]
ROWS = [("all", "full holdout"), ("all", "2020-2021"), ("txgnn_covered", "full holdout"), ("txgnn_covered", "2020-2021")]


def plot():
    L, K = pd.read_csv(HERE / "results.csv"), pd.read_csv(HERE / "comparisons.csv")
    rows = [r for r in ROWS if ((L["cohort"] == r[0]) & (L["window"] == r[1])).any()]
    fig, axes = plt.subplots(len(rows), 2, figsize=(13, 4.6 * len(rows) + 1), gridspec_kw={"width_ratios": [1.5, 1]})
    for (a, b), (cohort, window) in zip(axes, rows):
        lv = L[(L["cohort"] == cohort) & (L["window"] == window)].set_index("method")
        km = K[(K["cohort"] == cohort) & (K["window"] == window)]
        sel = [m for m in LABEL if m in lv.index]
        d = lv.loc[sel]
        base = ["txgnn"] if cohort == "txgnn_covered" else ["combined", "drug_rate", "disease"]
        comp = lambda m, r: pk.row(km, model=m, baseline=r)  # noqa: E731
        mark = lambda m, r: pk.stars(comp(m, r)["p_holm"]) or "n.s."  # noqa: E731
        pk.bar_ci(a, [LABEL[s] for s in sel], d["brier"], d["lo"], d["hi"], colors=[COLOR[s] for s in sel],
                  ylim=(0, 0.24), ylabel="Brier score (↓ lower is better)")
        pk.sig_brackets(a, [(sel.index(m), sel.index(r), mark(m, r)) for r in base for m in MODELS],
                        y0=float(d["hi"].max()) + 0.03, step=0.022)
        group = "TxGNN-covered programs" if cohort == "txgnn_covered" else "all programs"
        a.set_title(f"{window}, {group} (n = {d['n_programs'].iloc[0]:,}; {d['observed_rate'].iloc[0]:.1%} approved)")
        series, marks = {}, {}
        for m, name in (("full", "full model"), ("md", "molecule + disease")):
            r = [comp(m, x) for x in base]
            series[name] = ([x["diff"] for x in r], [x["lo"] for x in r], [x["hi"] for x in r])
            marks[name] = [mark(m, x) for x in base]
        pk.grouped_bar_ci(b, [LABEL[x].replace("\n", " ") for x in base], series, colors=[pk.BLUE, pk.AQUA], ref=0.0,
                          annotate=True, fmt="{:+.4f}", marks=marks,
                          ylabel="Model − baseline Brier (↓ model better)")
        b.set_ylim(-0.052, 0.008)
        b.set_title(f"Paired difference, {window} (n = {d['n_programs'].iloc[0]:,})")
    return pk.finish(fig, TITLE, DESCRIPTION, wrap=150)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
