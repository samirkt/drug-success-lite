"""Plotting plugin: do biological features matter more for novel drugs? See analysis/plotkit.py.

Reads only the *_runs_repro.csv files (manuscript_notes.md: the non-repro files are superseded).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Novelty value: do biological features matter more for novel drugs?"
DESCRIPTION = (
    "Test drugs split into tertiles of novelty (max ECFP4 Tanimoto to any train/valid drug; low similarity = most novel). "
    "Left: ROC-AUC of molecule-only, molecule+disease and full models. Right: gain from adding target / pathway / ADMET "
    "features to molecule+disease. Error bars: 95% drug-cluster bootstrap CI. Biological features add nothing at any novelty level."
)
STRATA = [("low", "most novel\n(low similarity)"), ("mid", "mid"), ("high", "least novel\n(high similarity)"), ("all", "all drugs")]
MODELS = [("mol", "molecule only"), ("md", "molecule + disease"), ("full", "full model")]
CONTRASTS = [("md+t - md", "+ target"), ("md+p - md", "+ pathway"), ("md+a - md", "+ ADMET"), ("full - md", "full (all)")]


def plot():
    auc = pd.read_csv(HERE / "results_auc_runs_repro.csv")
    dl = pd.read_csv(HERE / "results_delta_runs_repro.csv")
    auc = auc[(auc["view"] == "all") & (auc["scheme"] == "tertile")]
    dl = dl[(dl["view"] == "all") & (dl["scheme"] == "tertile") & dl["contrast"].str.contains(" - ", regex=False)]
    groups = [lbl for _, lbl in STRATA]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    series = {}
    for m, lbl in MODELS:
        rr = [pk.row(auc, stratum=s, model=m) for s, _ in STRATA]
        series[lbl] = ([r["auc"] for r in rr], [r["lo"] for r in rr], [r["hi"] for r in rr])
    pk.grouped_bar_ci(a1, groups, series, colors=[pk.PURPLE, pk.AQUA, pk.BLUE], ref=0.5, ref_label="chance",
                      ylim=(0.45, 0.9), ylabel="ROC-AUC (95% CI)")
    a1.set_title("Model performance by novelty tertile")
    series = {}
    for c, lbl in CONTRASTS:
        rr = [pk.row(dl, stratum=s, contrast=c) for s, _ in STRATA]
        series[lbl] = ([float(r["delta"]) for r in rr], [float(r["lo"]) for r in rr], [float(r["hi"]) for r in rr])
    pk.grouped_bar_ci(a2, groups, series, colors=[pk.ORANGE, pk.GOLD, pk.AQUA, pk.BLUE], ref=0.0,
                      ylabel="Δ ROC-AUC vs molecule + disease (95% CI)")
    a2.set_title("Gain from biological features over molecule + disease")
    return pk.finish(fig, TITLE, DESCRIPTION)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
