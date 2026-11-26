"""Plotting plugin: interactive − additive deltas (XGB / logistic regression). See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Interaction test: does a drug × disease interaction beat an additive model?"
DESCRIPTION = (
    "Interactive − additive model (same features and splits) for within-drug AUROC (left) and overall ROC-AUC (right). "
    "Error bars: 95% drug-cluster bootstrap CI. Dotted line = pre-registered criterion (within-drug Δ ≥ 0.03, CI excluding 0). "
    "XGB misses it; logistic regression's gain is matched by the label-permutation null, and both vanish under drug-grouped CV."
)
SCEN = [("A_temporal/all", "temporal split"), ("A_temporal_permuted_null/all", "temporal,\npermuted-label null"),
        ("B_drug_grouped_cv", "drug-grouped CV\n(unseen drugs)")]
FAMS = [("xgb", "XGBoost"), ("lr", "logistic regression")]


def plot():
    df = pd.read_csv(HERE / "deltas.csv")
    groups = [lbl for _, lbl in SCEN]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, col, ttl in [(axes[0], "d_within", "Δ within-drug AUROC"), (axes[1], "d_overall", "Δ overall ROC-AUC")]:
        series = {}
        for fam, name in FAMS:
            rs = [pk.row(df, scenario=s, family=fam) for s, _ in SCEN]
            series[name] = ([r[col] for r in rs], [r[f"{col}_lo"] for r in rs], [r[f"{col}_hi"] for r in rs])
        pk.grouped_bar_ci(ax, groups, series, colors=[pk.BLUE, pk.ORANGE], ref=0.0,
                          ylabel=f"{ttl} (interactive − additive, 95% CI)", annotate=True)
        ax.set_title(ttl)
    axes[0].axhline(0.03, color=pk.MUTED, ls=":", lw=1.2, label="criterion (+0.03)")
    pk.legend(axes[0])
    return pk.finish(fig, TITLE, DESCRIPTION)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
