"""Plotting plugin: do chemically similar same-disease drugs share outcomes? (T >= 0.4 headline). See analysis/plotkit.py.

A simple bar summary of headline.csv; the detailed figures stay in plots.py.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Similarity concordance: do similar same-disease drugs share approval outcomes?"
DESCRIPTION = (
    "Within-disease molecule pairs with Tanimoto ≥ 0.4, compared with a null that permutes labels within each disease. "
    "Left: observed − null for concordance, approved-end share and φ. Right: P(partner approved | approved) relative to the null. "
    "Error bars: 95% CI (union of disease- and molecule-cluster bootstraps). Concordance is not elevated, but similar pairs are "
    "enriched for approvals and their outcomes are positively associated (lift 1.8×)."
)
STATS = [("exc_hi", "concordance\nexcess"), ("app_exc_hi", "approved-end\nshare excess"), ("phi_hi", "φ (outcome\nassociation)")]
WEIGHTS = [("pair", "pair-weighted"), ("disease", "disease-weighted")]


def plot():
    df = pd.read_csv(HERE / "headline.csv")
    df = df[df["setting"] == df["setting"].iloc[0]] if "setting" in df else df
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    series = {}
    for w, wl in WEIGHTS:
        rr = [pk.row(df, weighting=w, stat=s) for s, _ in STATS]
        series[wl] = ([r["vs_null"] for r in rr], [r["vs_null_ci_lo"] for r in rr], [r["vs_null_ci_hi"] for r in rr])
    pk.grouped_bar_ci(a1, [lbl for _, lbl in STATS], series, colors=[pk.BLUE, pk.ORANGE], ref=0.0,
                      ylabel="Observed − null (95% CI)", annotate=True)
    a1.set_title("Excess over the within-disease permutation null (T ≥ 0.4)")
    rr = [pk.row(df, weighting=w, stat="pA_lift_hi") for w, _ in WEIGHTS]
    pk.bar_ci(a2, [wl for _, wl in WEIGHTS], [r["value"] for r in rr], [r["ci_lo"] for r in rr], [r["ci_hi"] for r in rr],
              colors=[pk.BLUE, pk.ORANGE], ref=1.0, ref_label="null (no association)", fmt="{:.2f}×",
              ylabel="Lift: P(partner approved | approved) / null", ylim=(0, 3), width=0.5)
    pk.legend(a2)
    a2.set_title("Partner-approval lift (T ≥ 0.4)")
    return pk.finish(fig, TITLE, DESCRIPTION)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
