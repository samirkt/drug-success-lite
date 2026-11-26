"""Plotting plugin: does similarity predict same-indication approval beyond a drug's track record? See analysis/plotkit.py.

A simple bar summary of headline.csv (pair weighting); the detailed figures stay in plots.py.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Drug-propensity concordance: does the similarity signal survive adjusting for drug track record?"
DESCRIPTION = (
    "Close analogues (Tanimoto ≥ 0.4), pair-weighted, under three nulls: unadjusted, disease (approval count fixed per disease) "
    "and drug + disease (approvals drawn by the molecule's approval rate in unrelated diseases). Error bars: 95% CI (union of disease, "
    "molecule and two-way cluster bootstraps). The drug adjustment shrinks the lift from 1.82× to 1.64× [1.13, 2.24]; the association remains."
)
NULLS = [("unadj", "unadjusted"), ("disease", "disease null"), ("drug", "drug + disease null")]
COLORS = [pk.GREY, pk.ORANGE, pk.BLUE]


def plot():
    df = pd.read_csv(HERE / "headline.csv")
    df = df[(df["setting"] == "primary") & (df["weighting"] == "pair")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8))
    labels = [lbl for _, lbl in NULLS]
    rr = [pk.row(df, null=n, stat="pA_lift_hi") for n, _ in NULLS]
    pk.bar_ci(a1, labels, [r["value"] for r in rr], [r["ci_lo"] for r in rr], [r["ci_hi"] for r in rr], colors=COLORS,
              ref=1.0, ref_label="no association", fmt="{:.2f}×", ylim=(0, 3.2),
              ylabel="Lift: P(partner approved | approved) / expected")
    a1.set_title("Partner-approval lift")
    pk.legend(a1)
    rr = [pk.row(df, null=n, stat="phi_exc_hi") for n, _ in NULLS]
    pk.bar_ci(a2, labels, [r["value"] for r in rr], [r["ci_lo"] for r in rr], [r["ci_hi"] for r in rr], colors=COLORS,
              ref=0.0, ylabel="φ observed − expected (95% CI)")
    a2.set_title("Outcome association (φ excess)")
    for a in (a1, a2):
        a.set_xlabel("Null model")
    return pk.finish(fig, TITLE, DESCRIPTION, wrap=135)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
