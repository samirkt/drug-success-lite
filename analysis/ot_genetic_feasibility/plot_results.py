"""Plotting plugin: Open Targets 18.12 genetic-support coverage and match rate. See analysis/plotkit.py."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "OT genetic feasibility: how many rows have Open Targets genetic support?"
DESCRIPTION = (
    "Left: share of rows with a non-zero OT 18.12 genetic_association score, by split and disease-mapping tier (no CI; these are "
    "full counts). Right: positive (approval) rate in test rows with vs without genetic support (strict tier), with 95% Wilson "
    "binomial CIs; unadjusted. Coverage is too low (~4-7%) for a general model feature."
)
TIERS = [("strict (T1+T2a+T3)", "strict tier (T1+T2a+T3)"), ("all (T1+T2a+T2b+T3)", "all tiers (+T2b)")]
SPLITS = ["all", "train", "test"]


def plot():
    j = json.loads((HERE / "match_rate.json").read_text())["tiers"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    series = {}
    for t, lbl in TIERS:
        v = [j[t][s]["nonzero_genetic_frac_of_rows"] for s in SPLITS]
        series[lbl] = (v, v, v)
    pk.grouped_bar_ci(a1, [f"{s}\n(n={j[TIERS[0][0]][s]['rows']:,})" for s in SPLITS], series, colors=[pk.BLUE, pk.AQUA],
                      annotate=True, fmt="{:.1%}", ylim=(0, 0.1), ylabel="Rows with non-zero genetic score")
    a1.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    a1.set_title("Coverage")
    pk.legend(a1)
    m = j[TIERS[0][0]]["test"]
    n_nz, n_rest = m["nonzero_genetic"], m["rows"] - m["nonzero_genetic"]
    p = [m["positive_rate_nz"], m["positive_rate_not_nz"]]
    cis = [pk.wilson(p[0] * n_nz, n_nz), pk.wilson(p[1] * n_rest, n_rest)]
    pk.bar_ci(a2, [f"genetic support\n(n={n_nz})", f"no genetic support\n(n={n_rest:,})"], p, [c[0] for c in cis],
              [c[1] for c in cis], colors=[pk.BLUE, pk.GREY], fmt="{:.1%}", ylim=(0, 0.6), width=0.5,
              ylabel="Approval rate (95% Wilson CI)")
    a2.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    a2.set_title("Test-set approval rate (strict tier)")
    return pk.finish(fig, TITLE, DESCRIPTION)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
