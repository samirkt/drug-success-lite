"""Plotting plugin: how much data supports within-disease drug comparison? (counts only). See analysis/plotkit.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotkit as pk  # noqa: E402

TITLE = "Within-disease feasibility: how much data supports comparing drugs within a disease?"
DESCRIPTION = (
    "Counts only, so there are no error bars. Left: approved × failed molecule comparisons in the same disease (log scale). "
    "Right: share of rows with an earlier, different molecule in the same disease, any or with nearest Tanimoto ≥ 0.3. "
    "Precedent is common but rarely chemically close, and only 45 test comparisons have both drugs unseen."
)
VIEWS = [("full", "all", "full data"), ("full", "grouped_5fold_both_in_same_heldout_fold", "full, 5-fold\nheld-out (total)"),
         ("test", "all", "test split"), ("test", "at_least_one_unseen", "test, ≥1 drug\nunseen"),
         ("test", "drug_disjoint_both_unseen", "test, both\ndrugs unseen")]
POPS = [("test_all", "all test rows"), ("test_unseen_molecule", "unseen molecules"),
        ("test_within_disease_eligible", "within-disease\neligible"), ("full_all", "all rows (full)")]


def plot():
    co = pd.read_csv(HERE / "cohort.csv")
    co = co[(co["disease_def"] == "key") & (co["unit"] == "molecule")]
    pr = pd.read_csv(HERE / "precedent.csv")
    pr = pr[(pr["pool"] == "modeling") & (pr["disease_def"] == "key")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    rr = [pk.row(co, scope=s, view=v) for s, v, _ in VIEWS]
    c = [r["comparisons"] for r in rr]
    pk.bar_ci(a1, [lbl for _, _, lbl in VIEWS], c, c, c, colors=[pk.GREY, pk.GREY, pk.BLUE, pk.BLUE, pk.ORANGE],
              annotate=False, ylabel="Within-disease comparisons (log scale)")
    a1.set_yscale("log")
    a1.set_ylim(10, 2e5)
    for i, v in enumerate(c):
        a1.text(i, v * 1.15, f"{int(v):,}", ha="center", va="bottom", fontsize=7.5)
    a1.set_title("Approved × failed comparisons in the same disease")
    a1.tick_params(axis="x", labelsize=7.5)
    series = {"any precedent": ([], [], []), "precedent with Tanimoto ≥ 0.3": ([], [], [])}
    for p, _ in POPS:
        r = pk.row(pr, population=p)
        for k, col in zip(series, ["pct_any", "pct_sim_ge_0.3"]):
            for lst in series[k]:
                lst.append(r[col] / 100)
    pk.grouped_bar_ci(a2, [f"{lbl}\n(n={int(pk.row(pr, population=p)['n']):,})" for p, lbl in POPS], series,
                      colors=[pk.BLUE, pk.ORANGE], annotate=True, fmt="{:.0%}", ylim=(0, 1.1),
                      ylabel="Rows with an earlier same-disease drug")
    a2.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    a2.set_title("Precedent: earlier different drug in the same disease")
    a2.tick_params(axis="x", labelsize=7.5)
    return pk.finish(fig, TITLE, DESCRIPTION)


if __name__ == "__main__":
    pk.standalone(__file__, plot)
