#!/usr/bin/env python3
"""E1 figures, from results/*.csv only.

  e1_leakage_test.png    (a) top-10% and AUROC vs buffer T, starts 2020+: restricted model (point, 95% CI) vs
                             size-matched random subsamples (gray band, 2.5-97.5%), full-data model, combined rate
                             refit on the restricted set; molecule + disease (primary) and full model.
  e1_attrition.png       (b) training-set size, approvals, prevalence and start-year spread per T.
  e1_leakage_mature.png  (c) as (a), starts 2020-2021.

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/e1/plot.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plot_style as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

RES, FIG = HERE / "results", HERE / "figures"
TS = [2, 3, 5]
COH = {"test": "starts 2020 or later (n = 2,637)", "mature": "starts 2020–2021 (n = 1,486)"}


def panel(ax, lev, band, cohort, model, metric):
    k = 100 if metric == "top10" else 1
    x = np.arange(len(TS))
    b = band[(band.cohort == cohort) & (band.model == model) & (band.metric == metric)].set_index("T").loc[TS]
    ax.fill_between(x, b.sub_lo * k, b.sub_hi * k, color=ps.GREY, alpha=0.35, lw=0,
                    label="Size-matched random subsamples (2.5–97.5%)")
    ax.plot(x, b.sub_mean * k, color=ps.GREY, lw=1.4, ls="-", label="Subsample mean")
    L = lev[(lev.cohort == cohort) & (lev.model == model) & (lev.metric == metric)]
    r = pd.concat([L[(L["T"] == T) & (L.method == f"{model}_R{T}")] for T in TS])
    ax.errorbar(x, r.estimate * k, yerr=[(r.estimate - r.lo) * k, (r.hi - r.estimate) * k], fmt="o",
                color=ps.color(model), ms=7, lw=1.8, mec="white", mew=0.9, zorder=4,
                label=f"{ps.label(model)}, restricted training (95% CI)")
    cb = pd.concat([L[(L["T"] == T) & (L.method == f"combined_R{T}")] for T in TS])
    ax.plot(x, cb.estimate * k, color=ps.color("combined"), ls="--", lw=1.4, marker="s", ms=4,
            label="Combined rate refit on restricted set")
    fd = L[(L.method == f"{model}_fulldata")].estimate.iloc[0] * k
    ax.axhline(fd, color=ps.color(model), ls=":", lw=1.4, label=f"{ps.label(model)}, full training data")
    for xi, (_, row) in zip(x, b.iterrows()):
        ax.text(xi + 0.08, row.restricted * k, f"{row.restricted * k:.1f}" if k == 100 else f"{row.restricted:.3f}",
                fontsize=7.5, color=ps.INK, va="center")
    ax.set_xticks(x, [f"{T} years" for T in TS])
    ax.set_xlim(-0.4, len(TS) - 0.4)
    ax.set_xlabel("Buffer: all trials completed ≥ T years before 2019-12-31")


def fig_leakage(lev, band, cohort, name):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    for j, model in enumerate(("md", "full")):
        for i, (metric, yl) in enumerate((("top10", "Approval rate among top 10% (%)"), ("auroc", "ROC-AUC"))):
            ax = axes[i, j]
            panel(ax, lev, band, cohort, model, metric)
            ax.set_ylabel(yl)
            ax.set_title(f"{ps.label(model)}{' (primary)' if model == 'md' else ''} — "
                         f"{'top 10%' if metric == 'top10' else 'ROC-AUC'}", loc="left")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(color=ps.GREY, alpha=0.35, label="Size-matched random subsamples (2.5–97.5%)"),
               Line2D([], [], color=ps.GREY, lw=1.4, label="Subsample mean"),
               Line2D([], [], color=ps.color("combined"), ls="--", marker="s", ms=4,
                      label="Combined rate refit on restricted set")]
    for m in ("md", "full"):
        handles += [Line2D([], [], color=ps.color(m), marker="o", ls="none", ms=7,
                           label=f"{ps.label(m)}, restricted training (95% CI)"),
                    Line2D([], [], color=ps.color(m), ls=":", lw=1.4, label=f"{ps.label(m)}, full training data")]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"E1 — Training only on programs settled well before the cutoff, {COH[cohort]}", fontsize=12,
                 fontweight="semibold", color=ps.INK)
    cap = ("Restricted training: programs starting ≤ 2019 whose every trial has an actual completion date ≥ T years "
           "before 2019-12-31. Gray band: 20 random training subsets of the same size (size-matched only; they keep "
           "the full set's ~16% approval rate and later start years, while restricted sets have ~12% and start "
           "earlier). Restricted CIs: 95% drug-cluster bootstrap (B = 2,000). Same test programs throughout.")
    import textwrap
    fig.text(0.5, 0.01, textwrap.fill(cap, 165), ha="center", va="bottom", fontsize=8, color=ps.MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    ps.save(fig, FIG, name)


def fig_attrition(att, mem):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    rows = att[att.kind != "subsample"].set_index("set").loc[["full", "R2", "R3", "R5"]]
    x = np.arange(len(rows))
    a.bar(x, rows.n, color=ps.GREY, width=0.6, edgecolor="white", linewidth=2, label="Programs")
    a.bar(x, rows.n_approved, color=ps.color("md"), width=0.6, edgecolor="white", linewidth=2, label="Approved")
    for xi, (_, r) in zip(x, rows.iterrows()):
        a.text(xi, r.n, f"{int(r.n):,}\n{r.prevalence:.1%} approved", ha="center", va="bottom", fontsize=7.5,
               color=ps.INK)
    a.set_xticks(x, ["Full training\n(no buffer)", "T = 2 years", "T = 3 years", "T = 5 years"])
    a.set_ylabel("Training programs")
    a.set_ylim(0, rows.n.max() * 1.18)
    a.set_title("Training-set size and approval rate", loc="left")
    a.legend(loc="upper right")
    data = [mem.start_year] + [mem.loc[mem[f"R{T}"], "start_year"] for T in TS]
    bp = b.boxplot(data, vert=True, widths=0.5, patch_artist=True, showfliers=False,
                   medianprops=dict(color=ps.INK, lw=1.5))
    for patch, c in zip(bp["boxes"], [ps.GREY] + [ps.color("md")] * 3):
        patch.set_facecolor(c), patch.set_alpha(0.5), patch.set_edgecolor(ps.MUTED)
    b.set_xticks([1, 2, 3, 4], ["Full", "T = 2", "T = 3", "T = 5"])
    b.set_ylabel("First trial start year")
    b.set_title("Start-year distribution (box: quartiles; whiskers 1.5 IQR)", loc="left")
    ps.pk.finish(fig, "E1 — What the completion buffer removes from training",
                 "Exclusions: 3,255 programs have at least one trial without an actual completion date (ongoing, "
                 "unknown status, or withdrawn without a date); the rest are removed for completing too close to the "
                 "cutoff. Approved programs are excluded more often (they keep running trials), so the approval rate "
                 "falls from 16.0% to about 12%.")
    ps.save(fig, FIG, "e1_attrition")


def main() -> None:
    ps.setup()
    lev = pd.read_csv(RES / "levels.csv")
    band = pd.read_csv(RES / "subsample_band.csv")
    att = pd.read_csv(RES / "attrition.csv")
    mem = pd.read_parquet(HERE / "sets" / "membership.parquet")
    fig_leakage(lev, band, "test", "e1_leakage_test")
    fig_leakage(lev, band, "mature", "e1_leakage_mature")
    fig_attrition(att, mem)


if __name__ == "__main__":
    main()
