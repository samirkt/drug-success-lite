#!/usr/bin/env python3
"""E3 Part B figures, from results/*.csv only.

  e3_resolved_vs_expanded.png  top-10% approval rate and ROC-AUC per method, starts 2020-2021: resolved-only cohort
                               vs the same cohort with unresolved (Ongoing) programs added as not approved by May 2026.
  e3_differences.png           paired difference vs the combined rate (and full vs MD), both cohorts, with 95% CIs.
  e3_curves.png                approval rate among the top X% vs X, expanded cohort.

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/e3/plot.py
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
ORDER = ["full", "md", "combined", "drug_rate", "disease", "random"]
COH = {"resolved": "Resolved only", "expanded": "With unresolved added"}


def fmt_p(p: float) -> str:
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def fig_levels(lev: pd.DataFrame, coh: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    w = 0.38
    for ax, (metric, yl, k) in zip(axes, (("top10", "Approval rate among top 10% (%)", 100), ("auroc", "ROC-AUC", 1))):
        meths = ORDER if metric == "top10" else [m for m in ORDER if m != "random"]
        x = np.arange(len(meths))
        for j, (c, alpha) in enumerate((("resolved", 0.45), ("expanded", 1.0))):
            L = lev[(lev.cohort == c) & (lev.metric == metric)].set_index("method").loc[meths]
            xs = x + (j - 0.5) * w
            ax.bar(xs, L.estimate * k, width=w, color=[ps.color(m) for m in meths], alpha=alpha,
                   edgecolor="white", linewidth=2)
            ax.errorbar(xs, L.estimate * k, yerr=[(L.estimate - L.lo) * k, (L.hi - L.estimate) * k], fmt="none",
                        ecolor=ps.INK, lw=1, capsize=0)
            for xi, v in zip(xs, L.estimate):
                ax.text(xi, v * k * 0.5 if metric == "top10" else 0.52, f"{v * k:.1f}" if k == 100 else f"{v:.3f}",
                        ha="center", va="center", fontsize=6.8, color=ps.INK, rotation=90)
        short = {"full": "Full\nmodel", "md": "Molecule\n+ disease", "combined": "Combined\nrate",
                 "drug_rate": "Drug\nrate", "disease": "Disease\nrate", "random": "Random"}
        ax.set_xticks(x, [short[m] for m in meths], fontsize=8.5)
        ax.set_ylabel(yl)
        if metric == "auroc":
            ax.set_ylim(0.5, 0.85)
        ax.set_title(("Top 10%" if metric == "top10" else "ROC-AUC") + "  (left bar: resolved only; right bar: "
                     "with unresolved)", loc="left", fontsize=9.5)
    r, e = (coh.set_index("cohort").loc[c] for c in ("resolved", "expanded"))
    ps.pk.finish(fig, "E3 — Adding unresolved programs to the 2020–2021 cohort",
                 f"Resolved only: {int(r.n):,} programs, {int(r.n_approved)} approved ({r.prevalence:.1%}). "
                 f"With unresolved: {int(e.n):,} programs ({int(e.n_unresolved):,} still ongoing, counted as not approved "
                 f"by May 2026), {e.prevalence:.1%} approved. Frozen models, no retraining; each cohort re-ranked "
                 "separately. Bars: point estimates; lines: 95% drug-cluster bootstrap CI (B = 2,000). Random = the "
                 "cohort approval rate.")
    ps.save(fig, FIG, "e3_resolved_vs_expanded")


def fig_differences(dif: pd.DataFrame) -> None:
    pairs = [("full", "combined"), ("md", "combined"), ("full", "md"), ("drug_rate", "combined"),
             ("disease", "combined")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, (metric, xl, k) in zip(axes, (("top10", "Difference in top-10% approval rate (pp)", 100),
                                          ("auroc", "Difference in ROC-AUC", 1))):
        for i, (a, b) in enumerate(pairs):
            for j, c in enumerate(("resolved", "expanded")):
                r = dif[(dif.cohort == c) & (dif.metric == metric) & (dif.a == a) & (dif.b == b)].iloc[0]
                y = i + (0.18 if c == "resolved" else -0.18)
                col = ps.color(a)
                ax.errorbar(r["diff"] * k, y, xerr=[[(r["diff"] - r.lo) * k], [(r.hi - r["diff"]) * k]], fmt="o",
                            color=col, mfc=col if c == "expanded" else "white", ms=6.5, lw=1.6, mew=1.5)
                tag = fmt_p(r.p) + (f", Holm {fmt_p(r.p_holm)[2:]}" if pd.notna(r.p_holm) else "")
                ax.text(r.hi * k, y, f"  {r['diff'] * k:+.1f} {tag}" if k == 100 else f"  {r['diff']:+.3f} {tag}",
                        va="center", fontsize=7, color=ps.MUTED)
        ax.axvline(0, color=ps.MUTED, lw=1)
        ax.set_xlabel(xl)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + (hi - lo) * 0.45)
    axes[0].set_yticks(range(len(pairs)), [f"{ps.label(a)} − {ps.label(b)}" for a, b in pairs], fontsize=8.5)
    axes[0].invert_yaxis()
    from matplotlib.lines import Line2D
    axes[1].legend(handles=[Line2D([], [], marker="o", ls="none", color=ps.INK, mfc="white", mew=1.5,
                                   label=COH["resolved"]),
                            Line2D([], [], marker="o", ls="none", color=ps.INK, label=COH["expanded"])],
                   loc="lower right", fontsize=8)
    ps.pk.finish(fig, "E3 — Paired differences, starts 2020–2021, resolved only vs with unresolved added",
                 "Hollow: resolved only (1,486 programs). Filled: with 1,173 unresolved programs added (2,659). 95% "
                 "drug-cluster paired bootstrap CI, B = 2,000; two-sided p. Holm family (prespecified): full − combined "
                 "and full − molecule + disease, top 10%, expanded cohort.")
    ps.save(fig, FIG, "e3_differences")


def fig_curves(cur: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    for ax, c in zip(axes, ("resolved", "expanded")):
        for m in ORDER:
            u = cur[(cur.cohort == c) & (cur.method == m)]
            u = u[u.pct_selected <= 50]
            if m in ("full", "combined"):
                ax.fill_between(u.pct_selected, u.lo * 100, u.hi * 100, color=ps.color(m), alpha=0.12, lw=0)
            ax.plot(u.pct_selected, u.approval_rate * 100, color=ps.color(m), lw=2 if m in ("full", "md") else 1.4,
                    ls="--" if m == "random" else "-", label=ps.label(m))
        ax.axvline(10, color=ps.MUTED, lw=0.8, ls=":")
        ax.set_xlabel("Top X% of programs selected")
        ax.set_title(COH[c], loc="left")
    axes[0].set_ylabel("Approval rate among selected (%)")
    axes[1].legend(loc="upper right", fontsize=8)
    ps.pk.finish(fig, "E3 — Approval rate among the top-ranked programs, starts 2020–2021",
                 "Shaded: 95% drug-cluster bootstrap CI for the full model and the combined rate. Dotted line: top 10%. "
                 "Right panel counts ongoing programs as not approved by May 2026.")
    ps.save(fig, FIG, "e3_curves")


def main() -> None:
    ps.setup()
    lev = pd.read_csv(RES / "levels.csv")
    dif = pd.read_csv(RES / "differences.csv")
    cur = pd.read_csv(RES / "curves.csv")
    coh = pd.read_csv(RES / "cohorts.csv")
    fig_levels(lev, coh)
    fig_differences(dif)
    fig_curves(cur)


if __name__ == "__main__":
    main()
