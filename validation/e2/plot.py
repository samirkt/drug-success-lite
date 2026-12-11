#!/usr/bin/env python3
"""E2 figures, from results/*.csv only (no retraining).

  e2_top10.png          (a) top-10% approval rate per method, test and 2020-21 cohorts (forest)
  e2_differences.png    (b) full and molecule + disease minus each comparator, top-10% (pp, paired CI)
  e2_curves.png         (c) approval rate vs top X% selected, all methods
  e2_calibration.png    (d) Brier (2020-21) and reliability curves for full, md and the strongest baseline
  e2_discrimination.png (e) AUROC and PR-AUC per method

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/e2/plot.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plot_style as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

RES, FIG = HERE / "results", HERE / "figures"
REF = json.loads((HERE / "strongest_baseline.json").read_text())["strongest_baseline"]
COH = {"test": "Starts 2020 or later (n = 2,637)", "mature": "Starts 2020–2021 (n = 1,486)"}
METHODS = ["full", "md", "combined", "drug_rate", "molecule", "disease_xgb", "disease", "logreg"]


def forest(ax, d, order, xlab, ref_x=None, pct=True, highlight=REF, sig=None):
    y = np.arange(len(order))[::-1]
    for yi, m in zip(y, order):
        r = d[d.method == m].iloc[0]
        k = 100 if pct else 1
        ax.errorbar(r.estimate * k, yi, xerr=[[(r.estimate - r.lo) * k], [(r.hi - r.estimate) * k]], fmt="o",
                    color=ps.color(m), ms=6, lw=1.6, capsize=0, mec="white", mew=0.8)
        ax.text(r.hi * k, yi, f"  {r.estimate * k:.1f}" if pct else f"  {r.estimate:.3f}", va="center", fontsize=7.5,
                color=ps.INK)
    labels = [ps.label(m) + ("  ◆" if m == highlight else "") for m in order]
    ax.set_yticks(y, labels)
    if ref_x is not None:
        ax.axvline(ref_x, color=ps.MUTED, ls="--", lw=1)
    ax.set_xlabel(xlab)
    ax.grid(True, axis="x"), ax.grid(False, axis="y")


def fig_top10(lev):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    order = (lev[(lev.cohort == "test") & (lev.metric == "top10") & (lev.method != "random")]
             .sort_values("estimate", ascending=False).method.tolist())
    for ax, (c, title) in zip(axes, COH.items()):
        d = lev[(lev.cohort == c) & (lev.metric == "top10")]
        rnd = d[d.method == "random"].estimate.iloc[0] * 100
        forest(ax, d, order, "Approval rate among top 10% of programs (%)", ref_x=rnd)
        ax.set_title(title, loc="left")
        ax.text(rnd, len(order) - 0.55, " random", fontsize=7.5, color=ps.MUTED)
    ps.pk.finish(fig, "E2 — Top-10% program selection: models vs stronger baselines",
                 f"Points: approval rate among the 10% highest-scored programs; bars: 95% drug-cluster bootstrap CI "
                 f"(B = 2,000). ◆ = strongest baseline, chosen on training-period CV before any test evaluation "
                 f"({ps.label(REF)}). Dashed line: random selection (cohort approval rate). 2020–2021 programs are "
                 f"re-ranked within that cohort.")
    ps.save(fig, FIG, "e2_top10")


def fig_differences(dif):
    comps = ["combined", "drug_rate", "molecule", "disease_xgb", "disease", "logreg"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, (c, title) in zip(axes, COH.items()):
        rows = []
        for model in ("full", "md"):
            for b in comps + (["md"] if model == "full" else []):
                r = dif[(dif.cohort == c) & (dif.a == model) & (dif.b == b) & (dif.metric == "top10")]
                if len(r):
                    rows.append((model, b, r.iloc[0]))
        y = np.arange(len(rows))[::-1]
        for yi, (model, b, r) in zip(y, rows):
            ax.errorbar(r["diff"] * 100, yi, xerr=[[(r["diff"] - r.lo) * 100], [(r.hi - r["diff"]) * 100]], fmt="o",
                        color=ps.color(model), ms=6, lw=1.6, mec="white", mew=0.8)
            ph = r.get("p_holm", np.nan)
            star = ps.pk.stars(ph if pd.notna(ph) else r.p)
            fp = lambda v: "<0.001" if v < 0.001 else f"={v:.3f}"  # noqa: E731
            tag = f"  {r['diff'] * 100:+.1f}  p{fp(r.p)}" + (f", Holm p{fp(ph)}" if pd.notna(ph) else "")
            ax.text(max(r.hi * 100, 0), yi, tag, va="center", fontsize=7, color=ps.INK)
        ax.set_yticks(y, [f"{ps.label(m).split(' (')[0]} − {ps.label(b)}" for m, b, _ in rows], fontsize=7.5)
        ax.axvline(0, color=ps.MUTED, lw=1)
        ax.set_xlabel("Difference in top-10% approval rate (percentage points)")
        ax.set_title(title, loc="left")
        ax.grid(True, axis="x"), ax.grid(False, axis="y")
        ax.set_xlim(right=ax.get_xlim()[1] + 14)
    ps.pk.finish(fig, "E2 — Paired differences in top-10% approval rate",
                 "Blue: full model minus comparator; aqua: molecule + disease minus comparator. Bars: 95% paired "
                 "drug-cluster bootstrap CI (B = 2,000). p: two-sided paired bootstrap. Holm: adjusted within the "
                 "prespecified family (full model vs every other method, starts 2020 or later).")
    ps.save(fig, FIG, "e2_differences")


def fig_curves(cur):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (c, title) in zip(axes, COH.items()):
        d = cur[cur.cohort == c]
        for m in METHODS + ["random"]:
            s = d[d.method == m]
            lw = 2.2 if m in ("full", "md", REF) else 1.3
            ax.plot(s.pct_selected, s.approval_rate * 100, color=ps.color(m), lw=lw, label=ps.label(m),
                    ls="--" if m == "random" else "-")
            if m in ("full", REF):
                ax.fill_between(s.pct_selected, s.lo * 100, s.hi * 100, color=ps.color(m), alpha=0.12, lw=0)
        for x in (5, 10, 20, 50):
            ax.axvline(x, color="#e4e4e2", lw=0.8, zorder=0)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
        ax.set_xlabel("Top X% of programs selected (log scale)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Approval rate among selected (%)")
    axes[1].legend(loc="upper right", fontsize=7.5)
    ps.pk.finish(fig, "E2 — Approval rate by selection budget",
                 "Shaded: 95% drug-cluster bootstrap CI for the full model and the strongest baseline. Ties at a "
                 "cutoff count fractionally. Gridlines mark the 5/10/20/50% budgets.")
    ps.save(fig, FIG, "e2_curves")


def fig_calibration(cal, rel):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    d = cal[cal.metric == "brier"].sort_values("estimate")
    forest(a, d.assign(lo=d.lo, hi=d.hi), d.method.tolist(), "Brier score (lower is better)", pct=False)
    a.set_title("Brier score, starts 2020–2021", loc="left")
    for m in ("full", "md", REF):
        s = rel[rel.method == m]
        b.plot(s.mean_pred * 100, s.observed * 100, "o-", color=ps.color(m), lw=1.8, ms=5, label=ps.label(m),
               mec="white", mew=0.8)
    lim = [0, max(rel[rel.method.isin(["full", "md", REF])][["mean_pred", "observed"]].max()) * 105]
    b.plot(lim, lim, color=ps.MUTED, ls="--", lw=1, label="perfect calibration")
    b.set_xlim(lim), b.set_ylim(lim)
    b.set_xlabel("Mean predicted probability (%)"), b.set_ylabel("Observed approval rate (%)")
    b.set_title("Reliability (10 equal-frequency bins)", loc="left")
    b.grid(True, axis="both")
    b.legend(loc="upper left", fontsize=7.5)
    sl = cal[cal.metric == "slope"].set_index("method").estimate
    ec = cal[cal.metric == "ece"].set_index("method").estimate
    txt = "  ".join(f"{ps.label(m).split(' (')[0]}: slope {sl[m]:.2f}, ECE {ec[m]:.3f}" for m in ("full", "md", REF))
    ps.pk.finish(fig, "E2 — Probability accuracy in the more mature cohort (Platt-calibrated)",
                 f"Learned models are Platt-calibrated on out-of-fold training predictions; historical rates are used "
                 f"as probabilities (combined: logistic link). Bars: 95% drug-cluster bootstrap CI. {txt}.")
    ps.save(fig, FIG, "e2_calibration")


def fig_discrimination(lev):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    order = (lev[(lev.cohort == "test") & (lev.metric == "auroc") & (lev.method != "random")]
             .sort_values("estimate", ascending=False).method.tolist())
    for ax, (met, xl) in zip(axes, (("auroc", "ROC-AUC"), ("pr_auc", "PR-AUC"))):
        d = lev[(lev.cohort == "test") & (lev.metric == met)]
        rnd = d[d.method == "random"].estimate.iloc[0]
        forest(ax, d, order, xl, ref_x=rnd, pct=False)
        ax.set_title(f"{xl}, starts 2020 or later", loc="left")
    ps.pk.finish(fig, "E2 — Discrimination across the full held-out cohort",
                 "Bars: 95% drug-cluster bootstrap CI (B = 2,000). Dashed: random (ROC 0.5; PR = prevalence). "
                 "◆ = strongest baseline.")
    ps.save(fig, FIG, "e2_discrimination")


def main() -> None:
    ps.setup()
    lev, dif, cur = (pd.read_csv(RES / f) for f in ("levels.csv", "differences.csv", "curves.csv"))
    cal, rel = pd.read_csv(RES / "calibration.csv"), pd.read_csv(RES / "reliability.csv")
    fig_top10(lev)
    fig_differences(dif)
    fig_curves(cur)
    fig_calibration(cal, rel)
    fig_discrimination(lev)


if __name__ == "__main__":
    main()
