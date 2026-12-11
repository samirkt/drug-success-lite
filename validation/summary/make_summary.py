#!/usr/bin/env python3
"""One-page validation summary: validation/figures/summary.{png,pdf}. Reads only saved results CSVs.

  A  E2  top-10% approval rate by method (test, starts 2020+), 95% CI.
  B  E1  molecule + disease trained on settled programs only vs size-matched random subsamples, by buffer T.
  C  E3  top-10% approval rate, 2020-21 starts: resolved only vs unresolved added.
  D  E4  full - combined rate (top 10%) by prespecified subgroup, 95% CI.
  E  Claims status (summary/claims.csv).

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/summary/make_summary.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V = HERE.parent
sys.path.insert(0, str(V))
import plot_style as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

WARN, NA = "#e3a008", ps.GREY  # status colours (with OK/BAD from plot_style); always shown with a text label
STATUS = {"Supported": ps.OK, "Qualify": WARN, "Remove": ps.BAD, "Not tested": NA}


def panel_e2(ax):
    lev = pd.read_csv(V / "e2" / "results" / "levels.csv")
    L = lev[(lev.cohort == "test") & (lev.metric == "top10")].sort_values("estimate")
    y = np.arange(len(L))
    for yi, r in zip(y, L.itertuples()):
        ax.errorbar(r.estimate * 100, yi, xerr=[[(r.estimate - r.lo) * 100], [(r.hi - r.estimate) * 100]], fmt="o",
                    color=ps.color(r.method), ms=6, lw=1.6, mec="white", mew=0.7)
        ax.text(r.hi * 100 + 1, yi, f"{r.estimate * 100:.1f}", va="center", fontsize=7, color=ps.MUTED)
    ax.set_yticks(y, [ps.label(m) for m in L.method], fontsize=7.5)
    ax.set_xlabel("Approval rate among top 10% (%)")
    ax.set_xlim(15, 85)
    ax.set_title("A  E2 · Stronger baselines (starts 2020+)", loc="left", fontsize=10)
    d = pd.read_csv(V / "e2" / "results" / "differences.csv")
    r = d[(d.cohort == "test") & (d.a == "full") & (d.b == "combined") & (d.metric == "top10")].iloc[0]
    ax.text(0.98, 0.04, f"Full − combined: {r['diff'] * 100:+.1f} pp\n[{r.lo * 100:.1f}, {r.hi * 100:.1f}], Holm p = "
            f"{r.p_holm:.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=ps.INK)


def panel_e1(ax):
    band = pd.read_csv(V / "e1" / "results" / "subsample_band.csv")
    lev = pd.read_csv(V / "e1" / "results" / "levels.csv")
    ts = [2, 3, 5]
    x = np.arange(3)
    b = band[(band.cohort == "test") & (band.model == "md") & (band.metric == "top10")].set_index("T").loc[ts]
    ax.fill_between(x, b.sub_lo * 100, b.sub_hi * 100, color=ps.GREY, alpha=0.35, lw=0, label="Random subsets, same size")
    ax.plot(x, b.sub_mean * 100, color=ps.GREY, lw=1.3)
    L = lev[(lev.cohort == "test") & (lev.model == "md") & (lev.metric == "top10")]
    r = pd.concat([L[(L["T"] == T) & (L.method == f"md_R{T}")] for T in ts])
    ax.errorbar(x, r.estimate * 100, yerr=[(r.estimate - r.lo) * 100, (r.hi - r.estimate) * 100], fmt="o",
                color=ps.color("md"), ms=6, lw=1.6, mec="white", mew=0.7, label="Settled programs only")
    cb = pd.concat([L[(L["T"] == T) & (L.method == f"combined_R{T}")] for T in ts])
    ax.plot(x, cb.estimate * 100, color=ps.color("combined"), ls="--", marker="s", ms=3.5, lw=1.3,
            label="Combined rate, same data")
    fd = L[L.method == "md_fulldata"].estimate.iloc[0] * 100
    ax.axhline(fd, color=ps.color("md"), ls=":", lw=1.3, label=f"All training data ({fd:.1f}%)")
    ax.set_xticks(x, [f"T = {T} y" for T in ts])
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylabel("Top 10% approved (%)")
    ax.set_xlabel("Buffer: trials completed ≥ T years before cutoff")
    ax.legend(fontsize=6.5, loc="lower left", ncol=2)
    ax.set_ylim(20, 70)
    ax.set_title("B  E1 · Temporal leakage (molecule + disease)", loc="left", fontsize=10)


def panel_e3(ax):
    lev = pd.read_csv(V / "e3" / "results" / "levels.csv")
    meths = ["full", "md", "combined", "random"]
    x = np.arange(len(meths))
    w = 0.38
    for j, (c, a) in enumerate((("resolved", 0.45), ("expanded", 1.0))):
        L = lev[(lev.cohort == c) & (lev.metric == "top10")].set_index("method").loc[meths]
        xs = x + (j - 0.5) * w
        ax.bar(xs, L.estimate * 100, width=w, color=[ps.color(m) for m in meths], alpha=a, edgecolor="white", lw=1.5)
        ax.errorbar(xs, L.estimate * 100, yerr=[(L.estimate - L.lo) * 100, (L.hi - L.estimate) * 100], fmt="none",
                    ecolor=ps.INK, lw=0.9)
        for xi, v in zip(xs, L.estimate):
            ax.text(xi, 1.5, f"{v * 100:.0f}", ha="center", va="bottom", fontsize=6.5, color=ps.INK)
    ax.set_xticks(x, ["Full", "Mol. + dis.", "Combined", "Random"], fontsize=7.5)
    ax.set_ylabel("Top 10% approved (%)")
    ax.set_ylim(0, 78)
    ax.set_title("C  E3 · Unresolved programs added (2020–21)", loc="left", fontsize=10)
    ax.text(0.98, 0.97, "pale: resolved only (14.1% approved)\nsolid: + 1,173 unresolved (7.9%)",
            transform=ax.transAxes, ha="right", va="top", fontsize=7, color=ps.MUTED)


def panel_e4(ax):
    dif = pd.read_csv(V / "e4" / "results" / "differences.csv")
    sub = pd.read_csv(V / "e4" / "results" / "subgroups.csv")
    sub = sub[sub.dimension != "Exploratory"]
    d = dif[(dif.a == "full") & (dif.b == "combined") & (dif.metric == "top10")].set_index("subgroup")
    y = np.arange(len(sub))
    labs = []
    for yi, s in zip(y, sub.itertuples()):
        r = d.loc[s.subgroup]
        ax.errorbar(r["diff"] * 100, yi, xerr=[[(r["diff"] - r.lo) * 100], [(r.hi - r["diff"]) * 100]], fmt="o",
                    color=ps.color("full"), ms=5.5, lw=1.5, mec="white", mew=0.7)
        pre = {"Molecule": "Molecule", "Drug ID": "Drug ID"}.get(s.dimension, "")
        labs.append(f"{pre + ': ' if pre else ''}{s.level} (n={s.n:,})")
    ax.axvline(0, color=ps.MUTED, lw=1)
    ax.set_yticks(y, labs, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Full − combined rate, top 10% (pp)")
    ax.set_title("D  E4 · Subgroups (none Holm-significant)", loc="left", fontsize=10)


def panel_claims(ax):
    c = pd.read_csv(HERE / "claims.csv")
    ax.axis("off")
    ax.set_title("E  Manuscript claims", loc="left", fontsize=10)
    n = len(c)
    for i, r in enumerate(c.itertuples()):
        y = 1 - (i + 0.5) / n
        col = STATUS[r.verdict]
        ax.add_patch(plt.Rectangle((0.0, y - 0.033), 0.135, 0.066, color=col, transform=ax.transAxes, lw=0))
        ax.text(0.0675, y, r.verdict, transform=ax.transAxes, ha="center", va="center", fontsize=7.5,
                color="white" if r.verdict != "Not tested" else ps.INK, fontweight="semibold")
        ax.text(0.15, y + 0.012, f"{r.id}  {r.short}", transform=ax.transAxes, va="bottom", fontsize=8, color=ps.INK)
        ax.text(0.15, y - 0.004, f"{r.key_number}" + (f"  ({r.experiments})" if r.experiments != "—" else ""), transform=ax.transAxes, va="top",
                fontsize=6.8, color=ps.MUTED)


def main() -> None:
    ps.setup()
    fig = plt.figure(figsize=(14, 10.5))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1.15], hspace=0.42, wspace=0.42)
    panel_e2(fig.add_subplot(gs[0, 0]))
    panel_e1(fig.add_subplot(gs[0, 1]))
    panel_e3(fig.add_subplot(gs[0, 2]))
    panel_e4(fig.add_subplot(gs[1, 0]))
    panel_claims(fig.add_subplot(gs[1, 1:]))
    ps.pk.finish(fig, "Validation summary: experiments E1–E4 and the status of each manuscript claim",
                 "Test programs started 2020 or later unless stated (2,637). All CIs: 95% drug-cluster paired "
                 "bootstrap, B = 2,000. Combined rate = prespecified strongest baseline (historical drug + disease "
                 "approval rates, chosen on training-period CV). Status follows PROTOCOL §1.7 (Supported / Qualify / "
                 "Remove). Details: validation/CLAIMS.md and each experiment's README.", wrap=190)
    ps.save(fig, V / "figures", "summary")


if __name__ == "__main__":
    main()
