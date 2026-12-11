#!/usr/bin/env python3
"""E4 figures, from results/*.csv only.

  e4_subgroups.png     top-10% approval rate and ROC-AUC within each subgroup (full, MD, combined rate, random),
                       with n / drugs / approval rate per row.
  e4_differences.png   full - combined (and MD - combined) per subgroup, 95% CI, p and Holm p.
  e4_composition.png   who is in the global top 10% (full, MD, combined) vs the whole test set.

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/e4/plot.py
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
from matplotlib.lines import Line2D  # noqa: E402

RES, FIG = HERE / "results", HERE / "figures"
SHOW = ["full", "md", "combined"]


def fmt_p(p: float) -> str:
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def rows(sub: pd.DataFrame) -> list[tuple[str, str]]:
    """(subgroup key, display label) top to bottom, with dimension headers as (None, header)."""
    out = []
    for dim in ("Molecule", "Drug ID", "Initial phase", "Exploratory"):
        u = sub[sub.dimension == dim]
        if len(u):
            out.append((None, {"Molecule": "Seen in training? (by molecule, primary)",
                               "Drug ID": "Seen in training? (by drug ID)", "Initial phase": "Initial trial phase",
                               "Exploratory": "Exploratory (not prespecified)"}[dim]))
            out += [(r.subgroup, r.level) for r in u.itertuples()]
    return out


def ypos(rs):
    y, ys = 0.0, []
    for k, _ in rs:
        y += 0.75 if k is None else 1.0
        ys.append(y)
    return ys


def label_axis(ax, rs, ys, sub):
    s = sub.set_index("subgroup")
    ax.set_yticks([y for y, (k, _) in zip(ys, rs)],
                  [(f"{lab}  (n={s.loc[k, 'n']:,}, {s.loc[k, 'n_drugs']} drugs, {s.loc[k, 'prevalence']:.0%})"
                    if k else lab) for k, lab in rs], fontsize=8)
    for tl, (k, _) in zip(ax.get_yticklabels(), rs):
        if k is None:
            tl.set_fontweight("semibold"), tl.set_color(ps.INK)
    ax.set_ylim(ys[-1] + 0.7, 0.3)


def fig_subgroups(lev, sub):
    rs = rows(sub)
    ys = ypos(rs)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.6), sharey=True)
    off = {"full": -0.22, "md": 0.0, "combined": 0.22}
    for ax, (metric, xl, k) in zip(axes, (("top10", "Approval rate among top 10% (%)", 100), ("auroc", "ROC-AUC", 1))):
        for y, (key, _) in zip(ys, rs):
            if key is None:
                continue
            L = lev[(lev.subgroup == key) & (lev.metric == metric)].set_index("method")
            for m in SHOW:
                r = L.loc[m]
                ax.errorbar(r.estimate * k, y + off[m], xerr=[[(r.estimate - r.lo) * k], [(r.hi - r.estimate) * k]],
                            fmt="o", color=ps.color(m), ms=5.5, lw=1.4, mec="white", mew=0.7)
            if metric == "top10":
                ax.plot(L.loc["random", "estimate"] * k, y, marker="|", ms=12, mew=2, color=ps.GREY)
        if metric == "auroc":
            ax.axvline(0.5, color=ps.GREY, lw=1, ls="--")
        ax.set_xlabel(xl)
        ax.set_title("Top 10% (within subgroup)" if metric == "top10" else "ROC-AUC (within subgroup)", loc="left")
    label_axis(axes[0], rs, ys, sub)
    handles = [Line2D([], [], color=ps.color(m), marker="o", ls="none", label=ps.label(m)) for m in SHOW]
    handles.append(Line2D([], [], color=ps.GREY, marker="|", ls="none", ms=12, mew=2, label="Random (subgroup rate)"))
    axes[1].legend(handles=handles, loc="upper left", fontsize=8)
    ps.pk.finish(fig, "E4 — Performance within subgroups, test programs starting 2020 or later",
                 "Each subgroup is re-ranked on its own. Seen = the molecule (fingerprint) or drug ID appears in a "
                 "training program. Initial phase = phase of the program's earliest trial; Other = N/A or unknown. "
                 "95% drug-cluster bootstrap CIs, B = 2,000. Exploratory row: new drug ID but a molecule already in "
                 "training (added after the results, not in the Holm family).", wrap=170)
    ps.save(fig, FIG, "e4_subgroups")


def fig_differences(dif, sub):
    rs = rows(sub)
    ys = ypos(rs)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.6), sharey=True)
    for ax, (metric, xl, k) in zip(axes, (("top10", "Difference in top-10% approval rate (pp)", 100),
                                          ("auroc", "Difference in ROC-AUC", 1))):
        for y, (key, _) in zip(ys, rs):
            if key is None:
                continue
            for m, dy in (("full", -0.15), ("md", 0.15)):
                r = dif[(dif.subgroup == key) & (dif.metric == metric) & (dif.a == m) & (dif.b == "combined")].iloc[0]
                ax.errorbar(r["diff"] * k, y + dy, xerr=[[(r["diff"] - r.lo) * k], [(r.hi - r["diff"]) * k]],
                            fmt="o", color=ps.color(m), ms=5.5, lw=1.4, mec="white", mew=0.7)
                if m == "full":
                    tag = fmt_p(r.p) + (f", Holm {fmt_p(r.p_holm)[2:]}" if pd.notna(r.p_holm) else "")
                    ax.text(1.0, y, f"{r['diff'] * k:+.1f}  {tag}" if k == 100 else f"{r['diff']:+.3f}  {tag}",
                            transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7,
                            color=ps.MUTED)
        ax.axvline(0, color=ps.MUTED, lw=1)
        ax.set_xlabel(xl)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + (hi - lo) * 0.55)
        ax.set_title("vs historical combined rate: top 10%" if metric == "top10" else
                     "vs historical combined rate: ROC-AUC", loc="left")
    label_axis(axes[0], rs, ys, sub)
    fig.legend(handles=[Line2D([], [], color=ps.color(m), marker="o", ls="none",
                               label=f"{ps.label(m)} − combined rate") for m in ("full", "md")],
               loc="upper center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 0.93), frameon=False)
    ps.pk.finish(fig, "E4 — Advantage over the combined historical rate, by subgroup",
                 "Paired drug-cluster bootstrap, B = 2,000; two-sided p (text: full model). Holm family "
                 "(prespecified): full − combined, top 10%, across the 9 prespecified subgroups. For a new drug ID "
                 "the drug rate is the training prior, so the combined rate reduces to the disease rate.", wrap=170)
    ps.save(fig, FIG, "e4_differences")


def fig_composition(comp):
    sets = ["Whole test set", "Top 10%: full", "Top 10%: md", "Top 10%: combined"]
    names = ["Whole\ntest set", "Top 10%:\nfull", "Top 10%:\nmol. + dis.", "Top 10%:\ncombined"]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4))
    blues = ["#1f4e9c", "#4a7bd0", "#86a9e3", "#bccff0", ps.GREY]
    for ax, dim in zip(axes, ("Molecule", "Drug ID", "Initial phase")):
        c = comp[comp.dimension == dim]
        levels = list(dict.fromkeys(c.level))
        cols = [ps.color("full"), "#ee9b3a"] if dim != "Initial phase" else blues
        bottom = np.zeros(len(sets))
        x = np.arange(len(sets))
        for lvl, col in zip(levels, cols):
            v = c[c.level == lvl].set_index("set").loc[sets, "share"].to_numpy() * 100
            ax.bar(x, v, bottom=bottom, color=col, width=0.62, edgecolor="white", linewidth=2, label=lvl)
            for xi, b, vi in zip(x, bottom, v):
                if vi >= 4:
                    ax.text(xi, b + vi / 2, f"{vi:.0f}%", ha="center", va="center", fontsize=7.5,
                            color="white" if col not in ("#bccff0", ps.GREY, "#86a9e3") else ps.INK)
            bottom += v
        ax.set_xticks(x, names, fontsize=7.5)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Share of programs (%)")
        ax.set_title({"Molecule": "Seen vs unseen molecule", "Drug ID": "Seen vs unseen drug ID",
                      "Initial phase": "Initial trial phase"}[dim], loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=5, fontsize=7.5, frameon=False)
    ps.pk.finish(fig, "E4 — What the top 10% is made of (2,637 test programs; top 10% = 264)",
                 "Global ranking of the whole test set. Unseen molecules are 10% of the test set but 3% of the full "
                 "model's top 10% (1.5% of the combined rate's).", wrap=170)
    ps.save(fig, FIG, "e4_composition")


def main() -> None:
    ps.setup()
    lev = pd.read_csv(RES / "levels.csv")
    dif = pd.read_csv(RES / "differences.csv")
    sub = pd.read_csv(RES / "subgroups.csv")
    comp = pd.read_csv(RES / "composition.csv")
    fig_subgroups(lev, sub)
    fig_differences(dif, sub)
    fig_composition(comp)


if __name__ == "__main__":
    main()
