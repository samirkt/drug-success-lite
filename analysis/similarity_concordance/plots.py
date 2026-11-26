#!/usr/bin/env python3
"""Figures for the similarity-concordance analysis, from the CSVs written by run.py.

    uv run python analysis/similarity_concordance/plots.py

Palette: reference categorical slots 1-3 (blue / orange / aqua); permutation null in neutral gray.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
NULL, NULL_BAND = "#8a8984", "#e4e3df"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#ecebe8"
WEIGHT_LABEL = {"pair": "Pair-weighted", "disease": "Disease-equal"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "legend.frameon": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
})


def save(fig, name):
    fig.savefig(HERE / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def _err(v, lo, hi):
    return np.vstack([np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)])


def null_vs_observed(ax, x, obs, lo, hi, nlo, nhi, nmean, color=BLUE, label="Observed"):
    ax.bar(x, nhi - nlo, bottom=nlo, width=0.55, color=NULL_BAND, label="Permutation null (95%)", zorder=1)
    ax.scatter(x, nmean, marker="_", s=260, color=NULL, linewidths=2, label="Null mean", zorder=2)
    ax.errorbar(x, obs, yerr=_err(obs, lo, hi), fmt="o", ms=5, color=color, ecolor=color, elinewidth=1.4, capsize=0,
                label=f"{label} (95% cluster CI)", zorder=3)


def fmt_n(k) -> str:
    k = int(k)
    return f"{k / 1000:.0f}k" if k >= 10_000 else f"{k:,}"


def xticks_with_n(ax, labels, n):
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([f"{lab}\nn={fmt_n(k)}" for lab, k in zip(labels, n)], fontsize=7.5)
    ax.set_xlabel("ECFP4 Tanimoto similarity of the pair")


def fig_concordance(bins):
    b = bins[bins.scheme == "main"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for ax, wt in zip(axes, ["pair", "disease"]):
        g = b[b.weighting == wt].sort_values("bin")
        x = np.arange(len(g))
        null_vs_observed(ax, x, g.obs, g.obs_ci_lo, g.obs_ci_hi, g.obs_null_lo, g.obs_null_hi, g.expected)
        xticks_with_n(ax, g.label, g.n_pairs)
        ax.set_title(WEIGHT_LABEL[wt])
        ax.set_ylabel("P(both share the outcome)")
    axes[0].legend(loc="lower left", fontsize=7.5)
    fig.suptitle("Outcome concordance of same-disease molecule pairs vs. a within-disease label-permutation null",
                 fontsize=10.5, color=INK, y=1.02)
    save(fig, "fig1_concordance_by_similarity.png")


def fig_decomposition(bins):
    """Concordance = f(approved-end share, label association). Show both against the null."""
    b = bins[bins.scheme == "main"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
    for r, wt in enumerate(["pair", "disease"]):
        g = b[b.weighting == wt].sort_values("bin")
        x = np.arange(len(g))
        ax = axes[r, 0]
        ax.axhline(0, color=NULL, lw=1)
        ax.bar(x, g.exc_null_hi - g.exc_null_lo, bottom=g.exc_null_lo, width=0.55, color=NULL_BAND, label="Null (95%)")
        ax.errorbar(x, g.exc, yerr=_err(g.exc, g.exc_ci_lo, g.exc_ci_hi), fmt="o", ms=5, color=BLUE, elinewidth=1.4, label="Observed")
        ax.set_ylabel(f"{WEIGHT_LABEL[wt]}\n\nExcess concordance\n(observed - null)")
        ax = axes[r, 1]
        null_vs_observed(ax, x, g.app_obs, g.app_obs + (g.app_exc_ci_lo - g.app_exc), g.app_obs + (g.app_exc_ci_hi - g.app_exc),
                         g.app_expected + g.app_exc_null_lo, g.app_expected + g.app_exc_null_hi, g.app_expected, color=ORANGE)
        ax.set_ylabel("Share of pair ends approved")
        ax = axes[r, 2]
        null_vs_observed(ax, x, g.phi, g.phi_ci_lo, g.phi_ci_hi, g.phi_null_lo, g.phi_null_hi, g.phi_null_mean, color=AQUA)
        ax.set_ylabel("Label correlation φ within bin")
        for ax in axes[r]:
            xticks_with_n(ax, g.label, g.n_pairs)
            if r == 0:
                ax.set_xlabel("")
    axes[0, 0].set_title("A. Concordance excess")
    axes[0, 1].set_title("B. Approved molecules enriched in similar pairs")
    axes[0, 2].set_title("C. Outcome association between pair ends")
    axes[0, 1].legend(loc="upper left", fontsize=7)
    axes[0, 2].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    save(fig, "fig2_decomposition.png")


def fig_partner(bins):
    b = bins[bins.scheme == "main"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    for r, wt in enumerate(["pair", "disease"]):
        g = b[b.weighting == wt].sort_values("bin")
        x = np.arange(len(g))
        for c, (m, title, color) in enumerate([("pA", "P(partner approved | anchor approved)", BLUE),
                                                ("pF", "P(partner failed | anchor failed)", ORANGE)]):
            ax = axes[r, c]
            obs, exp = g[f"{m}_obs"], g[f"{m}_expected"]
            exc = g[f"{m}_exc"]
            null_vs_observed(ax, x, obs, obs + (g[f"{m}_exc_ci_lo"] - exc), obs + (g[f"{m}_exc_ci_hi"] - exc),
                             exp + g[f"{m}_exc_null_lo"], exp + g[f"{m}_exc_null_hi"], exp, color=color)
            xticks_with_n(ax, g.label, g.n_pairs)
            ax.set_title(f"{title} — {WEIGHT_LABEL[wt].lower()}", fontsize=9)
            if r == 0:
                ax.set_xlabel("")
    axes[0, 0].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    save(fig, "fig3_partner_outcome.png")


def fig_hist(pairs):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    edges = np.linspace(0, 1, 41)
    for t, color in [("FF", ORANGE), ("AF", AQUA), ("AA", BLUE)]:
        v = pairs.loc[pairs.type == t, "T"]
        h, _ = np.histogram(v, edges)
        ax.step(edges[:-1], np.maximum(h / len(v), 1e-7), where="post", color=color, lw=2, label=f"{t} (n={len(v):,})")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 1)
    ax.set_xlabel("ECFP4 Tanimoto similarity")
    ax.set_ylabel("Share of pairs of this type (log)")
    ax.set_title("Similarity distribution by pair outcome type")
    ax.legend(fontsize=8)
    save(fig, "fig4_similarity_by_pair_type.png")


def fig_forest(sens):
    stats = [("phi_hi", "Label correlation φ, T≥0.4\n(minus null mean)"),
             ("app_exc_hi", "Approved-end share, T≥0.4\n(minus null)"),
             ("exc_hi_minus_lo", "Concordance excess,\nT≥0.4 minus T<0.3")]
    settings = list(dict.fromkeys(sens.loc[sens.stat == "phi_hi", "setting"]))
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.42 * len(settings) + 1.4), sharey=True)
    y = np.arange(len(settings))[::-1]
    for ax, (st, title) in zip(axes, stats):
        ax.axvline(0, color=NULL, lw=1)
        for off, wt, color in [(0.15, "pair", BLUE), (-0.15, "disease", ORANGE)]:
            g = sens[(sens.stat == st) & (sens.weighting == wt)].set_index("setting").reindex(settings)
            ax.errorbar(g.vs_null, y + off, xerr=_err(g.vs_null, g.vs_null_ci_lo, g.vs_null_ci_hi), fmt="o", ms=4,
                        color=color, elinewidth=1.2, label=WEIGHT_LABEL[wt])
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(settings, fontsize=8)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Sensitivity analyses (95% CI = union of disease- and molecule-cluster bootstraps)", fontsize=10.5, y=1.0)
    fig.tight_layout()
    save(fig, "fig5_sensitivity_forest.png")


def fig_mechanism(mech):
    cells = mech[mech.section == "cells_target"]
    fe = mech[mech.section == "fe_model"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (m, title) in zip(axes[:2], [("pA_exc", "P(partner approved | approved) − null"),
                                         ("phi", "Label correlation φ − null mean")]):
        ax.axhline(0, color=NULL, lw=1)
        for off, wt, color in [(-0.12, "pair", BLUE), (0.12, "disease", ORANGE)]:
            g = cells[cells.weighting == wt]
            x = np.arange(len(g)) + off
            base = g[f"{m}_null_mean"] if m == "phi" else 0
            v = g[f"{m}_value"] - base
            ax.errorbar(x, v, yerr=_err(v, g[f"{m}_ci_lo"] - base, g[f"{m}_ci_hi"] - base), fmt="o", ms=5, color=color,
                        elinewidth=1.3, label=WEIGHT_LABEL[wt])
        g = cells[cells.weighting == "pair"]
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels([f"{s.replace(', ', chr(10))}\nn={fmt_n(k)}" for s, k in zip(g["item"], g.n_pairs)], fontsize=7.5)
        ax.set_title(title, fontsize=9)
    axes[0].legend(loc="upper left", fontsize=7.5)
    ax = axes[2]
    ax.axvline(0, color=NULL, lw=1)
    rows = [(r.item.split(":")[0], r.stat.replace("fe.", ""), r.weighting, r.value, r.ci_lo, r.ci_hi) for r in fe.itertuples()]
    labels = list(dict.fromkeys(f"{a}: {b}" for a, b, *_ in rows))
    y = {lab: i for i, lab in enumerate(labels[::-1])}
    for a, b, wt, v, lo, hi in rows:
        off = 0.15 if wt == "pair" else -0.15
        ax.errorbar([v], [y[f"{a}: {b}"] + off], xerr=_err(np.array([v]), np.array([lo]), np.array([hi])), fmt="o", ms=4,
                    color=BLUE if wt == "pair" else ORANGE, elinewidth=1.2)
    ax.set_yticks(list(y.values()))
    ax.set_yticklabels(list(y.keys()), fontsize=8)
    ax.set_xlabel("Disease-FE linear-probability coefficient on concordance")
    ax.set_title("Concordance model: T alone (M0) vs + mechanism (M1)", fontsize=9)
    ax.grid(axis="y", visible=False)
    fig.suptitle("Mechanism subset (both molecules have targets and Reactome pathways)", fontsize=10.5, y=1.02)
    fig.tight_layout()
    save(fig, "fig6_mechanism.png")


def main():
    bins = pd.read_csv(HERE / "bins.csv")
    fig_concordance(bins)
    fig_decomposition(bins)
    fig_partner(bins)
    fig_hist(pd.read_parquet(HERE / "pairs.parquet", columns=["T", "type"]))
    fig_forest(pd.read_csv(HERE / "sensitivity.csv"))
    fig_mechanism(pd.read_csv(HERE / "mechanism.csv"))


if __name__ == "__main__":
    main()
