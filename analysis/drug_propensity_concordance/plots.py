#!/usr/bin/env python3
"""Figures for the drug-propensity concordance analysis, from the CSVs written by run.py.

    uv run python analysis/drug_propensity_concordance/plots.py

Palette: reference categorical slots 1-3 in fixed order, one per null (unadjusted / disease / drug + disease);
observed values in ink. Same surface, grid and type settings as analysis/similarity_concordance/plots.py.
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
INK, INK2, GRID, MUTED = "#0b0b0b", "#52514e", "#ecebe8", "#8a8984"
NULL_COLOR = {"unadj": BLUE, "disease": ORANGE, "drug": AQUA}
NULL_LABEL = {"unadj": "Unadjusted", "disease": "Disease-adjusted", "drug": "Drug + disease-adjusted"}
NULL_MARK = {"unadj": "s", "disease": "o", "drug": "D"}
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


def fmt_n(k) -> str:
    k = int(k)
    return f"{k / 1000:.0f}k" if k >= 10_000 else f"{k:,}"


def zero(ax, y=0.0):
    ax.axhline(y, color=INK2, lw=0.8, zorder=1)


# ---------------------------------------------------------------- fig 1: adjusted association by similarity
def fig1(bins: pd.DataFrame):
    b = bins[bins.scheme == "main"]
    stats = [("phi_exc", "φ, observed − expected under null"), ("rho_e", "Residual correlation ρₑ")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for c, wt in enumerate(("pair", "disease")):
        for r, (m, ylab) in enumerate(stats):
            ax = axes[r, c]
            for k, nl in enumerate(("unadj", "disease", "drug")):
                s = b[(b.weighting == wt) & (b.null == nl)].sort_values("bin")
                x = s.bin.to_numpy() + (k - 1) * 0.22
                ax.errorbar(x, s[m], yerr=_err(s[m].to_numpy(), s[f"{m}_ci_lo"].to_numpy(), s[f"{m}_ci_hi"].to_numpy()),
                            fmt=NULL_MARK[nl], ms=5, color=NULL_COLOR[nl], elinewidth=1.3, capsize=0,
                            label=NULL_LABEL[nl], zorder=3)
            zero(ax)
            ax.set_ylabel(ylab)
            if r == 0:
                ax.set_title(WEIGHT_LABEL[wt])
            s0 = b[(b.weighting == wt) & (b.null == "drug")].sort_values("bin")
            ax.set_xticks(s0.bin)
            ax.set_xticklabels([f"{lab}\nn={fmt_n(n)}" for lab, n in zip(s0.label, s0.n_pairs)], fontsize=7.5)
            if r == 1:
                ax.set_xlabel("ECFP4 Tanimoto similarity of the pair")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Outcome association between same-disease partners, by similarity, against three nulls\n"
                 "points: observed − expected; bars: 95% cluster-bootstrap CI (union of disease, molecule, two-way)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, "fig1_adjusted_association_by_similarity.png")


# ---------------------------------------------------------------- fig 2: P(partner approved | approved)
def fig2(bins: pd.DataFrame):
    b = bins[bins.scheme == "main"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, wt in zip(axes, ("pair", "disease")):
        s = b[(b.weighting == wt) & (b.null == "drug")].sort_values("bin")
        x = s.bin.to_numpy()
        for k, nl in enumerate(("unadj", "disease", "drug")):
            e = b[(b.weighting == wt) & (b.null == nl)].sort_values("bin")
            ax.plot(x, e.pA_exp, marker=NULL_MARK[nl], ms=6, lw=2, color=NULL_COLOR[nl], label=f"Expected, {NULL_LABEL[nl].lower()}",
                    zorder=2)
        ax.errorbar(x, s.pA, yerr=_err(s.pA.to_numpy(), s.pA_ci_lo.to_numpy(), s.pA_ci_hi.to_numpy()), fmt="o", ms=6,
                    color=INK, elinewidth=1.3, capsize=0, label="Observed (95% cluster CI)", zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lab}\nn={fmt_n(n)}" for lab, n in zip(s.label, s.n_pairs)], fontsize=7.5)
        ax.set_xlabel("ECFP4 Tanimoto similarity of the pair")
        ax.set_title(WEIGHT_LABEL[wt])
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("P(partner approved | anchor approved)")
    axes[0].legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig2_partner_approved.png")


# ---------------------------------------------------------------- fig 3: sensitivity forest
def fig3(sens: pd.DataFrame):
    s = sens[(sens.weighting == "pair") & sens.null.isin(["disease", "drug"])]
    settings = list(dict.fromkeys(s.setting))
    panels = [("phi_exc_hi", "φ excess at T ≥ 0.4", 0.0), ("pA_lift_hi", "P(partner approved | approved) lift, T ≥ 0.4", 1.0)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.34 * len(settings) + 1.4), sharey=True)
    y = np.arange(len(settings))[::-1]
    for ax, (stat, xlabel, ref) in zip(axes, panels):
        for k, nl in enumerate(("disease", "drug")):
            t = s[s.stat == stat].set_index(["setting", "null"])
            v = np.array([t.loc[(st, nl), "value"] for st in settings])
            lo = np.array([t.loc[(st, nl), "ci_lo"] for st in settings])
            hi = np.array([t.loc[(st, nl), "ci_hi"] for st in settings])
            ax.errorbar(v, y + (0.17 if k == 0 else -0.17), xerr=_err(v, lo, hi), fmt=NULL_MARK[nl], ms=4.5,
                        color=NULL_COLOR[nl], elinewidth=1.2, capsize=0, label=NULL_LABEL[nl])
        ax.axvline(ref, color=INK2, lw=0.8)
        if stat == "pA_lift_hi":  # a few tiny subsets have very wide CIs: truncate and mark
            cap = 4.0
            ax.set_xlim(0, cap)
            t = s[s.stat == stat]
            for k, nl in enumerate(("disease", "drug")):
                for yy, st in zip(y, settings):
                    if t[(t.setting == st) & (t.null == nl)].ci_hi.iloc[0] > cap:
                        ax.annotate("▸", (cap, yy + (0.17 if k == 0 else -0.17)), ha="right", va="center",
                                    color=NULL_COLOR[nl], fontsize=8, annotation_clip=False)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
    n_hi = s[(s.stat == "phi_exc_hi") & (s.null == "drug")].set_index("setting").n_hi_pairs
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{st}  (n={int(n_hi[st]):,})" for st in settings], fontsize=7.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, fontsize=8)
    fig.suptitle("Sensitivity analyses, pair-weighted (n = pairs with T ≥ 0.4; bars = 95% cluster CI; ▸ = CI truncated)",
                 x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fig3_sensitivity_forest.png")


# ---------------------------------------------------------------- fig 4: propensity diagnostics and calibration
def fig4(units: pd.DataFrame, cal: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    ax = axes[0]
    bins_ = np.linspace(0, 1, 26)
    for lab, color, name in ((1, BLUE, "Approved in this disease"), (0, ORANGE, "Failed in this disease")):
        v = units.loc[(units.label == lab) & (units.N_other > 0), "r_smoothed"]
        ax.hist(v, bins=bins_, density=True, histtype="step", lw=2, color=color, label=f"{name} (n={len(v):,})")
    ax.set_xlabel("Smoothed approval rate in non-equivalent other diseases, r")
    ax.set_ylabel("Density")
    ax.set_title("A. Drug history by outcome (units with history)")
    ax.legend(fontsize=7.5)

    real = cal[cal.world == "real data"].iloc[0]
    syn = cal[cal.world != "real data"]
    for ax, nl, title in ((axes[1], "disease", "B. Disease-null φ excess"), (axes[2], "drug", "C. φ excess left after drug adjustment")):
        for lam, mk in ((1.0, "o"), (0.5, "^")):
            t = syn[syn.lam == lam]
            ax.scatter(t.beta_logit_r, t[f"{nl}.phi_exc_hi"], s=28, marker=mk, color=MUTED, edgecolor="#fcfcfb", lw=0.8,
                       label=f"Drug-quality-only world, analogue sharing λ={lam:g}", zorder=2)
        ax.scatter([real.beta_logit_r], [real[f"{nl}.phi_exc_hi"]], s=110, marker="*", color=AQUA if nl == "drug" else ORANGE,
                   edgecolor=INK, lw=0.6, label="Real data", zorder=3)
        ax.annotate("real data", (real.beta_logit_r, real[f"{nl}.phi_exc_hi"]), xytext=(6, 6), textcoords="offset points",
                    fontsize=8, color=INK)
        zero(ax)
        ax.axvline(real.beta_logit_r, color=INK2, lw=0.6, ls=":")
        ax.set_xlabel("History strength: fitted β on logit r")
        ax.set_ylabel("φ excess at T ≥ 0.4, pair-weighted")
        ax.set_title(title)
    axes[1].legend(fontsize=7, loc="upper left")
    ymax = max(axes[1].get_ylim()[1], axes[2].get_ylim()[1])
    ymin = min(axes[1].get_ylim()[0], axes[2].get_ylim()[0])
    for ax in axes[1:]:
        ax.set_ylim(ymin, ymax)
    fig.tight_layout()
    save(fig, "fig4_propensity_calibration.png")


def main():
    bins = pd.read_csv(HERE / "bins.csv")
    fig1(bins)
    fig2(bins)
    fig3(pd.read_csv(HERE / "sensitivity.csv"))
    fig4(pd.read_parquet(HERE / "units.parquet"), pd.read_csv(HERE / "calibration.csv"))


if __name__ == "__main__":
    main()
