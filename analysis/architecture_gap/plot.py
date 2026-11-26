#!/usr/bin/env python3
"""Figures and the results table for analysis/architecture_gap (reads summary_<tag>.csv and strata_<tag>.csv only).

    uv run python analysis/architecture_gap/plot.py            # tag full
    uv run python analysis/architecture_gap/plot.py --tag smoke

Values are medians over repeats; error bars are the median per-repeat 95% paired drug-cluster bootstrap CI.
Colours: the dataviz reference categorical slots 1-3 (validated all-pairs for three series); every series is also
direct-labelled, since slot 3 is below 3:1 contrast on white.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ARCHS = ("xgb", "rf", "logreg")
ARCH_LABEL = {"xgb": "XGBoost", "rf": "Random forest", "logreg": "Logistic regression"}
FEATS = {"md": "Molecule + disease", "full": "Full features"}
COLOR = {"xgb": "#2a78d6", "rf": "#eb6834", "logreg": "#1baf7a"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": "white",
})


def get(summ, basis, metric, subset="all"):
    r = summ[(summ.subset == subset) & (summ.basis == basis) & (summ.metric == metric)]
    assert len(r) == 1, (basis, metric, len(r))
    return r.iloc[0]


def fig_seen_unseen(summ, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, (f, title) in zip(axes, FEATS.items()):
        prior = get(summ, "paired", "prior_unseen")["median"]
        ax.axhline(prior, color=INK2, ls="--", lw=1)
        ax.text(2.47, prior + 0.002, f"disease prior {prior:.3f}", ha="right", va="bottom", fontsize=8, color=INK2)
        for i, a in enumerate(ARCHS):
            rows = [(i - 0.12, f"{a}_{f}_unseen", "unseen", "white"), (i + 0.12, f"{a}_{f}_seenp", "seen", COLOR[a])]
            ys = []
            for x, m, lab, face in rows:
                r = get(summ, "paired", m)
                ys.append(r["median"])
                ax.errorbar(x, r["median"], yerr=[[r["median"] - r.median_ci_lo], [r.median_ci_hi - r["median"]]],
                            fmt="o", ms=8, mfc=face, mec=COLOR[a], mew=2, ecolor=COLOR[a], elinewidth=2, capsize=0)
                left = lab == "unseen"
                ax.text(x + (-0.06 if left else 0.06), r["median"], f"{lab}\n{r['median']:.3f}",
                        ha="right" if left else "left", va="center", fontsize=7.5, color=INK)
            ax.plot([i - 0.12, i + 0.12], ys, color=COLOR[a], lw=2, zorder=1)
        ax.set_xticks(range(len(ARCHS)), [ARCH_LABEL[a] for a in ARCHS])
        ax.set_xlim(-0.5, 2.5)
        ax.set_title(title, fontsize=10, color=INK)
    axes[0].set_ylabel("Pooled within-drug AUROC")
    n = get(summ, "paired", "xgb_md_unseen")
    fig.suptitle(f"Seen vs unseen drugs on identical comparisons "
                 f"(~{int(n.n_drugs)} drugs, ~{int(n.n_pairs):,} comparisons per repeat)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_gap(summ, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    labels = [f"{ARCH_LABEL[a]}\n{FEATS[f].lower()}" for f in FEATS for a in ARCHS]
    for ax, (pre, title) in zip(axes, (("", "Pooled (pair-weighted)"), ("macro:", "Drug-equal (macro)"))):
        ax.axvline(0, color=INK2, lw=1)
        for j, (f, a) in enumerate([(f, a) for f in FEATS for a in ARCHS]):
            r = get(summ, "paired", f"{pre}{a}_{f}_seenp-{a}_{f}_unseen")
            y = len(labels) - 1 - j
            ax.errorbar(r["median"], y, xerr=[[r["median"] - r.median_ci_lo], [r.median_ci_hi - r["median"]]],
                        fmt="o", ms=8, color=COLOR[a], mfc=COLOR[a] if f == "md" else "white", mew=2,
                        elinewidth=2, capsize=0)
            ax.text(r.median_ci_hi + 0.004, y, f"{r['median']:+.3f}  ({int(r.ci_excludes_0_pos)}/{int(r.repeats)})",
                    va="center", fontsize=7.5, color=INK)
        ax.set_yticks(range(len(labels)), labels[::-1], fontsize=8)
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("Seen − unseen AUROC")
    fig.suptitle("Seen − unseen gap (paired; label: median, repeats with CI > 0)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_history(strata, out):
    s = strata[strata.basis == "strata"]
    bins = s.drop_duplicates("bin_lo").sort_values("bin_lo")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, (f, title) in zip(axes, FEATS.items()):
        ax.axhline(0, color=INK2, lw=1)
        for k, a in enumerate(ARCHS):
            r = s[s.metric == f"{a}_{f}_seenp-{a}_{f}_unseen"].set_index("bin_lo").loc[bins.bin_lo]
            x = [i + (k - 1) * 0.12 for i in range(len(bins))]
            ax.errorbar(x, r["median"], yerr=[r["median"] - r.median_ci_lo, r.median_ci_hi - r["median"]],
                        fmt="o-", ms=7, lw=2, color=COLOR[a], elinewidth=1.5, capsize=0, label=ARCH_LABEL[a])
        ntxt = [f"{b}\nn={int(n)}" for b, n in zip(bins.bin, bins.n_drugs)]
        ax.set_xticks(range(len(bins)), ntxt, fontsize=8)
        ax.set_xlim(-0.5, len(bins) - 0.5)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("Drug's other indications in the seen training fold (n = drugs)")
    axes[0].set_ylabel("Seen − unseen pooled AUROC")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Seen − unseen gap by available drug history (descriptive)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fmt(r, delta=False):
    v = f"{r['median']:+.3f}" if delta else f"{r['median']:.3f}"
    s = f"{v} [{r.median_ci_lo:+.3f}, {r.median_ci_hi:+.3f}]" if delta else f"{v} [{r.median_ci_lo:.3f}, {r.median_ci_hi:.3f}]"
    if delta:
        s += f"; >0 {int(r.ci_excludes_0_pos)}/{int(r.repeats)}, <0 {int(r.ci_excludes_0_neg)}/{int(r.repeats)}"
    return s


def table(summ, out):
    lines = ["| model | unseen pooled | unseen macro | seen pooled (purged) | seen macro (purged) | "
             "seen − unseen pooled (paired) | unseen − prior pooled | unseen − own disease-only pooled |",
             "|---|---|---|---|---|---|---|---|"]
    for f in FEATS:
        for a in ARCHS:
            m = f"{a}_{f}"
            lines.append("| " + " | ".join([
                f"{ARCH_LABEL[a]}, {FEATS[f].lower()}",
                fmt(get(summ, "all", f"{m}_unseen")), fmt(get(summ, "all", f"macro:{m}_unseen")),
                fmt(get(summ, "paired", f"{m}_seenp")), fmt(get(summ, "paired", f"macro:{m}_seenp")),
                fmt(get(summ, "paired", f"{m}_seenp-{m}_unseen"), True),
                fmt(get(summ, "all", f"{m}_unseen-prior_unseen"), True),
                fmt(get(summ, "all", f"{m}_unseen-{a}_dis_unseen"), True)]) + " |")
    for a in ARCHS:
        lines.append(f"| {ARCH_LABEL[a]}, disease only | {fmt(get(summ, 'all', f'{a}_dis_unseen'))} | "
                     f"{fmt(get(summ, 'all', f'macro:{a}_dis_unseen'))} | – | – | – | "
                     f"{fmt(get(summ, 'all', f'{a}_dis_unseen-prior_unseen'), True)} | – |")
    lines.append(f"| disease prior | {fmt(get(summ, 'all', 'prior_unseen'))} | "
                 f"{fmt(get(summ, 'all', 'macro:prior_unseen'))} | – | – | – | – | – |")
    out.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    tag = ap.parse_args().tag
    summ = pd.read_csv(HERE / f"summary_{tag}.csv")
    strata = pd.read_csv(HERE / f"strata_{tag}.csv")
    fig_seen_unseen(summ, HERE / f"fig_seen_unseen_{tag}.png")
    fig_gap(summ, HERE / f"fig_gap_{tag}.png")
    fig_history(strata, HERE / f"fig_history_{tag}.png")
    table(summ, HERE / f"results_table_{tag}.md")
    print(f"wrote fig_seen_unseen_{tag}.png, fig_gap_{tag}.png, fig_history_{tag}.png, results_table_{tag}.md")


if __name__ == "__main__":
    main()
