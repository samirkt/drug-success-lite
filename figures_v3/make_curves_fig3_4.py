#!/usr/bin/env python3
"""Figures 3 & 4 as real ROC / Precision–Recall curves — re-baselined models (v3).

Identical to figures_v2/make_curves_fig3_4.py except for RUNS (env-overridable) and the CI table
path (local to this directory). Run:

    DSM_RUNS=runs_repro python figures_v3/make_curves_fig3_4.py

Original docstring follows.

Figures 3 & 4 as real ROC / Precision–Recall curves (publication version).

Replaces the AUC-dot-plot versions in ../figures with the actual curves, drawn from the
per-example predictions in runs/<exp>/predictions.parquet (columns: label = y_true,
y_proba = y_score). AUCs and 95% CIs shown in the legend are read from the frozen drug-cluster
bootstrap table analysis/cluster_ci/figure_cis.csv (resampling drugs, not rows — the
reviewer-response CIs; run analysis/cluster_ci/figure_cis.py to regenerate it), so the figures
always match the published numbers — no bootstrap at plot time.

Standalone, but imports `dsm` for the seen/unseen membership (same pattern as make_figures.py).
Run from the repo root:

    uv run python figures_v2/make_curves_fig3_4.py

Outputs:
    figures_v2/figure3.{png,pdf,svg}
    figures_v2/figure4.{png,pdf,svg}
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

# DSM_RUNS=runs_repro reads the staged re-baselined runs (scripts/stage_repro_runs.py).
RUNS = Path(os.environ.get("DSM_RUNS", "runs"))
OUT = Path(__file__).parent

# ── palette ──────────────────────────────────────────────────────────────────
CHANCE = "#9AA3AD"          # reference lines (chance diagonal / base rate)
GRID = "#E6E6E6"
INK = "#222222"
# our-model blue gradient (light -> dark = weaker -> stronger / fewer -> more features)
BLUES = ["#AEC7DC", "#7FA8C9", "#4E82B4", "#2C6099", "#173F6B"]
C_TASK = "#173F6B"          # headline "our/full model"
C_TRANSFER = "#C0504D"      # transferred baselines (warm red)
C_TRANSFER2 = "#8C6D6B"     # second transferred baseline (muted)
C_SEEN = "#2C6099"
C_UNSEEN = "#C0504D"
# colorblind-safe qualitative palette for the single-feature-group panel (Okabe–Ito subset)
QUAL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "figure.dpi": 120,
})


# ── data loaders ─────────────────────────────────────────────────────────────
def load_preds(exp: str) -> tuple[pd.Series, pd.Series]:
    """(y_true, y_score) from runs/<exp>/predictions.parquet."""
    df = pd.read_parquet(RUNS / exp / "predictions.parquet")
    return df["label"].astype(int), df["y_proba"].astype(float)


# CI table regenerated alongside these figures:
#   DSM_RUNS=runs_repro python analysis/cluster_ci/figure_cis.py --out figures_v3/figure_cis.csv
_FIGURE_CIS_PATH = Path(__file__).parent / "figure_cis.csv"
_FIGURE_CIS: dict[str, dict] | None = None


def _figure_ci(key: str, metric: str) -> tuple[float, float, float]:
    """(point, lo, hi) for 'roc_auc' | 'pr_auc' from the frozen drug-cluster CI table."""
    global _FIGURE_CIS
    if _FIGURE_CIS is None:
        _FIGURE_CIS = pd.read_csv(_FIGURE_CIS_PATH).set_index("key").to_dict("index")
    if key not in _FIGURE_CIS:
        raise KeyError(
            f"{key!r} not in {_FIGURE_CIS_PATH} — add it to RUNS_NEEDED in "
            "analysis/cluster_ci/figure_cis.py and rerun it"
        )
    o = _FIGURE_CIS[key]
    stem = metric.removesuffix("_auc")  # roc_auc -> roc_lo/roc_hi columns
    return o[metric], o[f"{stem}_lo"], o[f"{stem}_hi"]


def read_ci(exp: str, metric: str) -> tuple[float, float, float]:
    """(point, lo, hi) for a run, from the drug-cluster CI table."""
    return _figure_ci(exp, metric)


def seen_partition() -> dict[str, tuple[pd.Series, pd.Series]]:
    """Full model (abl_mdtpa) predictions split into seen / unseen drug strata.

    Uses dsm.stratify.seen_lookup to mark each test example seen if any of its drugs appeared in
    training — identical membership rule to the published stratified.json.
    """
    from dsm.datasets import materialize
    from dsm.experiments import DATASETS, EXPERIMENTS
    from dsm.stratify import resolve_dataset, seen_lookup

    spec = EXPERIMENTS["abl_mdtpa"]
    ds_name, kind = resolve_dataset(spec)
    dataset_df = pd.read_parquet(materialize(DATASETS[ds_name]))
    seen_by_id = seen_lookup(dataset_df, kind)

    df = pd.read_parquet(RUNS / "abl_mdtpa" / "predictions.parquet")
    df["seen"] = df["example_id"].astype(str).map(seen_by_id)
    out = {}
    for stratum, sub in (("seen", df[df["seen"]]), ("unseen", df[~df["seen"]])):
        out[stratum] = (sub["label"].astype(int), sub["y_proba"].astype(float))
    return out


def strat_ci(stratum: str, metric: str) -> tuple[float, float, float]:
    """(point, lo, hi) for a seen/unseen stratum, from the drug-cluster CI table."""
    return _figure_ci(stratum, metric)


# ── curve helpers ────────────────────────────────────────────────────────────
def add_roc(ax, y, s, *, color, lw=2.0, z=2) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    ax.plot(fpr, tpr, color=color, lw=lw, solid_capstyle="round", zorder=z)
    return roc_auc_score(y, s)


def add_pr(ax, y, s, *, color, lw=2.0, z=2) -> float:
    prec, rec, _ = precision_recall_curve(y, s)
    ax.plot(rec, prec, color=color, lw=lw, solid_capstyle="round", zorder=z)
    return average_precision_score(y, s)


def style_roc(ax) -> None:
    ax.plot([0, 1], [0, 1], color=CHANCE, lw=1.1, ls="--", zorder=0)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    _finish(ax)


def style_pr(ax, base_rate: float, *, draw_base: bool = True, base_label: bool = True) -> None:
    if draw_base:
        ax.axhline(base_rate, color=CHANCE, lw=1.1, ls="--", zorder=0)
    if base_label:
        # left edge, just above the line — the low-recall region there is empty (PR curves start high).
        ax.text(0.015, base_rate + 0.015, f"base rate {base_rate:.2f}", color="#888888",
                fontsize=7.5, ha="left", va="bottom")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    _finish(ax)


def _finish(ax) -> None:
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def legend_label(name: str, auc: float, lo: float, hi: float) -> str:
    return f"{name}:  {auc:.3f} [{lo:.3f}, {hi:.3f}]"


def _panel_tag(ax, tag: str, title: str) -> None:
    ax.set_title(f"   {title}", loc="left", fontsize=11, fontweight="bold")
    ax.text(-0.02, 1.04, tag, transform=ax.transAxes, fontsize=14, fontweight="bold",
            va="bottom", ha="right")


def _curve_legend(ax, rows, *, title=None, loc="lower right", fontsize=8.2):
    """rows: list of (color, lw, label). Draws a frameless legend of line handles."""
    handles = [Line2D([0], [0], color=c, lw=lw) for c, lw, _ in rows]
    labels = [lab for _, _, lab in rows]
    ax.legend(handles, labels, loc=loc, fontsize=fontsize, frameon=False,
              title=title, title_fontsize=8.4, handlelength=1.6,
              borderaxespad=0.4, labelspacing=0.35)


def _save(fig, name: str) -> None:
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


# ── Figure 3 — model vs transferred baselines ────────────────────────────────
# (label, experiment, color, is_transfer)
_F2 = [
    ("ChemAP (drug approval)", "chemap_di_2019", C_TRANSFER2, True),
    ("HINT adapted (trial outcomes)", "hint_di_2019", C_TRANSFER, True),
    ("molecule only", "abl_molecule", BLUES[1], False),
    ("molecule + disease", "abl_md", BLUES[3], False),
    ("full model", "abl_mdtpa", C_TASK, False),
]


def figure3() -> None:
    fig, (axR, axP) = plt.subplots(1, 2, figsize=(11, 5.2))
    #fig.suptitle("Figure 3:  Drug–indication model vs transferred baselines",
    #             fontsize=13.5, fontweight="bold", y=1.00)

    # test-set prevalence for the PR base-rate line (all rows share the same test set).
    y0, _ = load_preds("abl_mdtpa")
    base_rate = float(y0.mean())

    roc_rows, pr_rows = [], []
    for name, exp, color, is_t in _F2:
        y, s = load_preds(exp)
        lw = 2.8 if exp == "abl_mdtpa" else 2.0
        z = 4 if exp == "abl_mdtpa" else 2
        roc = add_roc(axR, y, s, color=color, lw=lw, z=z)
        pr = add_pr(axP, y, s, color=color, lw=lw, z=z)
        _, rlo, rhi = read_ci(exp, "roc_auc")
        _, plo, phi = read_ci(exp, "pr_auc")
        roc_rows.append((color, lw, legend_label(name, roc, rlo, rhi)))
        pr_rows.append((color, lw, legend_label(name, pr, plo, phi)))

    style_roc(axR)
    _panel_tag(axR, "a", "ROC")
    _curve_legend(axR, roc_rows, title="ROC-AUC [95% CI]", loc="lower right")

    style_pr(axP, base_rate)
    _panel_tag(axP, "b", "Precision–Recall")
    _curve_legend(axP, pr_rows, title="PR-AUC [95% CI]", loc="upper right")

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, "figure3")


# ── Figure 4 — feature signal & generalization (full model) ───────────────────
# col 1: single feature groups
_F3_SINGLE = [
    ("pathway", "abl_pathway"),
    ("target", "abl_target"),
    ("disease", "abl_disease"),
    ("ADMET", "abl_admet"),
    ("molecule", "abl_molecule"),
]
# col 2: cumulative ladder (nested; spelled-out names matching the original figure)
_F3_CUM = [
    ("molecule", "abl_molecule"),
    ("molecule + disease", "abl_md"),
    ("molecule + disease + target", "abl_mdt"),
    ("full model", "abl_mdtpa"),
]
# light -> dark blue across the 4 cumulative rungs
_CUM_BLUES = [BLUES[0], BLUES[1], BLUES[3], BLUES[4]]


def _feature_column(axR, axP, spec, colors, *, order_by_auc, legend_title):
    """Draw ROC (axR) + PR (axP) for a list of (name, exp); return base_rate used."""
    y0, _ = load_preds(spec[0][1])
    base_rate = float(y0.mean())

    rocs, prs = [], []
    for i, (name, exp) in enumerate(spec):
        y, s = load_preds(exp)
        color = colors[i]
        headline = exp == "abl_mdtpa"
        lw = 2.8 if headline else 2.0
        z = 5 if headline else 2 + i
        roc = add_roc(axR, y, s, color=color, lw=lw, z=z)
        pr = add_pr(axP, y, s, color=color, lw=lw, z=z)
        _, rlo, rhi = read_ci(exp, "roc_auc")
        _, plo, phi = read_ci(exp, "pr_auc")
        rocs.append((color, lw, legend_label(name, roc, rlo, rhi), roc))
        prs.append((color, lw, legend_label(name, pr, plo, phi), pr))

    if order_by_auc:  # strongest curve on top of the legend
        rocs.sort(key=lambda r: r[3], reverse=True)
        prs.sort(key=lambda r: r[3], reverse=True)

    style_roc(axR)
    _curve_legend(axR, [(c, lw, lab) for c, lw, lab, _ in rocs],
                  title=legend_title.format("ROC-AUC"), loc="lower right")
    style_pr(axP, base_rate)
    _curve_legend(axP, [(c, lw, lab) for c, lw, lab, _ in prs],
                  title=legend_title.format("PR-AUC"), loc="upper right")


def figure4() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.6))
    (a, b, c), (d, e, f) = axes
    #fig.suptitle("Figure 4:  Feature signal and generalization (full model)",
    #             fontsize=14, fontweight="bold", y=0.995)

    # column headers via panel tags
    _panel_tag(a, "a", "Single feature groups")
    _panel_tag(b, "b", "Cumulative feature sets")
    _panel_tag(c, "c", "Seen vs unseen drugs")
    _panel_tag(d, "d", "Single feature groups")
    _panel_tag(e, "e", "Cumulative feature sets")
    _panel_tag(f, "f", "Seen vs unseen drugs")

    # col 1 — single feature groups (qualitative palette, legend ranked by AUC)
    _feature_column(a, d, _F3_SINGLE, QUAL, order_by_auc=True,
                    legend_title="{} [95% CI]")

    # col 2 - cumulative ladder (sequential blue, keep ladder order)
    _feature_column(b, e, _F3_CUM, _CUM_BLUES, order_by_auc=False,
                    legend_title="{} [95% CI]")

    # col 3 — seen vs unseen drugs (full model)
    strata = seen_partition()
    roc_rows, pr_rows = [], []
    base_rates = {}
    for stratum, color in (("seen", C_SEEN), ("unseen", C_UNSEEN)):
        y, s = strata[stratum]
        n = len(y)
        lw = 2.6
        roc = add_roc(c, y, s, color=color, lw=lw, z=3)
        pr = add_pr(f, y, s, color=color, lw=lw, z=3)
        # per-stratum base rate (faint dashed line in the PR panel)
        base_rates[stratum] = float(y.mean())
        f.axhline(base_rates[stratum], color=color, lw=0.9, ls=":", alpha=0.5, zorder=0)
        _, rlo, rhi = strat_ci(stratum, "roc_auc")
        _, plo, phi = strat_ci(stratum, "pr_auc")
        name = f"{stratum} drugs (n={n:,})"
        roc_rows.append((color, lw, legend_label(name, roc, rlo, rhi)))
        pr_rows.append((color, lw, legend_label(name, pr, plo, phi)))

    style_roc(c)
    _curve_legend(c, roc_rows, title="ROC-AUC [95% CI]", loc="lower right")
    d_roc = strat_ci("seen", "roc_auc")[0] - strat_ci("unseen", "roc_auc")[0]
    #c.text(0.97, 0.30, f"Δ ROC-AUC = {d_roc:.3f}\n(drops but does not collapse)",
    #       transform=c.transAxes, ha="right", va="top", fontsize=8.2, color="#555555")

    # per-stratum base rates already drawn as dotted lines above; skip the generic grey dashed one
    style_pr(f, float(strata["seen"][0].mean()), draw_base=False, base_label=False)
    f.text(0.015, 0.30,
           f"Base rate (seen {base_rates['seen']:.2f}, unseen {base_rates['unseen']:.2f})",
           transform=f.transAxes, color="#888888", fontsize=7.5, ha="left", va="bottom")
    _curve_legend(f, pr_rows, title="PR-AUC [95% CI]", loc="upper right")

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, "figure4")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    figure3()
    figure4()
    print(f"wrote figure3/4 (.png + .pdf + .svg) to ./{OUT.name}/")


if __name__ == "__main__":
    main()
