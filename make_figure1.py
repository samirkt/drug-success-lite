"""Generate revised Figure 1 — drug–indication approval forecast.

Key clarifications in this revision:
1. All model variants require only drug + disease as direct inputs.
2. For the full model, target / pathway / ADMET features are added inside the
   featurization step, not supplied as separate model inputs.
3. DrugBank and ADMET-AI are shown as separate resources.

Run:
    uv run python make_figure1.py

Outputs:
    figures/figure1.pdf
    figures/figure1.png
    figures/figure1.svg
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = Path(__file__).parent / "figures"

# ── palette ───────────────────────────────────────────────────────────────────
INK = "#1A1A1A"
MID = "#555555"
NAVY = "#1B3A6B"
GREY_FC = "#EEF1F4"
GREY_EC = "#9AA3AD"
AMBER_FC = "#FBEEDD"
AMBER_EC = "#C9772E"
AMBER_TX = "#8A4B12"
CRIM = "#8B1A1A"
WHITE = "#FFFFFF"

# ── cohort headline numbers ───────────────────────────────────────────────────
PAIRS, DRUGS, INDS, POS, NTEST = "14,134", "2,313", "4,190", "17.5%", "2,637"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def box(ax, cx, cy, w, h, text, *, fc, ec, tc=INK, fs=8.0, fw="normal", lw=1.1):
    ax.add_patch(
        Rectangle(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=2,
        )
    )
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=tc,
        fontweight=fw,
        linespacing=1.25,
        zorder=3,
    )
    return (cx, cy, w, h)


def anc(b, side):
    cx, cy, w, h = b
    return {
        "L": (cx - w / 2, cy),
        "R": (cx + w / 2, cy),
        "T": (cx, cy + h / 2),
        "B": (cx, cy - h / 2),
    }[side]


def arrow(ax, p0, p1, *, color=MID, lw=1.1, ms=9):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle="-|>",
            mutation_scale=ms,
            lw=lw,
            color=color,
            shrinkA=1,
            shrinkB=1,
            zorder=1,
        )
    )


def panel_timeline(ax):
    ax.text(0.0, 0.97, "a", fontsize=13, fontweight="bold", color=INK, va="top")
    ax.text(
        0.038,
        0.963,
        "Where the model is applied",
        fontsize=10,
        fontweight="bold",
        color=INK,
        va="top",
    )

    # ── stage boxes ───────────────────────────────────────────────────────────
    ty, th = 0.50, 0.20
    stages = [
        (0.075, 0.135, "Discovery /\nPreclinical", "pre"),
        (0.235, 0.115, "Phase 1", "ph"),
        (0.375, 0.115, "Phase 2", "ph"),
        (0.515, 0.115, "Phase 3", "ph"),
        (0.660, 0.115, "FDA\nreview", "ph"),
        (0.850, 0.150, "Approved", "appr"),
    ]

    for cx, w, label, kind in stages:
        if kind == "appr":
            box(ax, cx, ty, w, th, label, fc=NAVY, ec=NAVY, tc=WHITE, fw="bold", fs=8.4)
        elif kind == "pre":
            box(ax, cx, ty, w, th, label, fc=WHITE, ec=NAVY, tc=INK, fs=7.8)
        else:
            box(ax, cx, ty, w, th, label, fc=GREY_FC, ec=GREY_EC, tc=MID, fs=7.8)

    cs = [s[0] for s in stages]
    ws = [s[1] for s in stages]
    for i in range(len(stages) - 1):
        arrow(ax, (cs[i] + ws[i] / 2, ty), (cs[i + 1] - ws[i + 1] / 2, ty), ms=8, lw=1.0)

    # ── amber "model applied here" callout (left-anchored, above Discovery) ────
    px = 0.075
    ax.text(
        0.0,
        0.775,
        "Model applied here",
        fontsize=8.2,
        color=AMBER_TX,
        fontweight="bold",
        ha="left",
        va="center",
    )
    ax.annotate(
        "",
        xy=(px, ty + th / 2 + 0.015),
        xytext=(px, 0.725),
        arrowprops=dict(arrowstyle="-|>", color=AMBER_EC, lw=1.7),
    )

    # ── italic caption below boxes (clear gap) ────────────────────────────────
    ax.text(
        (px + 0.85) / 2,
        ty - th / 2 - 0.13,
        "forecasts eventual FDA approval   ·   no trial outcomes used",
        fontsize=8.0,
        color=NAVY,
        ha="center",
        va="center",
        style="italic",
    )

    # ── navy timeline arrow ───────────────────────────────────────────────────
    fy = 0.13
    arrow(ax, (px, fy), (0.85, fy), color=NAVY, lw=1.4, ms=12)

    # ── footnote ──────────────────────────────────────────────────────────────
    ax.text(
        0.0,
        0.045,
        "available at scoring time:  molecule (SMILES) + indication (ICD-10)          "
        "not used:  trial readouts / endpoints",
        fontsize=7.3,
        color=MID,
        ha="left",
        va="center",
    )


def panel_dataset(ax):
    ax.text(0.0, 1.03, "b", fontsize=13, fontweight="bold", color=INK, va="top")
    ax.text(
        0.032,
        1.022,
        "Dataset construction",
        fontsize=10,
        fontweight="bold",
        color=INK,
        va="top",
    )

    def leg(x, fc, ec, label):
        ax.add_patch(Rectangle((x, 0.985), 0.022, 0.032, facecolor=fc, edgecolor=ec, lw=1.0))
        ax.text(x + 0.028, 1.001, label, fontsize=7.2, color=MID, va="center")

    leg(0.42, GREY_FC, GREY_EC, "third-party source")
    leg(0.64, WHITE, NAVY, "our step")
    leg(0.79, AMBER_FC, AMBER_EC, "Qwen LLM")

    sy, sw, sh = 0.45, 0.165, 0.15
    xs = [0.10, 0.295, 0.49, 0.685, 0.88]

    n1 = box(ax, xs[0], sy, sw, sh, "ClinicalTrials.gov\n/ AACT", fc=GREY_FC, ec=GREY_EC, tc=MID, fs=7.8)
    n2 = box(ax, xs[1], sy, sw, sh, "Drug–indication\npairs", fc=WHITE, ec=NAVY, fs=8.0)
    n3 = box(
        ax, xs[2], sy, sw, sh,
        "Qwen LLM\napproval-label\nextraction",
        fc=AMBER_FC, ec=AMBER_EC, tc=AMBER_TX, fw="bold", fs=7.6, lw=1.4
    )
    n4 = box(ax, xs[3], sy, sw, sh, "Require\nSMILES + ICD-10", fc=WHITE, ec=NAVY, fs=8.0)
    n5 = box(
        ax, xs[4], sy, sw, sh,
        "Feature-ready\npair table",
        fc=WHITE, ec=NAVY, fs=8.0
    )

    for a, b in [(n1, n2), (n2, n3), (n3, n4), (n4, n5)]:
        arrow(ax, anc(a, "R"), anc(b, "L"))

    uy, uh = 0.80, 0.135
    sfda = box(
        ax, xs[2], uy, 0.175, uh,
        "FDA approvals\n+ trial outcomes",
        fc=GREY_FC, ec=GREY_EC, tc=MID, fs=7.3
    )
    sstr = box(
        ax, xs[3], uy, 0.175, uh,
        "ChEMBL · DrugBank\nNLM ICD-10-CM",
        fc=GREY_FC, ec=GREY_EC, tc=MID, fs=7.3
    )

    # Feature-enrichment sources — DrugBank and ADMET-AI listed separately
    sfeat = box(
        ax, xs[4], uy, 0.19, uh,
        "Open Targets · Reactome\nDrugBank · ADMET-AI · MeSH",
        fc=GREY_FC, ec=GREY_EC, tc=MID, fs=7.0
    )

    arrow(ax, anc(sfda, "B"), anc(n3, "T"))
    arrow(ax, anc(sstr, "B"), anc(n4, "T"))
    arrow(ax, anc(sfeat, "B"), anc(n5, "T"))

    ty = 0.13
    term = box(
        ax,
        0.59,
        ty,
        0.80,
        0.135,
        f"Locked cohort   ·   {PAIRS} drug–indication pairs   ·   {DRUGS} drugs × {INDS} indications   ·   {POS} approved\n"
        f"temporal split:   train ≤ 2019    /    held-out test > 2019   (n = {NTEST})",
        fc=NAVY,
        ec=NAVY,
        tc=WHITE,
        fs=7.6,
        fw="bold",
    )
    arrow(ax, anc(n5, "B"), (xs[4], ty + 0.135 / 2))


def panel_model(ax):
    ax.text(0.0, 1.0, "c", fontsize=13, fontweight="bold", color=INK, va="top")
    ax.text(
        0.032,
        0.992,
        "Approval-forecast model",
        fontsize=10,
        fontweight="bold",
        color=INK,
        va="top",
    )

    # two stacked subtitle lines — no horizontal collision
    ax.text(
        0.0,
        0.915,
        "All model variants take only drug + disease as direct input.",
        fontsize=8.2,
        color=NAVY,
        fontweight="bold",
        va="center",
    )
    ax.text(
        0.0,
        0.865,
        "Full model: target, pathway and ADMET features are fetched / generated inside featurization "
        "— never supplied as separate inputs.",
        fontsize=7.4,
        color=MID,
        va="center",
    )

    # ── main pipeline row ─────────────────────────────────────────────────────
    my = 0.50
    i_mol = box(ax, 0.075, 0.575, 0.125, 0.115, "Drug\n(SMILES)", fc=WHITE, ec=NAVY, fs=7.8)
    i_dis = box(ax, 0.075, 0.425, 0.125, 0.115, "Disease\n(ICD-10)", fc=WHITE, ec=NAVY, fs=7.8)

    feat = box(
        ax,
        0.305,
        my,
        0.185,
        0.155,
        "Featurization\nbase: fingerprints\n+ ICD multi-hot\nfull: + enrichment",
        fc=WHITE,
        ec=NAVY,
        fs=7.2,
    )

    pca = box(ax, 0.510, my, 0.135, 0.155, "PCA-50 / block\n(50 + 50)", fc=WHITE, ec=NAVY, fs=7.6)
    xgb = box(ax, 0.660, my, 0.100, 0.155, "XGBoost", fc=WHITE, ec=NAVY, fs=8.0)
    cal = box(ax, 0.800, my, 0.135, 0.155, "Platt\ncalibration\n(5-fold OOF)", fc=WHITE, ec=NAVY, fs=7.4)
    out = box(ax, 0.935, my, 0.110, 0.155, "Calibrated\nP(approval)", fc=NAVY, ec=NAVY, tc=WHITE, fw="bold", fs=7.6)

    arrow(ax, anc(i_mol, "R"), (feat[0] - feat[2] / 2, my + 0.03))
    arrow(ax, anc(i_dis, "R"), (feat[0] - feat[2] / 2, my - 0.03))
    for a, b in [(feat, pca), (pca, xgb), (xgb, cal), (cal, out)]:
        arrow(ax, anc(a, "R"), anc(b, "L"))

    # ── full-model enrichment sources, feeding down into featurization ────────
    ax.text(
        0.305,
        0.775,
        "full-model enrichment — fetched / generated during featurization",
        fontsize=7.0,
        color=AMBER_TX,
        fontweight="bold",
        ha="center",
        va="center",
    )

    src_y, src_h = 0.685, 0.085
    s1 = box(ax, 0.190, src_y, 0.125, src_h, "DrugBank\n(targets)", fc=GREY_FC, ec=GREY_EC, tc=MID, fs=6.9)
    s2 = box(ax, 0.325, src_y, 0.135, src_h, "Open Targets /\nReactome (pathways)", fc=GREY_FC, ec=GREY_EC, tc=MID, fs=6.7)
    s3 = box(ax, 0.460, src_y, 0.125, src_h, "ADMET-AI\n(pred. ADMET)", fc=GREY_FC, ec=GREY_EC, tc=MID, fs=6.9)

    feat_top = feat[1] + feat[3] / 2
    arrow(ax, anc(s1, "B"), (0.270, feat_top))
    arrow(ax, anc(s2, "B"), (0.305, feat_top))
    arrow(ax, anc(s3, "B"), (0.340, feat_top))

    # ── individualized example ────────────────────────────────────────────────
    ax.plot([0.0, 1.0], [0.285, 0.285], color=GREY_EC, lw=0.6, zorder=0)
    ax.text(
        0.0,
        0.235,
        "Individualized output — same molecule, different indications:",
        fontsize=8.2,
        fontweight="bold",
        color=INK,
        va="center",
    )

    def exrow(y, fill, drug, ind, p, ok):
        ax.add_patch(
            Rectangle(
                (0.0, y - 0.018),
                0.024,
                0.036,
                facecolor=(NAVY if fill else WHITE),
                edgecolor=NAVY,
                lw=1.2,
            )
        )
        ax.text(0.04, y, drug, fontsize=8.0, color=INK, va="center")
        arrow(ax, (0.185, y), (0.225, y), color=MID, lw=1.0, ms=8)
        ax.text(0.235, y, ind, fontsize=8.0, color=INK, va="center")
        ax.text(0.99, y, p, fontsize=8.0, color=(NAVY if ok else CRIM), va="center", ha="right")

    exrow(0.130, True, "Cannabidiol", "Lennox–Gastaut syndrome", "p = 0.51   approved", True)
    exrow(0.040, False, "Cannabidiol", "schizophrenia", "p = 0.25   not approved", False)


def main() -> None:
    fig = plt.figure(figsize=(7.5, 9.8))
    fig.suptitle(
        "Figure 1  ·  Drug–indication approval forecast: task, dataset and model",
        y=0.99,
        fontsize=11.5,
        fontweight="bold",
        color=INK,
    )

    axT = fig.add_axes([0.02, 0.785, 0.96, 0.165])
    axA = fig.add_axes([0.02, 0.44, 0.96, 0.30])
    axB = fig.add_axes([0.02, 0.03, 0.96, 0.37])

    for ax in (axT, axA, axB):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    panel_timeline(axT)
    panel_dataset(axA)
    panel_model(axB)

    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"figure1.{ext}", dpi=300, bbox_inches="tight")

    print(f"wrote {OUT / 'figure1.pdf'}")
    print(f"wrote {OUT / 'figure1.png'}")
    print(f"wrote {OUT / 'figure1.svg'}")


if __name__ == "__main__":
    main()
