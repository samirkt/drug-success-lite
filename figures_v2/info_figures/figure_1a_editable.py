
"""
Replicate Figure 1A ("The core decision problem") with editable data.

Edit only the CONFIG block to swap:
- drug/molecule name
- optional molecule image
- diseases
- outcomes and colors/icons

Outputs:
- figure_1a_core_decision.png
- figure_1a_core_decision.pdf

Dependencies:
    pip install matplotlib pillow
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
)
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Affine2D
from PIL import Image


# ============================================================
# CONFIG — edit this block
# ============================================================

DRUG_NAME = "Semaglutide"

# Optional transparent PNG/JPG of the molecule or drug.
# Set to None to use the built-in pill + schematic molecule illustration.
MOLECULE_IMAGE: Optional[str] = None
# Example:
# MOLECULE_IMAGE = "my_molecule.png"

TITLE = "A  The core decision problem"
CENTER_HEADING = "Disease-specific\ndevelopment programs"
RIGHT_HEADING = "Possible outcomes"
BOTTOM_QUESTION = "Which drug–disease branch should receive funding?"

@dataclass
class DiseaseProgram:
    disease: str
    icon: str          # simple character or short label
    icon_color: str
    icon_bg: str
    outcome: str
    outcome_kind: str  # "approved", "failed", or "neutral"


PROGRAMS = [
    DiseaseProgram(
        disease="Type 2 diabetes",
        icon="💧",
        icon_color="#4F78C4",
        icon_bg="#EEF4FF",
        outcome="Approved",
        outcome_kind="approved",
    ),
    DiseaseProgram(
        disease="Alzheimer's disease",
        icon="🧠",
        icon_color="#7A4B9E",
        icon_bg="#F4EDF9",
        outcome="Not approved /\ndiscontinued",
        outcome_kind="failed",
    ),
    DiseaseProgram(
        disease="Obesity",
        icon="⚖",
        icon_color="#2C8F8A",
        icon_bg="#EAF7F5",
        outcome="Not pursued\nclinically",
        outcome_kind="neutral",
    ),
]

OUTPUT_BASENAME = "figure_1a_core_decision"


# ============================================================
# STYLE
# ============================================================

NAVY = "#102A67"
TEXT = "#111111"
MID_GRAY = "#666666"
LINE_GRAY = "#666666"
LIGHT_BORDER = "#D7D7D7"
APPROVED_GREEN = "#1D8E3E"
APPROVED_BG = "#EEF8E9"
FAILED_RED = "#C50000"
FAILED_BG = "#FDECEC"
NEUTRAL_GRAY = "#6A6A6A"
NEUTRAL_BG = "#F2F2F2"


# ============================================================
# DRAWING HELPERS
# ============================================================

def rounded_box(ax, x, y, w, h, *, face, edge, lw=1.6, radius=0.025):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
    )
    ax.add_patch(box)
    return box


def draw_builtin_drug(ax):
    """Stylized pill + schematic molecule when no image is supplied."""
    # Pill
    pill = FancyBboxPatch(
        (0.055, 0.42), 0.075, 0.045,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor="#2E5BAA",
        edgecolor=NAVY,
        linewidth=1.4,
    )
    # FancyBboxPatch has no `angle` kwarg; rotate about the pill's center via a transform.
    pill.set_transform(
        Affine2D().rotate_deg_around(0.0925, 0.4425, 25) + ax.transData
    )
    ax.add_patch(pill)
    ax.plot([0.073, 0.083], [0.452, 0.462], color="white", lw=2.0, solid_capstyle="round")

    # Schematic molecule
    xs = [0.145, 0.175, 0.205, 0.235, 0.265]
    ys = [0.49, 0.53, 0.49, 0.535, 0.50]
    ax.plot(xs, ys, color=NAVY, lw=1.5)
    ax.plot([0.175, 0.175], [0.53, 0.58], color=NAVY, lw=1.3)
    ax.plot([0.205, 0.205], [0.49, 0.44], color=NAVY, lw=1.3)
    ax.plot([0.235, 0.255], [0.535, 0.565], color=NAVY, lw=1.3)
    ax.text(0.168, 0.59, "HN", fontsize=9, color=NAVY, ha="center")
    ax.text(0.205, 0.425, "N", fontsize=9, color=NAVY, ha="center")
    ax.text(0.255, 0.575, "O", fontsize=9, color=NAVY, ha="center")

    # Two aromatic-style rings
    for cx, cy in [(0.218, 0.61), (0.26, 0.61)]:
        theta = [0, 60, 120, 180, 240, 300, 360]
        import math
        rx, ry = 0.026, 0.038
        pts = [(cx + rx * math.cos(math.radians(t)),
                cy + ry * math.sin(math.radians(t))) for t in theta]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=NAVY, lw=1.2)


def draw_drug_art(ax, image_path: Optional[str]):
    if image_path:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Molecule image not found: {path}")
        img = Image.open(path).convert("RGBA")
        ax.imshow(img, extent=(0.045, 0.29, 0.40, 0.72), aspect="auto")
    else:
        draw_builtin_drug(ax)


def branch_path(ax, start, bend, end):
    verts = [start, bend, end]
    codes = [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3]
    path = MplPath(verts, codes)
    patch = PathPatch(path, fill=False, edgecolor=LINE_GRAY, linewidth=2.2)
    ax.add_patch(patch)
    ax.add_patch(
        FancyArrowPatch(
            (end[0] - 0.012, end[1]),
            end,
            arrowstyle="-|>",
            mutation_scale=18,
            color=LINE_GRAY,
            linewidth=1.7,
        )
    )


def disease_icon(ax, x, y, row: DiseaseProgram):
    ax.add_patch(Circle((x, y), 0.036, facecolor=row.icon_bg,
                        edgecolor=row.icon_color, linewidth=1.1))
    ax.text(x, y - 0.001, row.icon, fontsize=19,
            ha="center", va="center", color=row.icon_color)


def outcome_badge(ax, x, y, row: DiseaseProgram):
    if row.outcome_kind == "approved":
        face, edge, fg, symbol = APPROVED_BG, "#76AF59", APPROVED_GREEN, "✓"
    elif row.outcome_kind == "failed":
        face, edge, fg, symbol = FAILED_BG, "#DF6A6A", FAILED_RED, "×"
    else:
        face, edge, fg, symbol = NEUTRAL_BG, "#AAAAAA", NEUTRAL_GRAY, "−"

    rounded_box(ax, x, y - 0.038, 0.18, 0.076, face=face, edge=edge, lw=1.2)
    ax.add_patch(Circle((x + 0.028, y), 0.022, facecolor=fg, edgecolor="none"))
    ax.text(x + 0.028, y - 0.001, symbol, color="white",
            fontsize=20, fontweight="bold", ha="center", va="center")
    ax.text(x + 0.058, y, row.outcome, color=fg,
            fontsize=11.5, fontweight="bold", ha="left", va="center")


# ============================================================
# FIGURE
# ============================================================

def main():
    fig, ax = plt.subplots(figsize=(14.1, 5.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Outer panel
    rounded_box(ax, 0.006, 0.018, 0.988, 0.964,
                face="white", edge=LIGHT_BORDER, lw=1.0, radius=0.012)

    # Title and headings
    ax.text(0.018, 0.936, TITLE, fontsize=17, fontweight="bold",
            ha="left", va="center", color=TEXT)
    ax.text(0.505, 0.91, CENTER_HEADING, fontsize=15,
            fontweight="bold", ha="center", va="center", color=NAVY)
    ax.text(0.868, 0.91, RIGHT_HEADING, fontsize=15,
            fontweight="bold", ha="center", va="center", color=NAVY)

    # Drug art + name
    draw_drug_art(ax, MOLECULE_IMAGE)
    ax.text(0.15, 0.30, DRUG_NAME, fontsize=19, fontweight="bold",
            ha="center", va="center", color=NAVY)

    # Branch trunk
    trunk_x0, trunk_y = 0.24, 0.51
    split_x = 0.325
    ax.plot([trunk_x0, split_x], [trunk_y, trunk_y],
            color=LINE_GRAY, linewidth=2.3)

    # Rows
    ys = [0.74, 0.51, 0.28]
    bends = [(0.37, 0.74), (0.37, 0.51), (0.37, 0.28)]
    for row, y, bend in zip(PROGRAMS, ys, bends):
        branch_path(ax, (split_x, trunk_y), bend, (0.445, y))
        disease_icon(ax, 0.485, y, row)
        ax.text(0.525, y, row.disease, fontsize=14.5,
                fontweight="bold", ha="left", va="center", color=TEXT)

        # Dotted connector to outcome
        ax.plot([0.68, 0.785], [y, y],
                color="#7A7A7A", linewidth=1.4, linestyle=(0, (2, 3)))
        ax.add_patch(FancyArrowPatch(
            (0.77, y), (0.792, y),
            arrowstyle="-|>", mutation_scale=16,
            linewidth=1.2, color="#7A7A7A",
        ))
        outcome_badge(ax, 0.80, y, row)

    # Bottom question
    ax.text(
        0.53, 0.075,
        BOTTOM_QUESTION,
        fontsize=17,
        fontweight="bold",
        ha="center",
        va="center",
        color=NAVY,
    )

    plt.tight_layout(pad=0.2)
    fig.savefig(f"{OUTPUT_BASENAME}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{OUTPUT_BASENAME}.pdf", bbox_inches="tight")
    print(f"Wrote {OUTPUT_BASENAME}.png and {OUTPUT_BASENAME}.pdf")
    # Only open an interactive window when explicitly requested, so the
    # generator runs to completion when invoked headlessly.
    if os.environ.get("FIGURE_SHOW"):
        plt.show()


if __name__ == "__main__":
    main()
