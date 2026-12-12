#!/usr/bin/env python3
"""Figure S1: Brier scores, mature 2020-2021 cohort, redrawn with the B = 1,000 statistics.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/extract/figS1_brier.py [OUT_DIR]

Same drawing code as Fig 3B (`paper_figures/fig3_program_prioritization/plot.py:fig3b`), unchanged. Only its data
directory is pointed at OUT_DIR/_work/b1000/brier_comparison/, written here from extract/bootstrap_b1000.py's Brier
block (drug-cluster bootstrap B = 1,000, seed 0, the primary draws). Bracket p-values are floored at 2/1,001 with
plot.py's own `sig_p`, as Fig 3A does for its 1,000-resample p-values, so p = 0 is not drawn as p < 0.001.
Writes figS1_brier.{png,svg} to OUT_DIR/figures.
"""
from __future__ import annotations

import importlib.util
import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
PLOT = REPO / "paper_figures" / "fig3_program_prioritization" / "plot.py"


def main(out: Path) -> None:
    w = out / "_work" / "b1000"
    lv = pd.read_csv(w / "brier_levels.csv")
    cp = pd.read_csv(w / "brier_comparisons.csv")
    spec = importlib.util.spec_from_file_location("fig3plot", PLOT)
    plot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot)

    d = w / "plot_input" / "brier_comparison"
    d.mkdir(parents=True, exist_ok=True)
    lv.assign(window="2020-2021", cohort="all").to_csv(d / "results.csv", index=False)
    cp.assign(window="2020-2021", cohort="all", p=cp["p"].map(plot.sig_p)).to_csv(d / "comparisons.csv", index=False)
    plot.ANALYSIS = d.parent  # panel_brier reads ANALYSIS / "brier_comparison" / {results,comparisons}.csv

    log: list = []
    fig = plot.fig3b(log)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(figs / f"figS1_brier.{ext}", dpi=300 if ext == "png" else None)  # fixed margins, as plot.py
    plt.close(fig)
    for row in log:
        print("  bracket", row)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
