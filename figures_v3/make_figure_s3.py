#!/usr/bin/env python3
"""Figure S3 — score distributions of the five-group model, all / seen / unseen test drugs.

A standalone copy of `build_figure_s3()` from ../make_supplementary.py (which lives outside this
repo and reads runs_final/), reading the staged re-baselined runs instead. Plot styling is kept
identical so the regenerated figure is directly comparable.

    DSM_RUNS=runs_repro uv run python figures_v3/make_figure_s3.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from dsm.datasets import materialize            # noqa: E402
from dsm.experiments import DATASETS             # noqa: E402
from dsm.stratify import seen_lookup             # noqa: E402

RUNS = REPO / os.environ.get("DSM_RUNS", "runs")
FULL_MODEL = "abl_mdtpa"                          # headline five-group model
OUT = Path(__file__).parent / "figure_s3_score_distributions.png"


def main() -> None:
    df = pd.read_parquet(RUNS / FULL_MODEL / "predictions.parquet")
    df["label"] = df["label"].astype(int)
    lookup = seen_lookup(pd.read_parquet(materialize(DATASETS["ours_di"])), "dsm")
    df["seen"] = df["example_id"].astype(str).map(lookup).fillna(True).astype(bool)
    n_seen, n_unseen = int(df["seen"].sum()), int((~df["seen"]).sum())
    print(f"{RUNS.name}/{FULL_MODEL}: seen {n_seen} / unseen {n_unseen} (expected 2270 / 367)")

    panels = [("all test drugs", df),
              (f"seen drugs (n={n_seen})", df[df["seen"]]),
              (f"unseen drugs (n={n_unseen})", df[~df["seen"]])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    bins = np.linspace(0, 1, 26)
    for ax, (title, d) in zip(axes, panels):
        appr = d.loc[d["label"] == 1, "y_proba"]
        fail = d.loc[d["label"] == 0, "y_proba"]
        ax.hist(fail, bins=bins, density=True, alpha=0.55, color="#bb5566",
                label=f"unapproved (n={len(fail)})")
        ax.hist(appr, bins=bins, density=True, alpha=0.55, color="#004488",
                label=f"approved (n={len(appr)})")
        ax.set_title(title)
        ax.set_xlabel("predicted probability")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("density")
    fig.suptitle("Score distributions: five-group model (full)")
    fig.tight_layout()
    fig.savefig(OUT, dpi=200)
    plt.close(fig)
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
