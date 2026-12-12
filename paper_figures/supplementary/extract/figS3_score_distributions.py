#!/usr/bin/env python3
"""Figure S3: full-model score distributions for approved and unapproved test programs, by drug-ID history.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/extract/figS3_score_distributions.py [OUT_DIR]

Replaces figures_v3/make_figure_s3.py for the supplement (same data and panels, the shared paper style). Nothing is
refit. Inputs:
- scores: `full` in `validation/e2/predictions/scores_test.parquet`, the released full model's raw (uncalibrated)
  score; checked equal to `runs_repro/abl_mdtpa/predictions.parquet`, the input of the original script;
- seen/unseen: `seen_drug` in `validation/e4/results/program_strata.csv`, i.e. the program's drug ID appears in a
  training-period program (the E4 "Drug ID" subgroups; 2,270 seen / 367 unseen programs).

Writes figS3_score_distributions.{png,svg} to OUT_DIR/figures and figS3_score_distributions_counts.csv to
OUT_DIR/_work/extract (internal; its numbers are exported in the prose-numbers file).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "analysis"))
import plotkit as pk  # noqa: E402

SCORES = REPO / "validation/e2/predictions/scores_test.parquet"
STRATA = REPO / "validation/e4/results/program_strata.csv"
STAGED = REPO / "runs_repro/abl_mdtpa/predictions.parquet"
EXPECT = {"all": 2637, "seen": 2270, "unseen": 367}


def main(out: Path) -> None:
    t = pd.read_parquet(SCORES)[["candidate_id", "drug", "label", "full"]]
    t = t.merge(pd.read_csv(STRATA)[["candidate_id", "seen_drug"]], on="candidate_id", how="left",
                validate="one_to_one")
    assert t["seen_drug"].notna().all()
    staged = pd.read_parquet(STAGED)["y_proba"].to_numpy()
    assert len(staged) == len(t) and np.allclose(np.sort(staged), np.sort(t["full"])), "scores != staged full model"

    panels = {"all": ("All test programs", t),
              "seen": ("Programs of seen drugs", t[t["seen_drug"]]),
              "unseen": ("Programs of unseen drugs", t[~t["seen_drug"]])}
    assert {k: len(d) for k, (_, d) in panels.items()} == EXPECT

    pk.style()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharex=True, sharey=True)
    bins = np.linspace(0, 1, 26)
    rows = []
    for ax, (key, (title, d)) in zip(axes, panels.items()):
        appr, fail = d.loc[d["label"] == 1, "full"], d.loc[d["label"] == 0, "full"]
        ax.hist(fail, bins=bins, density=True, histtype="stepfilled", color=pk.GREY, alpha=0.55,
                label=f"Not approved (n = {len(fail):,})")
        ax.hist(appr, bins=bins, density=True, histtype="stepfilled", color=pk.BLUE, alpha=0.55,
                label=f"Approved (n = {len(appr):,})")
        ax.set_title(f"{title} (n = {len(d):,})", loc="left")
        ax.set_xlabel("Model score")
        ax.set_xlim(0, 1)
        ax.legend(loc="upper right")
        rows.append({"panel": key, "title": title, "n_programs": len(d), "n_drugs": d["drug"].nunique(),
                     "n_approved": len(appr), "n_unapproved": len(fail),
                     "median_score_approved": float(appr.median()), "median_score_unapproved": float(fail.median())})
    axes[0].set_ylabel("Density")
    fig.text(0.01, -0.04, "Raw (uncalibrated) score of the full model on programs starting 2020 or later. Seen drugs: "
             "the drug ID appears in a training-period program (start ≤ 2019).", fontsize=7.5, color=pk.MUTED,
             ha="left", va="top")
    fig.tight_layout()
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(figs / f"figS3_score_distributions.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    (out / "_work" / "extract").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "_work" / "extract" / "figS3_score_distributions_counts.csv", index=False)
    print("figS3:", ", ".join(f"{r['panel']} {r['n_programs']}" for r in rows))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
