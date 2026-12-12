#!/usr/bin/env python3
"""Figure S2: reliability of the full model before and after Platt scaling, with a prediction-frequency histogram.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/extract/figS2_calibration.py [OUT_DIR]

Nothing is retrained or refit. Inputs and method are those of validation E2:
- scores: `validation/e2/predictions/scores_test.parquet`. `full` is the released full model's raw XGBoost
  probability; `full_prob` is the same score after the Platt calibrator fit on 5-fold out-of-fold training
  predictions (`repro/src/calibration.py`), as used for every Brier/ECE number in E2;
- cohort: the mature test cohort (programs starting 2020-2021; 1,486 programs, 798 drugs, 210 approved);
- reliability points: `harness.reliability` (10 equal-frequency bins), identical to `validation/e2/results/reliability.csv`;
- Brier, calibration slope, ECE and mean prediction with 95% drug-cluster bootstrap CIs: `harness.calibration`
  (B = 1,000, seed 0; the draws of the primary analysis), plus the paired Brier difference calibrated - raw.

Writes figS2_calibration.{png,svg} to OUT_DIR/figures. The bins and metrics go to OUT_DIR/_work/extract (internal;
build.py checks them against the B = 1,000 calibration block and exports only the prose numbers).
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
sys.path.insert(0, str(REPO / "validation"))
sys.path.insert(0, str(REPO / "analysis"))
import harness as H  # noqa: E402
import plotkit as pk  # noqa: E402

SCORES = REPO / "validation/e2/predictions/scores_test.parquet"
E2_RELIABILITY = REPO / "validation/e2/results/reliability.csv"
E2_CALIBRATION = REPO / "validation/e2/results/calibration.csv"
EXPECT = (1486, 798, 210)
COLS = {"full": "Raw model score", "full_prob": "Platt-calibrated"}


def main(out: Path) -> None:
    t = pd.read_parquet(SCORES)
    t = t[t["start_year"].between(2020, 2021)].reset_index(drop=True)
    assert (len(t), t["drug"].nunique(), int(t["label"].sum())) == EXPECT, "mature cohort mismatch"

    rel = pd.concat([H.reliability(t, c) for c in COLS], ignore_index=True)
    lev, diff = H.calibration(t, list(COLS), ref="full", B=1000, seed=0)
    lev["stage"] = lev["method"].map({"full": "before (raw)", "full_prob": "after (Platt)"})
    diff["comparison"] = "Platt-calibrated - raw"

    # The calibrated rows must equal E2 exactly (same scores, bins and bootstrap).
    # E2 names the calibrated full model 'full'
    e2r = pd.read_csv(E2_RELIABILITY).query("method == 'full'").reset_index(drop=True)
    mine = rel.query("method == 'full_prob'").reset_index(drop=True)
    assert np.allclose(mine[["mean_pred", "observed", "n"]], e2r[["mean_pred", "observed", "n"]]), "reliability != E2"
    e2c = pd.read_csv(E2_CALIBRATION).query("method == 'full'").set_index("metric")["estimate"]
    got = lev.query("method == 'full_prob'").set_index("metric")["estimate"]
    for m in ("brier", "slope", "ece"):
        assert np.isclose(got[m], e2c[m]), f"{m} != E2"

    tables = out / "_work" / "extract"
    tables.mkdir(parents=True, exist_ok=True)
    rel.assign(stage=rel["method"].map(COLS)).to_csv(tables / "figS2_reliability_bins.csv", index=False)
    lev.to_csv(tables / "figS2_calibration_metrics.csv", index=False)
    diff.to_csv(tables / "figS2_brier_difference.csv", index=False)

    # ---- figure
    pk.style()
    est = lev.set_index(["method", "metric"])["estimate"]
    y = t["label"].to_numpy(int)
    xmax = 1.0
    fig = plt.figure(figsize=(5.2, 6.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1.1], hspace=0.08)
    ax, axh = fig.add_subplot(gs[0]), fig.add_subplot(gs[1], sharex=None)
    ax.plot([0, xmax], [0, xmax], ls="--", color=pk.MUTED, lw=1, label="Perfect calibration")
    styles = {"full": dict(color=pk.GREY, lw=1.4, ms=4.5), "full_prob": dict(color=pk.BLUE, lw=2, ms=5.5)}
    for c, name in COLS.items():
        r = rel[rel["method"] == c]
        ax.plot(r["mean_pred"], r["observed"], "o-", **styles[c],
                label=f"{name} (Brier {est[(c, 'brier')]:.3f}; ECE {est[(c, 'ece')]:.3f})")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, xmax)
    ax.set_ylabel("Observed approval rate")
    ax.tick_params(labelbottom=False)
    ax.grid(axis="both")
    ax.legend(loc="upper left")
    ax.set_title(f"Programs starting 2020–2021 (n = {len(t):,}; {y.mean():.1%} approved)", loc="left")

    bins = np.linspace(0, xmax, 31)
    for c, name in COLS.items():
        axh.hist(t[c], bins=bins, histtype="step" if c == "full" else "stepfilled",
                 color=styles[c]["color"], alpha=1 if c == "full" else 0.55, lw=1.2, label=name)
    axh.set_xlim(0, xmax)
    axh.set_xlabel("Model score / calibrated probability")
    axh.set_ylabel("Programs")
    axh.legend(loc="upper right", title="Prediction frequency", title_fontsize=8)
    fig.text(0.02, 0.0, "Points: 10 equal-frequency bins of each score. Brier and ECE are point estimates; "
             "95% CIs are in the CSVs.", fontsize=7.5, color=pk.MUTED, ha="left", va="top")
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(figs / f"figS2_calibration.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"figS2: n={len(t)}, Brier raw {est[('full', 'brier')]:.4f} -> Platt {est[('full_prob', 'brier')]:.4f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
