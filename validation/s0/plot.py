#!/usr/bin/env python3
"""S0 figure: reproduced vs manuscript-reported numbers.

(a) Every traced percentage / percentage-point number: reproduced (y) vs reported (x), identity line.
(b) Count of manuscript numbers by section and status (matched / mismatch / untraced).

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/s0/plot.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plot_style as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


def section(loc: str) -> str:
    for key, name in (("Fig 4", "Disease prioritization"), ("2.3", "Disease prioritization"),
                      ("Brier", "Calibration"), ("Introduction", "Literature"), ("Abstract", "Program prioritization"),
                      ("2.2", "Program prioritization"), ("Fig 3", "Program prioritization"),
                      ("2.1", "Cohort"), ("Methods", "Cohort")):
        if key in loc:
            return name
    return "Other"


def main() -> None:
    ps.setup()
    d = pd.read_csv(HERE / "manuscript_numbers.csv")
    d["section"] = d.location.fillna("").map(section)
    d.loc[d.claim_id.str.startswith("brier"), "section"] = "Calibration"
    d.loc[d.claim_id.str.match(r"(cohort|train|test|mature|audit)_"), "section"] = "Cohort"
    d.loc[d.status == "untraced", "section"] = "Literature / derived"

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [1.1, 1]})

    pct = d[(d.status != "untraced") & d.quantity.str.contains("%| pp", regex=True)]
    for st, col, mk in (("matched", ps.OK, "o"), ("mismatch", ps.BAD, "X")):
        s = pct[pct.status == st]
        if len(s):
            a.scatter(s.reported, s.reproduced, s=26, color=col, marker=mk, edgecolor="white", linewidth=0.8,
                      zorder=3, label=f"{st} (n={len(s)})")
    lim = [0, max(pct.reported.max(), pct.reproduced.max()) * 1.05]
    a.plot(lim, lim, color=ps.MUTED, lw=1, ls="--", zorder=1, label="identity")
    a.set_xlim(lim), a.set_ylim(lim)
    a.set_xlabel("Reported in manuscript (%, pp)")
    a.set_ylabel("Reproduced from code (%, pp)")
    a.set_title("(a) Rates, gaps and CIs", loc="left")
    a.grid(True, axis="both")
    a.legend(loc="upper left")

    order = ["Cohort", "Program prioritization", "Calibration", "Disease prioritization", "Literature / derived"]
    t = d.groupby(["section", "status"]).size().unstack(fill_value=0).reindex(order).fillna(0)
    for st in ("matched", "mismatch", "untraced"):
        if st not in t:
            t[st] = 0
    y = np.arange(len(t))[::-1]
    left = np.zeros(len(t))
    for st, col in (("matched", ps.OK), ("mismatch", ps.BAD), ("untraced", ps.GREY)):
        v = t[st].to_numpy()
        b.barh(y, v, left=left, color=col, height=0.6, edgecolor="white", linewidth=2, label=st)
        for yi, li, vi in zip(y, left, v):
            if vi:
                b.text(li + vi / 2, yi, str(int(vi)), ha="center", va="center", fontsize=8, color="white")
        left += v
    b.set_yticks(y, t.index)
    b.set_xlabel("Manuscript numbers")
    b.set_title("(b) Status by section", loc="left")
    b.grid(True, axis="x"), b.grid(False, axis="y")
    b.legend(loc="lower right")

    n = d.status.value_counts()
    ps.pk.finish(fig, "S0 — Manuscript numbers reproduced from the archived code and data",
                 f"{n.get('matched', 0)} matched, {n.get('mismatch', 0)} mismatched, {n.get('untraced', 0)} untraced "
                 "(literature or arithmetic). Match = reproduced value rounded to the manuscript's precision equals the "
                 "reported value. (a) shows only %/pp-scale numbers; counts, AUROC, Brier and p-value checks are in (b) "
                 "and manuscript_numbers.csv.")
    ps.save(fig, HERE / "figures", "reproduction")


if __name__ == "__main__":
    main()
