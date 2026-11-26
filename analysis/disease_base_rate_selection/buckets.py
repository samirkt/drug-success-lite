#!/usr/bin/env python3
"""run.py split by disease history: n_match = training programs with the same 3-character ICD set (the base-rate key).

Each drug's candidates are restricted to the bucket; drugs still mixed-outcome are scored (tie-averaged top-1).
CV: buckets use each fold's own training rows; per-drug hits are averaged over the repeats where the drug is
eligible in that bucket. Interaction = (full - base rate) in sparse minus in common, drugs resampled jointly.

    uv run python analysis/disease_base_rate_selection/buckets.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import run as R
from common import cluster_bootstrap

BUCKETS = {"all": (0, np.inf), "unseen (0)": (0, 0), "rare (1-4)": (1, 4), "sparse (0-4)": (0, 4),
           "uncommon (5-19)": (5, 19), "common (20+)": (20, np.inf)}
SENS = {"sparse (0-2)": (0, 2), "sparse (0-9)": (0, 9), "common (10+)": (10, np.inf), "common (50+)": (50, np.inf)}
SPARSE, COMMON = "sparse (0-4)", "common (20+)"


def bucket_stats(scored: pd.DataFrame, lo: float, hi: float) -> pd.DataFrame:
    sub = scored[scored["n_match"].between(lo, hi)]
    if "repeat" not in sub:
        return R.per_drug_hits(sub, R.COLS)
    per = [R.per_drug_hits(g, R.COLS) for _, g in sub.groupby("repeat")]
    return pd.concat(per).groupby("drug", as_index=False).mean()


def interaction(a: pd.DataFrame, b: pd.DataFrame, setting: str) -> list:
    """(ref - base rate) in bucket a minus in bucket b; a drug can sit in both, so resample the union of drugs."""
    m = a.merge(b, on="drug", how="outer", suffixes=("@a", "@b"))
    pairs = [(ref, R.br(mm)) for ref in R.MODELS.values() for mm in R.M_LEVELS]

    def fn(s):
        return {f"{r}-{c}": np.nanmean(s[f"{r}@a"] - s[f"{c}@a"]) - np.nanmean(s[f"{r}@b"] - s[f"{c}@b"])
                for r, c in pairs}

    pt, ci = fn(m), cluster_bootstrap(m, fn)
    return [{"setting": setting, "comparison": f"({k}) {SPARSE} minus {COMMON}", "estimate": v,
             "lo": ci[k][0], "hi": ci[k][1]} for k, v in pt.items()]


def main() -> None:
    _, t_scored = R.temporal()
    _, c_scored = R.cv()
    rows, sens, inter = [], [], []
    for setting, scored in (("temporal test", t_scored), ("cross-validation", c_scored)):
        st = {b: bucket_stats(scored, *r) for b, r in {**BUCKETS, **SENS}.items()}
        for b in BUCKETS:
            rows.append(R.summarise(st[b], setting).assign(bucket=b))
        for b in SENS:
            sens.append(R.summarise(st[b], setting).assign(bucket=b))
        if setting == "temporal test":
            ref = pd.read_csv(R.HERE / "results.csv").query("setting == @setting")["top1_hit_rate"].to_numpy()
            assert np.allclose(rows[0]["top1_hit_rate"].to_numpy(), ref), "'all' must reproduce results.csv"
        un = st["unseen (0)"]
        assert all(np.allclose(un[R.br(m)], un["random"]) for m in R.M_LEVELS), "unseen base rate must equal random"
        inter += interaction(st[SPARSE], st[COMMON], setting)

    res = pd.concat(rows)
    res.to_csv(R.HERE / "results_by_bucket.csv", index=False)
    pd.concat(sens).to_csv(R.HERE / "sensitivity_by_bucket.csv", index=False)
    pd.DataFrame(inter).to_csv(R.HERE / "interaction.csv", index=False)

    pd.set_option("display.width", 220)
    f = lambda x: f"{x:.3f}"  # noqa: E731
    cols = ["setting", "bucket", "selector", "n_drugs", "top1_hit_rate", "lo", "hi",
            "delta_full_minus", "delta_full_lo", "delta_full_hi", "delta_md_minus", "delta_md_lo", "delta_md_hi"]
    print(res[cols].to_string(index=False, float_format=f))
    print("\n" + pd.DataFrame(inter).to_string(index=False, float_format=f))
    s = pd.concat(sens)
    print("\n" + s[s["selector"].isin(["full model", "base rate (M=1)", "base rate (M=10)", "random"])][cols[:7] + cols[7:10]]
          .to_string(index=False, float_format=f))


if __name__ == "__main__":
    main()
