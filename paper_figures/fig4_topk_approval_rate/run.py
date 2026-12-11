#!/usr/bin/env python3
"""FDA approval rate among the top k diseases selected per drug, by method (drug-disjoint CV, 512 drugs).

Cohort and scores are exactly those of the "CV, drug held out" setting in
analysis/failures_before_approval/run.py (cv_held_out): txgnn_cv folds, design "drug" (10 folds x 5 repeats), pairs
covered by TxGNN, conflicting-label pairs dropped, drugs with >=1 approved and >=1 failed candidate (512 drugs, 5,013
pairs). Candidate sets are identical across methods.

For each drug, method and repeat: select the top min(k, n_candidates) diseases by score and count approvals. Ties are
resolved by the exact expectation over tie orders (each tied group contributes its mean label per selected slot), so
row order never matters. Random = constant score = min(k, n) * n_approved / n. Per-drug expected hits are averaged over
the 5 repeats. Rate(k) = sum of hits / sum of picks over all 512 drugs (pooled over selected pairs).

CIs: 1,000-resample drug-level bootstrap (analysis/common.bootstrap_draws), one resample for every method, so the
differences and relative gains vs TxGNN are paired; differences carry a two-sided bootstrap p.

    uv run python paper_figures/fig4_topk_approval_rate/run.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from common import bootstrap_draws, ci_from_draws, p_from_draws  # noqa: E402

_spec = importlib.util.spec_from_file_location("fba", ROOT / "analysis" / "failures_before_approval" / "run.py")
fba = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fba)

FULL, MD, TX, BR = fba.FULL, fba.MD, fba.TX, fba.BR
RANDOM = "random"
METHODS = [MD, FULL, TX, BR, RANDOM]
MODELS = [MD, FULL]
REFS = [TX, BR]
K_MAX = 20
EXPECT = {"drugs": 512, "pairs": 5013, "rel_md_tx_k1": 0.131}


def load() -> pd.DataFrame:
    """Out-of-fold rows of the CV drug-held-out setting, built as in failures_before_approval.cv_held_out."""
    oof = pd.read_parquet(fba.TXCV / "oof_full.parquet")
    oof = oof[(oof["design"] == "drug") & oof["covered"].astype(bool) & oof["txgnn_weak"].notna()]
    pairs = pd.read_parquet(fba.TXCV / "cache" / "pairs.parquet",
                            columns=["drugbank_id", "key", "conflict"] + [f"fold_drug_r{r}" for r in range(5)])
    oof = oof.merge(pairs, on=["drugbank_id", "key"], how="left", validate="many_to_one")
    oof = oof[~oof["conflict"].astype(bool)].reset_index(drop=True)
    oof[BR] = fba.cv_base_rate(oof)
    full = pd.read_parquet(fba.HERE / "cv_full_scores.parquet")
    oof = oof.merge(full, on=["drugbank_id", "key", "repeat"], how="left", validate="one_to_one")
    assert oof["full"].notna().all(), "run analysis/failures_before_approval/cv_full.py first"
    oof = oof.rename(columns={"drugbank_id": "drug", "full": FULL, "ours": MD, "txgnn_weak": TX})
    g = oof.groupby(["repeat", "drug"])["label"]
    oof = oof[g.transform("max").eq(1) & g.transform("min").eq(0)].reset_index(drop=True)
    assert oof[[FULL, MD, TX, BR]].notna().all().all()
    return oof


def expected_hits(score: np.ndarray, y: np.ndarray, k_max: int) -> np.ndarray:
    """Expected cumulative approvals among the top k (k = 1..k_max, capped at len(y)); ties at random."""
    order = np.argsort(-score, kind="stable")
    s, yy = score[order], y[order].astype(float)
    _, grp = np.unique(-s, return_inverse=True)
    grp_mean = np.bincount(grp, yy) / np.bincount(grp)
    cum = np.cumsum(grp_mean[grp])
    return cum[np.minimum(np.arange(1, k_max + 1), len(y)) - 1]


def check_hits() -> None:
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(2, 15))
        y = rng.integers(0, 2, n)
        ks = np.minimum(np.arange(1, K_MAX + 1), n)
        assert np.allclose(expected_hits(np.zeros(n), y, K_MAX), ks * y.mean()), "constant score must equal random"
        s = rng.integers(0, 3, n).astype(float)  # heavy ties
        perm = rng.permutation(n)
        assert np.allclose(expected_hits(s, y, K_MAX), expected_hits(s[perm], y[perm], K_MAX)), "order-invariant"
        assert np.isclose(expected_hits(y.astype(float), y, K_MAX)[0], float(y.max())), "perfect top-1"


def per_drug(oof: pd.DataFrame) -> pd.DataFrame:
    """One row per drug: n_cand, picks_k, and hits_<method>_k averaged over repeats."""
    rows = []
    for (r, drug), g in oof.groupby(["repeat", "drug"], sort=True):
        y = g["label"].to_numpy().astype(int)
        n = len(y)
        ks = np.minimum(np.arange(1, K_MAX + 1), n)
        row = {"repeat": r, "drug": drug, "n_cand": n}
        for k in range(1, K_MAX + 1):
            row[f"picks_{k}"] = ks[k - 1]
            row[f"{RANDOM}_{k}"] = ks[k - 1] * y.mean()
        for m in [MD, FULL, TX, BR]:
            h = expected_hits(g[m].to_numpy(), y, K_MAX)
            for k in range(1, K_MAX + 1):
                row[f"{m}_{k}"] = h[k - 1]
        rows.append(row)
    p = pd.DataFrame(rows)
    n = p.groupby("repeat").size()
    assert (n == EXPECT["drugs"]).all(), n.to_dict()
    assert p.groupby("drug")["n_cand"].nunique().eq(1).all(), "candidate sets must not vary across repeats"
    return p.drop(columns="repeat").groupby("drug", as_index=False).mean()


def stat_fn(st: pd.DataFrame) -> dict:
    out = {}
    for k in range(1, K_MAX + 1):
        picks = st[f"picks_{k}"].to_numpy().sum()
        rate = {m: st[f"{m}_{k}"].to_numpy().sum() / picks for m in METHODS}
        for m, v in rate.items():
            out[f"{k}|rate|{m}"] = v
        for a in MODELS:
            for b in REFS + [RANDOM]:
                out[f"{k}|diff|{a} - {b}"] = rate[a] - rate[b]
                out[f"{k}|rel|{a} vs {b}"] = rate[a] / rate[b] - 1
        out[f"{k}|diff|{FULL} - {MD}"] = rate[FULL] - rate[MD]
        out[f"{k}|diff|{TX} - {BR}"] = rate[TX] - rate[BR]
    return out


def main() -> None:
    check_hits()
    oof = load()
    assert oof.groupby("repeat").size().eq(EXPECT["pairs"]).all()
    st = per_drug(oof)
    assert len(st) == EXPECT["drugs"]
    print(f"{len(st)} drugs, {int(st['n_cand'].sum())} pairs, max list {int(st['n_cand'].max())}")

    # every method selects everything at k = max list length -> overall approval rate
    n_max = int(st["n_cand"].max())
    for m in [MD, FULL, TX, BR]:
        tot = 0.0
        for r, g in oof.groupby("repeat"):
            tot += sum(expected_hits(d[m].to_numpy(), d["label"].to_numpy(), n_max)[-1] for _, d in g.groupby("drug"))
        assert np.isclose(tot / oof["repeat"].nunique(), oof[oof["repeat"] == 0]["label"].sum()), m

    draws = bootstrap_draws(st, stat_fn)
    pt, ci, pv = stat_fn(st), ci_from_draws(draws), p_from_draws(draws)
    recs = []
    for key, v in pt.items():
        k, kind, sel = key.split("|")
        recs.append({"k": int(k), "kind": kind, "selector": sel, "estimate": v, "lo": ci[key][0], "hi": ci[key][1],
                     "p": pv[key] if kind != "rate" else np.nan})
    res = pd.DataFrame(recs)
    counts = pd.DataFrame({"k": range(1, K_MAX + 1),
                           "picks": [int(st[f"picks_{k}"].sum()) for k in range(1, K_MAX + 1)],
                           "drugs_with_k_candidates": [int((st["n_cand"] >= k).sum()) for k in range(1, K_MAX + 1)]})
    rates = res[res["kind"] == "rate"].drop(columns=["kind", "p"]).merge(counts, on="k")
    comps = res[res["kind"] != "rate"]

    # k = 1 must reproduce failures_before_approval top-1 (CV, drug held out, all drugs)
    ref = pd.read_csv(fba.HERE / "results.csv")
    ref = ref[(ref["setting"] == fba.CV_SETTING) & (ref["stratum"] == "all") & (ref["metric"] == "top1")]
    for m in METHODS:
        want = ref.loc[ref["selector"] == m, "estimate"].item()
        got = pt[f"1|rate|{m}"]
        assert np.isclose(got, want), (m, got, want)
    rel = pt[f"1|rel|{MD} vs {TX}"]
    assert round(rel, 3) == EXPECT["rel_md_tx_k1"], rel

    rates.to_csv(HERE / "results.csv", index=False)
    comps.to_csv(HERE / "comparisons.csv", index=False)

    pd.set_option("display.width", 200)
    w = rates.pivot(index="k", columns="selector", values="estimate")[METHODS] * 100
    print("\nApproval rate among selected pairs (%)\n" + w.join(counts.set_index("k")).to_string(
        float_format=lambda x: f"{x:.1f}"))
    c = comps[comps["selector"].isin([f"{MD} vs {TX}", f"{FULL} vs {TX}", f"{MD} - {TX}", f"{FULL} - {TX}"])
              & (comps["k"] <= 10)]
    print("\n" + c.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))


if __name__ == "__main__":
    main()
