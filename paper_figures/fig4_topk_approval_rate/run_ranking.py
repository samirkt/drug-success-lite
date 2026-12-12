#!/usr/bin/env python3
"""Figure 4b data: overall within-drug ranking performance (ROC-AUC, MAP, MRR) on the Fig 4 cohort. No retraining.

Cohort and scores: run.load(), the same as Fig 4a. Drug-disjoint CV (txgnn_cv folds, design "drug", 10 folds x 5
repeats), 512 drugs and 5,013 drug-disease pairs per repeat. Every drug has >= 1 approved and >= 1 failed candidate.
Methods: full model, molecule + disease, TxGNN (weak mask) and the historical disease approval rate (M = 1).

Per drug and repeat, each metric is the exact expectation over random orderings of tied scores:
- ROC-AUC: share of (approved, failed) pairs ranked correctly, ties counting 1/2 (sklearn roc_auc_score).
- AP: average over approved candidates of precision at that candidate's rank. In a tied group of size g with a
  approvals, o candidates and P approvals above it, position j holds an approval with probability a/g and then has
  P + 1 + (j-1)(a-1)/(g-1) approvals at or above it in expectation; so the group adds
  sum_j (a/g) (P + 1 + (j-1)(a-1)/(g-1)) / (o + j), divided by the drug's total approvals.
- RR: 1 / rank of the first approval. Only the first group with an approval matters:
  E[1/(o + J)], P(J = j) = C(g-j, a-1) / C(g, a).
- Random ranking: the same formulas with every candidate in one tied group (AUC 0.5).
Per-drug values are averaged over the 5 repeats, then over the 512 drugs (MAP = mean AP, MRR = mean RR), as in run.py.

CIs: 1,000-resample drug-cluster bootstrap (analysis/common.bootstrap_draws), one resample for every method, so the
differences in ranking_comparisons.csv are paired and carry a two-sided bootstrap p (unadjusted).

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/fig4_topk_approval_rate/run_ranking.py
"""
from __future__ import annotations

import importlib.util
import itertools
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from common import bootstrap_draws, ci_from_draws, p_from_draws  # noqa: E402

_spec = importlib.util.spec_from_file_location("fig4_run", HERE / "run.py")
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)

FULL, MD, TX, BR, RANDOM = run.FULL, run.MD, run.TX, run.BR, run.RANDOM
SCORED = [FULL, MD, TX, BR]
METHODS = SCORED + [RANDOM]
METRICS = ["auc", "ap", "rr"]
COMPARE = [(FULL, TX), (FULL, BR), (MD, TX), (MD, BR), (FULL, MD)]
REPEATS = 5
PREV_MACRO_AUC = {FULL: 0.664, MD: 0.650, TX: 0.628, BR: 0.637}  # removed ROC panel, mean within-drug AUC


def groups(score: np.ndarray, y: np.ndarray):
    """Tied groups, best first: (size g, approvals a, candidates above o, approvals above P)."""
    vals, inv = np.unique(-score, return_inverse=True)
    g = np.bincount(inv, minlength=len(vals))
    a = np.bincount(inv, weights=y, minlength=len(vals)).astype(int)
    o = np.r_[0, np.cumsum(g)[:-1]]
    p = np.r_[0, np.cumsum(a)[:-1]]
    return zip(g, a, o, p)


def expected_ap(score: np.ndarray, y: np.ndarray) -> float:
    total = 0.0
    for g, a, o, p in groups(score, y):
        if a == 0:
            continue
        j = np.arange(1, g + 1)
        others = (j - 1) * (a - 1) / (g - 1) if g > 1 else np.zeros(1)
        total += np.sum(a / g * (p + 1 + others) / (o + j))
    return total / y.sum()


def expected_rr(score: np.ndarray, y: np.ndarray) -> float:
    for g, a, o, _ in groups(score, y):
        if a > 0:
            return sum(comb(g - j, a - 1) / comb(g, a) / (o + j) for j in range(1, g - a + 2))
    raise ValueError("no approved candidate")


def metrics(score: np.ndarray, y: np.ndarray) -> dict:
    return {"auc": roc_auc_score(y, score), "ap": expected_ap(score, y), "rr": expected_rr(score, y)}


def brute(score: np.ndarray, y: np.ndarray) -> dict:
    """Average over every tie-breaking order (all n! permutations as secondary keys)."""
    out = {m: 0.0 for m in METRICS}
    perms = list(itertools.permutations(range(len(y))))
    for perm in perms:
        order = np.lexsort((np.array(perm), -score))
        yy = y[order]
        ranks = np.flatnonzero(yy) + 1
        out["ap"] += np.mean(np.arange(1, len(ranks) + 1) / ranks)
        out["rr"] += 1 / ranks[0]
        # strict ranking: share of (approved, failed) pairs with the approval first
        pos_before = np.cumsum(yy)
        out["auc"] += pos_before[yy == 0].sum() / (yy.sum() * (1 - yy).sum())
    return {m: v / len(perms) for m, v in out.items()}


def check() -> None:
    rng = np.random.default_rng(0)
    for _ in range(150):
        n = int(rng.integers(2, 7))
        y = rng.permutation(np.r_[0, 1, rng.integers(0, 2, n - 2)])
        for s in (rng.integers(0, 3, n).astype(float), np.zeros(n), rng.normal(size=n)):
            got, want = metrics(s, y), brute(s, y)
            assert all(np.isclose(got[m], want[m]) for m in METRICS), (s, y, got, want)


def per_drug(oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (r, drug), g in oof.groupby(["repeat", "drug"], sort=True):
        y = g["label"].to_numpy().astype(int)
        row = {"repeat": r, "drug": drug}
        for m in METHODS:
            s = np.zeros(len(y)) if m == RANDOM else g[m].to_numpy(dtype=float)
            for k, v in metrics(s, y).items():
                row[f"{k}|{m}"] = v
        rows.append(row)
    p = pd.DataFrame(rows)
    assert p.groupby("repeat").size().eq(run.EXPECT["drugs"]).all()
    return p.drop(columns="repeat").groupby("drug", as_index=False).mean()


def stat_fn(st: pd.DataFrame) -> dict:
    out = {f"{k}|{m}": st[f"{k}|{m}"].to_numpy().mean() for k in METRICS for m in METHODS}
    for k in METRICS:
        for a, b in COMPARE:
            out[f"{k}|{a} - {b}"] = out[f"{k}|{a}"] - out[f"{k}|{b}"]
    return out


def main() -> None:
    check()
    oof = run.load()
    assert oof["repeat"].nunique() == REPEATS
    assert oof.groupby("repeat").size().eq(run.EXPECT["pairs"]).all()
    st = per_drug(oof)
    assert len(st) == run.EXPECT["drugs"]

    draws = bootstrap_draws(st, stat_fn)
    pt, ci, pv = stat_fn(st), ci_from_draws(draws), p_from_draws(draws)
    for m, want in PREV_MACRO_AUC.items():
        assert round(pt[f"auc|{m}"], 3) == want, (m, pt[f"auc|{m}"], want)
    assert np.isclose(pt[f"auc|{RANDOM}"], 0.5)

    rows = [{"metric": k, "method": m, "estimate": pt[f"{k}|{m}"], "lo": ci[f"{k}|{m}"][0], "hi": ci[f"{k}|{m}"][1]}
            for k in METRICS for m in METHODS]
    res = pd.DataFrame(rows)
    comp = pd.DataFrame([{"metric": k, "comparison": f"{a} - {b}", "difference": pt[f"{k}|{a} - {b}"],
                          "lo": ci[f"{k}|{a} - {b}"][0], "hi": ci[f"{k}|{a} - {b}"][1], "p": pv[f"{k}|{a} - {b}"]}
                         for k in METRICS for a, b in COMPARE])
    res.to_csv(HERE / "ranking_metrics.csv", index=False)
    comp.to_csv(HERE / "ranking_comparisons.csv", index=False)

    fmt = res.assign(v=[f"{e:.3f} [{lo:.3f}, {hi:.3f}]" for e, lo, hi in zip(res["estimate"], res["lo"], res["hi"])])
    print(fmt.pivot(index="method", columns="metric", values="v").loc[METHODS, METRICS].to_string())
    print("\n" + comp.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))


if __name__ == "__main__":
    main()
