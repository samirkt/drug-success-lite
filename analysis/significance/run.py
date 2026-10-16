#!/usr/bin/env python3
"""Significance tests for the manuscript's F1 claims (read-only; prints to stdout).

A. Overall classifier: max-F1 over thresholds on the 2,637 post-2019 test programs.
   CI  = 95% percentile bootstrap over programs (2,000 resamples, threshold re-optimised each time).
   p   = one-sided permutation test: labels shuffled globally with scores fixed (10,000 shuffles),
         max-F1 recomputed per shuffle; p = (1 + #{null >= observed}) / (10,000 + 1).
B. Top-1 disease selection (eligible drugs only): the top-scored disease per drug is the single
   predicted positive; F1 = 2*hits / (n_drugs + n_approved), pooled over all candidate pairs.
   CI  = 95% percentile bootstrap over drugs (2,000 resamples).
   p   = one-sided permutation test: labels shuffled within each drug (10,000 shuffles).
   Random baseline = exact expectation, 2*sum(n_approved_i / n_i) / (n_drugs + n_approved).

    DSM_RUNS=runs_repro uv run python analysis/significance/run.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("DSM_RUNS", "runs_repro")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from common import eligible, load_preds

MODELS = [("ChemAP", "chemap_di_2019"), ("HINT", "hint_di_2019"), ("molecule", "abl_molecule"),
          ("disease", "abl_disease"), ("ADMET", "abl_admet"), ("target", "abl_target"),
          ("pathway", "abl_pathway"), ("molecule + disease", "abl_md"),
          ("molecule + disease + target", "abl_mdt"), ("full", "abl_mdtpa")]
N_BOOT, N_PERM = 2000, 10000


def max_f1(y, s):
    o = np.argsort(-s, kind="stable")
    tp = np.cumsum(y[o])
    last = np.r_[s[o][1:] != s[o][:-1], True]  # only cut between distinct scores
    return (2 * tp / (np.arange(1, len(y) + 1) + y.sum()))[last].max()


def overall(df):
    print("A. Overall max-F1 (n = %d)" % len(df))
    rng = np.random.default_rng(0)
    y = df["label"].to_numpy()
    for name, run in MODELS:
        s = df[run].to_numpy()
        obs = max_f1(y, s)
        boot = [max_f1(y[i], s[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(N_BOOT))]
        null = np.array([max_f1(rng.permutation(y), s) for _ in range(N_PERM)])
        p = (1 + (null >= obs).sum()) / (N_PERM + 1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  {name:28s} {obs:.3f} [{lo:.3f}, {hi:.3f}]  p = {p:.4f}")


def top1(df):
    df = eligible(df)
    groups = [ix for _, ix in df.groupby("drug").indices.items()]  # sorted by drug
    y = df["label"].to_numpy()
    n_drugs, n_pos = len(groups), int(y.sum())
    npos = np.array([y[ix].sum() for ix in groups])
    size = np.array([len(ix) for ix in groups])
    print(f"\nB. Top-1 disease selection ({n_drugs} drugs, {size.sum()} pairs, {n_pos} approved)")
    print(f"  random (expected)            F1 = {2 * (npos / size).sum() / (n_drugs + n_pos):.3f}")
    rng = np.random.default_rng(0)
    boots = rng.integers(0, n_drugs, (N_BOOT, n_drugs))
    prng = np.random.default_rng(1)
    perm = [np.array([prng.permutation(y[ix]) for _ in range(N_PERM)]) for ix in groups]
    for name, run in MODELS:
        s = df[run].to_numpy()
        top = [int(np.argmax(s[ix])) for ix in groups]
        hit = np.array([y[ix][t] for ix, t in zip(groups, top)])
        obs = hit.sum()
        f1 = lambda h, k: 2 * h.sum() / (len(h) + k.sum())
        boot = [f1(hit[b], npos[b]) for b in boots]
        null = sum(pl[:, t] for pl, t in zip(perm, top))
        p = (1 + (null >= obs).sum()) / (N_PERM + 1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  {name:28s} hit = {obs / n_drugs:.3f}  F1 = {f1(hit, npos):.3f} [{lo:.3f}, {hi:.3f}]  p = {p:.4f}")


if __name__ == "__main__":
    data = load_preds(r for _, r in MODELS)
    overall(data)
    top1(data)
