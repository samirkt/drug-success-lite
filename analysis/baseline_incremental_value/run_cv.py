#!/usr/bin/env python3
"""Cross-validation on all 14,134 rows: repro-recipe models vs cheap historical baselines.

    PYTHONDONTWRITEBYTECODE=1 uv run python analysis/baseline_incremental_value/run_cv.py     # ~5 min, no training

Model scores are the saved out-of-fold predictions of analysis/unseen_drug_cv/oof_full.parquet (repro recipe, 10 repeats of
5-fold CV); nothing is retrained. Baselines are refit on each fold's training rows only (core.py).
Designs: random_row (ordinary row folds; the drug usually has other programs in training) and drug_grouped (the drug is
held out, so a drug-specific rate is unavailable by construction and falls back to the training mean).
Variants: all; for random_row also dedup (drop held-out programs whose drug AND exact ICD set occur in training),
drug_available and drug_unavailable. Per-repeat estimates plus a pooled estimate (metric averaged over the 10 repeats,
one drug resample shared by all repeats and scorers; repeat = -1). M in {1, 10}; M = 1 primary.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core as C  # noqa: E402

OOF = HERE.parent / "unseen_drug_cv" / "oof_full.parquet"
DESIGNS = {"random_row": ("fold_seen", "md_seen", "full_seen", False),
           "drug_grouped": ("fold_unseen", "md_unseen", "full_unseen", True)}
M_LEVELS = [1, 10]


def prepare() -> pd.DataFrame:
    oof = pd.read_parquet(OOF)
    oof["label"] = oof["label"].astype(int)
    codes = oof["key"].str.split(";").map(lambda ks: [k.strip().upper() for k in ks if k.strip()])
    oof["cat"] = codes.map(C.cat_key)
    oof["exact"] = codes.map(C.exact_key)
    return oof


def design_frames(oof: pd.DataFrame, design: str, M: float) -> list[pd.DataFrame]:
    fold_col, md_col, full_col, grouped = DESIGNS[design]
    units = []
    for r, d in oof.groupby("repeat"):
        d = d.reset_index(drop=True)
        cols = ["disease", "drug_rate", "combined", "combined_add", "n_drug"]
        out = pd.DataFrame(index=d.index, columns=cols, dtype=float)
        dup = np.zeros(len(d), bool)
        for k, te in d.groupby(fold_col):
            tr = d[d[fold_col] != k]
            if grouped:
                assert not set(tr["drug"]) & set(te["drug"]), "drug leaked across folds"
            b, _ = C.baselines(tr, te, M, grouped=grouped, seed=int(r))
            out.loc[te.index, cols] = b[cols].to_numpy()
            dup[te.index] = te.set_index(["drug", "exact"]).index.isin(set(zip(tr["drug"], tr["exact"])))
        u = d[["drug", "label"]].copy()
        u["full"], u["md"] = d[full_col].to_numpy(), d[md_col].to_numpy()
        for c in cols:
            u[c] = out[c].to_numpy()
        u["dup"], u["repeat"] = dup, int(r)
        if grouped:
            assert not dup.any(), "drug-grouped folds cannot contain duplicate (drug, ICD set) across train/test"
        units.append(u)
    return units


def main() -> None:
    t0 = time.time()
    oof = prepare()
    rows = []
    for M in M_LEVELS:
        for design in DESIGNS:
            units = design_frames(oof, design, M)
            print(f"M={M} {design}: baselines done ({time.time() - t0:.0f}s); "
                  f"drug history available for {np.mean([(u.n_drug > 0).mean() for u in units]):.1%} of held-out programs; "
                  f"duplicates {np.mean([u.dup.mean() for u in units]):.1%}", flush=True)
            variants = {"all": lambda u: np.ones(len(u), bool)}
            if design == "random_row":
                variants |= {"dedup": lambda u: ~u["dup"].to_numpy(), "drug_available": lambda u: (u["n_drug"] > 0).to_numpy(),
                             "drug_unavailable": lambda u: (u["n_drug"] == 0).to_numpy()}
            for name, f in variants.items():
                us = [u[f(u)].reset_index(drop=True) for u in units]
                pt, bt, ppt, pbt = C.bootstrap(us, C.SCORERS, C.PAIRS, seed=0)
                rows += C.tidy([C.unit_meta(u) for u in us], C.SCORERS, C.PAIRS, pt, bt, ppt, pbt,
                               setting="cv", design=design, variant=name, M=M)
                print(f"  {design}/{name} done ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(HERE / "results_cv.csv", index=False)
    print(f"wrote {HERE / 'results_cv.csv'}")


if __name__ == "__main__":
    main()
