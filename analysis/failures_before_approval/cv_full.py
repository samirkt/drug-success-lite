#!/usr/bin/env python3
"""Out-of-fold full-model scores on txgnn_cv's held-out-drug folds, so the full model can be compared with TxGNN in CV.

txgnn_cv fit only molecule+disease. This refits the released full recipe (unseen_drug_cv fit_score: repro fit_model,
inner 10% validation slice; check_reproduction asserts it reproduces repro/models/full.pkl) on exactly the same folds:
design "drug" (whole drugs held out), 10 folds x 5 repeats, training on every pool row outside the fold (all 14,134
repro programs, not only TxGNN-covered ones). Scores rows with a DrugBank id and averages them to (DrugBank id, ICD set)
pairs, as txgnn_cv/run.py:score_ours does.

Fidelity check: the same code with the molecule+disease features must reproduce txgnn_cv/oof_full.parquet "ours" for
repeat 0 exactly. Per-repeat results are cached in cache/ (resumable).

    uv run python analysis/failures_before_approval/cv_full.py      # ~5 min
"""
from __future__ import annotations

import importlib.util
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TXCV = HERE.parent / "txgnn_cv"
CACHE = HERE / "cache"
OUT = HERE / "cv_full_scores.parquet"
DESIGN = "drug"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tcv = load_module(TXCV / "run.py", "txgnn_cv_run")
bp, ucv = tcv.bp, tcv.ucv


def score(pool: pd.DataFrame, pairs: pd.DataFrame, r: int, features) -> pd.Series:
    """Out-of-fold scores per evaluation pair (txgnn_cv/run.py:score_ours with a feature-set argument)."""
    col = f"fold_{DESIGN}_r{r}"
    ev = pool.drugbank_id != ""
    out = pd.Series(np.nan, index=pool.index)
    for k in range(bp.N_FOLDS):
        tr = pool[pool[col] != k].reset_index(drop=True)
        te_mask = (pool[col] == k) & ev
        assert not set(pool.loc[te_mask, "drug"]) & set(tr["drug"]), "held-out drug in training fold"
        out[te_mask] = ucv.fit_score(tr, pool[te_mask].reset_index(drop=True), features)
    sc = pool.loc[ev, ["drugbank_id", "key"]].assign(s=out[ev]).groupby(["drugbank_id", "key"])["s"].mean()
    res = pairs.join(sc, on=["drugbank_id", "key"])["s"]
    assert res.notna().all()
    return res


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    tr, va, te = (ucv.load_split(p) for p in (ucv.TRAIN_PATH, ucv.VALIDATION_PATH, ucv.TEST_PATH))
    ucv.check_reproduction(tr, va, te)
    pool = bp.assign_folds(bp.load_pool())
    cached = pd.read_parquet(TXCV / "cache" / "pool.parquet")
    folds = [c for c in pool.columns if c.startswith("fold_")]
    assert (cached.candidate_id.values == pool.candidate_id.values).all() and \
        (cached[folds].values == pool[folds].values).all(), "folds differ from txgnn_cv/cache/pool.parquet"
    pairs = pd.read_parquet(TXCV / "cache" / "pairs.parquet")
    CACHE.mkdir(exist_ok=True)

    ref = pd.read_parquet(TXCV / "oof_full.parquet")
    ref = ref[(ref["design"] == DESIGN) & (ref["repeat"] == 0)].set_index(["drugbank_id", "key"])["ours"]
    t0 = time.time()
    md = pairs.assign(s=score(pool, pairs, 0, ucv.MD).values).set_index(["drugbank_id", "key"])["s"]
    err = float((md - ref.reindex(md.index)).abs().max())
    assert err < 1e-9, f"molecule+disease does not reproduce txgnn_cv ours (max abs diff {err})"
    print(f"fidelity: molecule+disease reproduces txgnn_cv repeat 0 (max abs diff {err:.1e}, {time.time() - t0:.0f}s)",
          flush=True)

    parts = []
    for r in range(bp.REPEATS):
        path = CACHE / f"cv_full_r{r}.parquet"
        if not path.exists():
            t0 = time.time()
            s = score(pool, pairs, r, ucv.FULL)
            pairs[["drugbank_id", "key"]].assign(repeat=r, full=s.values).to_parquet(path, index=False)
            print(f"repeat {r}: {time.time() - t0:.0f}s", flush=True)
        parts.append(pd.read_parquet(path))
    pd.concat(parts, ignore_index=True).to_parquet(OUT, index=False)
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
