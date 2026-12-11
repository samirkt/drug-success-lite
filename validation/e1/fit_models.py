#!/usr/bin/env python3
"""E1 step 2: train MD and full on every E1 training set and score the unchanged test set.

Uses the released training path unchanged (repro/src/train.py:fit_model, imported read-only): per training pool,
a stratified 10% early-stopping slice (data.carve_validation, seed 0), fixed config, no tuning. Scores are raw
(predict_proba of the model after a joblib round-trip, the same basis as repro/results/*_predictions.parquet).

Gate (runs first, unless --skip-gate): the same function on the original train/validation split must reproduce the
released predictions of molecule_disease and full bit-for-bit.

Progress is appended to e1/predictions/progress.log (one line per finished fit, with elapsed seconds).

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/e1/fit_models.py [--workers 3]
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
import argparse  # noqa: E402
import io  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "repro" / "src"))
OUT = HERE / "predictions"
LOG = OUT / "progress.log"
MODELS = {"md": ("molecule", "disease"), "full": ("molecule", "disease", "target", "pathway", "admet")}
RELEASED = {"md": "molecule_disease", "full": "full"}


def _fit_score(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, feats) -> np.ndarray:
    import joblib
    from train import fit_model

    pipeline, clf = fit_model(train_df, val_df, feats, seed=0)
    buf = io.BytesIO()
    joblib.dump({"pipeline": pipeline, "clf": clf}, buf)  # same round-trip the released artifacts go through
    buf.seek(0)
    art = joblib.load(buf)
    return art["clf"].predict_proba(art["pipeline"].transform(test_df))[:, 1].astype(float)


def _pools():
    from config import TEST_PATH, TRAIN_PATH, VALIDATION_PATH
    from data import load_split

    tr, va, te = load_split(TRAIN_PATH), load_split(VALIDATION_PATH), load_split(TEST_PATH)
    return tr, va, pd.concat([tr, va], ignore_index=True), te


def gate() -> None:
    from config import FEATURE_SETS, RESULTS_DIR

    tr, va, _, te = _pools()
    for m, feats in MODELS.items():
        assert tuple(FEATURE_SETS[RELEASED[m]]) == feats
        t0 = time.time()
        y = _fit_score(tr, va, te, feats)
        ref = pd.read_parquet(RESULTS_DIR / f"{RELEASED[m]}_predictions.parquet")["y_proba"].to_numpy()
        d = float(np.abs(y - ref).max())
        print(f"gate {m}: max |diff| vs released = {d:.3e} ({time.time() - t0:.0f}s)", flush=True)
        assert np.array_equal(y, ref), f"training path does not reproduce released {m}"


def job(set_id: str, model: str) -> tuple[str, str, float]:
    from data import carve_validation

    t0 = time.time()
    _, _, pool, te = _pools()
    mem = pd.read_parquet(HERE / "sets" / "membership.parquet", columns=["candidate_id", set_id])
    assert (mem["candidate_id"].to_numpy() == pool["candidate_id"].to_numpy()).all()
    sub = pool[mem[set_id].to_numpy()].reset_index(drop=True)
    inner, val = carve_validation(sub, seed=0)
    y = _fit_score(sub.iloc[inner].reset_index(drop=True), sub.iloc[val].reset_index(drop=True), te, MODELS[model])
    pd.DataFrame({"candidate_id": te["candidate_id"].astype(str), "score": y}).to_parquet(
        OUT / f"{set_id}_{model}.parquet", index=False)
    return set_id, model, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--skip-gate", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if not a.skip_gate:
        gate()
    sets = [c for c in pd.read_parquet(HERE / "sets" / "membership.parquet").columns if c[0] in "RS" and c[1].isdigit()]
    order = sorted(sets, key=lambda s: (s[0] != "R", s))  # restricted first
    todo = [(s, m) for s in order for m in MODELS if not (OUT / f"{s}_{m}.parquet").exists()]
    total = len(order) * len(MODELS)
    done0 = total - len(todo)
    t_start = time.time()
    with LOG.open("a") as log:
        log.write(f"{time.strftime('%H:%M:%S')} start: {len(todo)} fits to do ({done0} already done), "
                  f"{a.workers} workers\n")
        log.flush()
        with ProcessPoolExecutor(a.workers) as ex:
            futs = [ex.submit(job, s, m) for s, m in todo]
            for k, f in enumerate(as_completed(futs), 1):
                s, m, sec = f.result()
                el = time.time() - t_start
                eta = el / k * (len(todo) - k)
                log.write(f"{time.strftime('%H:%M:%S')} {done0 + k}/{total} {s}_{m} {sec:.0f}s "
                          f"elapsed {el / 60:.1f} min, eta {eta / 60:.1f} min\n")
                log.flush()
        log.write(f"{time.strftime('%H:%M:%S')} finished\n")


if __name__ == "__main__":
    main()
