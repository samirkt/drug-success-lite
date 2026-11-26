"""Worker-side core for analysis/novel_molecule_lodo/run.py: pool, fit schedule and one fit per task.

Kept in its own module so joblib (loky) workers import it by reference: each worker builds the pool once
(`pool()` is cached) and receives only small task specs (kind, id, model), never the 14k-row frame.
"""

from __future__ import annotations

import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(REPO / "repro" / "src"))
from config import ALL_FEATURES, SEED, TEST_PATH, TRAIN_PATH, VALIDATION_PATH  # noqa: E402
from data import load_split  # noqa: E402
from model import XGBClassifierModel  # noqa: E402


def _load_ucv():
    """analysis/unseen_drug_cv/run.py as a module (its helpers are reused verbatim)."""
    spec = importlib.util.spec_from_file_location("unseen_drug_cv_run", HERE.parent / "unseen_drug_cv" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ucv = _load_ucv()
FEATURES = {"full": tuple(ALL_FEATURES), "md": ("molecule", "disease")}
SCHEDULE_SEED = SEED


def set_threads(n: int) -> None:
    """XGBoost threads per fit (the recipe default is -1 = all cores). Patched on the class defaults so
    `fit_model` picks it up unchanged; the reproduction check in run.py runs under the same setting."""
    XGBClassifierModel.DEFAULTS["n_jobs"] = n


@lru_cache(maxsize=1)
def splits():
    return tuple(load_split(p) for p in (TRAIN_PATH, VALIDATION_PATH, TEST_PATH))


@lru_cache(maxsize=1)
def pool() -> pd.DataFrame:
    """All repro rows (train + validation + test), with the same derived columns as unseen_drug_cv."""
    df = pd.concat(splits(), ignore_index=True)
    assert df.candidate_id.is_unique
    df["drug"] = df.candidate_id.astype(str).str.split("__").str[0]
    df["key"] = df.icd_codes.map(ucv.icd_key)
    df["start_year"] = df.earliest_start_date.map(lambda d: d.year)
    g = df.groupby("drug").label
    df["mixed"] = (g.transform("min").eq(0) & g.transform("max").eq(1)).astype(int)
    return df


def mixed_drugs(df: pd.DataFrame) -> list:
    return sorted(df.loc[df.mixed == 1, "drug"].unique())


@lru_cache(maxsize=4)
def seen_schedule(drugs: tuple) -> pd.DataFrame:
    """Leave-one-pair-out schedule, batched in rounds: every approved x failed comparison of each drug in `drugs`
    with > 2 rows (so at least one of its rows stays in training), in a fixed random order per drug. Round k holds
    out the k-th comparison of every drug that has one. Columns: drug, pos, neg (positional row indices), round."""
    df = pool()
    rng = np.random.default_rng(SCHEDULE_SEED)
    rows = []
    for drug in drugs:
        idx = np.flatnonzero(df.drug.to_numpy() == drug)
        if len(idx) <= 2:
            continue
        lab = df.label.to_numpy()[idx]
        pos, neg = idx[lab == 1], idx[lab == 0]
        pairs = np.array([(p, n) for p in pos for n in neg])
        pairs = pairs[rng.permutation(len(pairs))]
        rows.append(pd.DataFrame({"drug": drug, "pos": pairs[:, 0], "neg": pairs[:, 1],
                                  "round": np.arange(len(pairs))}))
    return pd.concat(rows, ignore_index=True)


def task_rows(kind: str, tid, drugs: tuple) -> np.ndarray:
    """Positional indices of the held-out rows for a task."""
    df = pool()
    if kind == "lodo":
        return np.flatnonzero(df.drug.to_numpy() == tid)
    sch = seen_schedule(drugs)
    r = sch[sch["round"] == tid]
    return np.sort(np.concatenate([r.pos.to_numpy(), r.neg.to_numpy()]))


def check_task(kind: str, tid, drugs: tuple, train: pd.DataFrame, test_idx: np.ndarray) -> None:
    df = pool()
    if kind == "lodo":
        assert tid not in set(train.drug), f"held-out drug {tid} leaked into training"
        return
    sch = seen_schedule(drugs)
    r = sch[sch["round"] == tid]
    held = set(test_idx)
    assert set(r.pos) <= held and set(r.neg) <= held
    train_drugs = set(train.drug)
    assert set(r.drug) <= train_drugs, f"round {tid}: a drug has no row left in training"
    assert len(test_idx) == 2 * len(r), f"round {tid}: overlapping pairs"
    assert (pd.Series(df.drug.to_numpy()[test_idx]).value_counts() == 2).all(), f"round {tid}: >1 pair per drug"


def run_task(kind: str, tid, model: str, drugs: tuple, threads: int) -> pd.DataFrame:
    """One fit: train on every row except the task's held-out rows, score the held-out rows.
    `model` is a FEATURES key or 'prior'. Returns (row, score) for the held-out rows."""
    set_threads(threads)
    df = pool()
    test_idx = task_rows(kind, tid, drugs)
    mask = np.ones(len(df), dtype=bool)
    mask[test_idx] = False
    train = df[mask].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)
    check_task(kind, tid, drugs, train, test_idx)
    if model == "prior":
        s = ucv.prior_score(train, test)
    else:
        s = ucv.fit_score(train, test, FEATURES[model])
    return pd.DataFrame({"row": test_idx, "score": s})


def run_chunk(kind: str, tids: list, model: str, drugs: tuple, threads: int, out: str) -> str:
    """Run several tasks and write them to one cache file (the unit of resumption)."""
    parts = []
    for t in tids:
        r = run_task(kind, t, model, drugs, threads)
        r.insert(0, "task", t)
        parts.append(r)
    res = pd.concat(parts, ignore_index=True)
    tmp = Path(out).with_suffix(".tmp")
    res.to_parquet(tmp, index=False)
    tmp.rename(out)
    return out
