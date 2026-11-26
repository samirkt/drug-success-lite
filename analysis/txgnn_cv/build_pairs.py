#!/usr/bin/env python3
"""Stage 1 of 3: pool, evaluation pairs and CV folds for the cross-validated TxGNN comparison.

    uv run python analysis/txgnn_cv/build_pairs.py

* Pool: repro train + validation + test (14,134 rows), loaded as in analysis/unseen_drug_cv/run.py. These are the
  rows the molecule+disease model is trained on. Drug keys are anonymised (`d#####`); data/repro_drug_id_map.csv
  maps them to `db:DB…` / `name:…` / `mesh:…`.
* Evaluation pairs: rows with a DrugBank id, deduplicated to (DrugBank id, ICD key), as in
  analysis/txgnn_comparison/build_pairs.py but over every split. Pairs whose duplicate rows disagree on the label
  are flagged `conflict` and are not evaluated; their rows are still used for training.
* TxGNN mapping: txgnn_maps() / map_disease() from txgnn_comparison/build_pairs.py (exact, else 5-char, else 3-char).
* Folds (10 folds x REPEATS repeats; duplicate rows of a (drug, ICD key) pair always share a fold):
    drug   held-out whole drugs: StratifiedGroupKFold grouped by drug, stratified on the drug's mixed-outcome flag
           (like analysis/unseen_drug_cv), random_state = repeat. Every comparison of a drug is scored by one model.
    split  seen drugs: each drug's (drug, ICD key) pairs are shuffled and split into two halves, placed in two
           different random folds. A held-out half is scored by a model that saw the drug's other half, and only
           comparisons within a half are evaluated (both sides scored by the same model). Plain pair-level folds were
           rejected: holding out one pair shifts the drug's label balance in that pair's training fold (an approved
           pair is scored by a model trained on relatively more of the drug's failures, and vice versa), which biased
           cross-fold within-drug comparisons against our model (single-node ours 0.61 cross-fold vs 0.69 same-fold).

Outputs (cache/, git-ignored): pool.parquet, pairs.parquet, tx_edges.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import importlib.util

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
CACHE = HERE / "cache"
sys.path.insert(0, str(REPO / "repro" / "src"))
from config import TEST_PATH, TRAIN_PATH, VALIDATION_PATH  # noqa: E402
from data import load_split  # noqa: E402

N_FOLDS = 10
REPEATS = 5
DESIGNS = ("split", "drug")


def load_module(path: Path, name: str):
    """Import another analysis's script by path (several analyses share file names like run.py / build_pairs.py)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def icd_key(cell) -> str:
    """Same key as analysis/unseen_drug_cv/run.py:icd_key."""
    return ";".join(sorted({str(c).strip().upper() for c in cell if str(c).strip()}))


def load_pool() -> pd.DataFrame:
    tr, va, te = (load_split(p) for p in (TRAIN_PATH, VALIDATION_PATH, TEST_PATH))
    df = pd.concat([tr.assign(orig_split="train"), va.assign(orig_split="train"), te.assign(orig_split="test")],
                   ignore_index=True)
    assert df.candidate_id.is_unique
    df["drug"] = df.candidate_id.astype(str).str.split("__").str[0]
    idmap = pd.read_csv(REPO / "data" / "repro_drug_id_map.csv").set_index("opaque_key")["original_key"]
    assert idmap.index.is_unique and idmap.is_unique, "drug id map is not 1:1"
    orig = df.drug.map(idmap)
    assert orig.notna().all(), "pool drug missing from repro_drug_id_map.csv"
    df["drugbank_id"] = np.where(orig.str.startswith("db:"), orig.str[3:], "")
    df["key"] = df.icd_codes.map(icd_key)
    df["pair"] = df.drug + "|" + df.key
    g = df.groupby("drug").label
    df["mixed"] = (g.transform("min").eq(0) & g.transform("max").eq(1)).astype(int)
    return df


def split_folds(df: pd.DataFrame, r: int) -> pd.Series:
    """Each drug's pairs shuffled and alternated into two halves; the halves go to two different random folds."""
    rng = np.random.default_rng(1000 + r)
    u = df[["drug", "pair"]].drop_duplicates("pair")
    u = u.iloc[rng.permutation(len(u))].copy()
    u["half"] = u.groupby("drug").cumcount() % 2
    drugs = u.drug.unique()
    fa = rng.integers(0, N_FOLDS, len(drugs))
    fb = (fa + rng.integers(1, N_FOLDS, len(drugs))) % N_FOLDS          # always a different fold
    fold = dict(zip(drugs, zip(fa, fb)))
    u["fold"] = [fold[d][h] for d, h in zip(u.drug, u.half)]
    return df.pair.map(dict(zip(u.pair, u.fold))).astype(int)


def assign_folds(df: pd.DataFrame) -> pd.DataFrame:
    for r in range(REPEATS):
        col = f"fold_drug_r{r}"
        df[col] = -1
        for k, (_, te) in enumerate(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=r)
                                    .split(df, df.mixed, df.drug)):
            df.loc[df.index[te], col] = k
        assert (df[col] >= 0).all() and df.groupby("drug")[col].nunique().eq(1).all(), f"drug split across folds ({col})"
        col = f"fold_split_r{r}"
        df[col] = split_folds(df, r)
        assert df.groupby("pair")[col].nunique().eq(1).all(), f"pair split across folds ({col})"
        n_pairs, n_folds = df.groupby("drug").pair.nunique(), df.groupby("drug")[col].nunique()
        assert (n_folds == np.minimum(n_pairs, 2)).all(), f"a drug is not in exactly two halves ({col})"
    return df


def build_pairs(df: pd.DataFrame) -> pd.DataFrame:
    txc = load_module(HERE.parent / "txgnn_comparison" / "build_pairs.py", "txgnn_comparison_build_pairs")
    tx_drugs, code2nodes = txc.txgnn_maps()
    ev = df[df.drugbank_id != ""]
    fold_cols = [c for c in df.columns if c.startswith("fold_")]
    agg = ev.groupby(["drugbank_id", "key"], sort=True).agg(
        drug=("drug", "first"), n_rows=("label", "size"), label=("label", "max"), label_min=("label", "min"),
        orig_split=("orig_split", lambda s: "test" if (s == "test").all() else "train" if (s == "train").all()
                    else "both"),
        **{c: (c, "first") for c in fold_cols}).reset_index()
    assert ev.groupby(["drugbank_id", "key"])[fold_cols].nunique().eq(1).all().all(), "pair rows split across folds"
    agg["conflict"] = agg.label != agg.label_min
    agg = agg.drop(columns="label_min")
    mapped = [txc.map_disease(k.split(";"), code2nodes) for k in agg.key]
    agg["tx_drug"] = np.where(agg.drugbank_id.isin(tx_drugs), agg.drugbank_id, "")
    agg["tx_nodes"] = ["|".join(n) for n, _ in mapped]
    agg["map_tier"] = [t for _, t in mapped]
    agg["n_nodes"] = [len(n) for n, _ in mapped]
    agg["covered"] = (agg.tx_drug != "") & (agg.tx_nodes != "")
    return agg


def tx_edges(pairs: pd.DataFrame) -> pd.DataFrame:
    """(design, repeat, fold, tx_drug, tx_node) for every covered, evaluated pair: what TxGNN scores per fold,
    and (as a union per fold) which KG edges the weak mask removes."""
    use = pairs[pairs.covered & ~pairs.conflict]
    out = []
    for design in DESIGNS:
        for r in range(REPEATS):
            col = f"fold_{design}_r{r}"
            e = (use[[col, "tx_drug", "tx_nodes"]].assign(tx_node=use.tx_nodes.str.split("|")).explode("tx_node")
                 .rename(columns={col: "fold"}).drop(columns="tx_nodes").drop_duplicates())
            out.append(e.assign(design=design, repeat=r))
    return pd.concat(out, ignore_index=True)[["design", "repeat", "fold", "tx_drug", "tx_node"]]


def eligible_counts(p: pd.DataFrame) -> tuple[int, int]:
    g = p.groupby("drugbank_id").label.agg(["sum", "count"])
    g = g[(g["sum"] > 0) & (g["sum"] < g["count"])]
    return len(g), int((g["sum"] * (g["count"] - g["sum"])).sum())


def main() -> None:
    CACHE.mkdir(exist_ok=True)
    df = assign_folds(load_pool())
    pairs = build_pairs(df)
    edges = tx_edges(pairs)
    df.drop(columns=["icd_codes"], errors="ignore").to_parquet(CACHE / "pool.parquet", index=False)
    pairs.to_parquet(CACHE / "pairs.parquet", index=False)
    edges.to_csv(CACHE / "tx_edges.csv", index=False)          # read by the TxGNN env (no pyarrow there)

    ok = pairs[~pairs.conflict]
    print(f"pool: {len(df)} rows, {df.drug.nunique()} drugs ({(df.drugbank_id != '').sum()} rows with a DrugBank id)")
    print(f"pairs: {len(pairs)} (drug, ICD key), {pairs.conflict.sum()} label conflicts excluded from evaluation")
    for name, sub in (("all pairs", ok), ("covered", ok[ok.covered]), ("single-node", ok[ok.covered & (ok.n_nodes == 1)]),
                      ("single-node, orig test", ok[ok.covered & (ok.n_nodes == 1) & (ok.orig_split == "test")])):
        d, c = eligible_counts(sub)
        print(f"  {name:24s} {len(sub):6d} pairs  {d:4d} eligible drugs  {c:6d} comparisons")
    print(f"TxGNN edges to score: {edges.groupby(['design', 'repeat']).size().iloc[0]} per design x repeat, "
          f"{edges[['tx_drug', 'tx_node']].drop_duplicates().shape[0]} unique (drug, node)")
    print(f"wrote {CACHE}/pool.parquet, pairs.parquet, tx_edges.csv")


if __name__ == "__main__":
    main()
