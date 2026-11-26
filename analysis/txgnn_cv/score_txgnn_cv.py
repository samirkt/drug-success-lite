#!/usr/bin/env python3
"""Stage 2 of 3: score every evaluated (drug, TxGNN disease node) pair with the released TxGNN checkpoint,
using a fold-wise weak mask. No TxGNN training: TxGNN never sees approval labels, so it needs no CV.

Runs in the isolated TxGNN environment (background; about one full-graph pass per fold):

    txgnn/.venv/bin/python analysis/txgnn_cv/score_txgnn_cv.py --check     # reproduce txgnn_comparison + timing
    txgnn/.venv/bin/python analysis/txgnn_cv/score_txgnn_cv.py > analysis/txgnn_cv/cache/score.log 2>&1

Weak mask, per design x repeat x fold: remove the indication / contraindication / off-label edges (and reverses)
of the held-out fold's (drug, node) pairs, then score that fold's pairs. This is the txgnn_comparison definition
(there, the union over the evaluated test pairs) applied to each held-out fold. remove_edges() and score() are
imported from analysis/txgnn_comparison/score_txgnn_masked.py; message passing runs on the masked graph, the
prototype step on the original graph (as there).

ctrl: one unmasked pass over all pairs (reference only).
Outputs (cache/): txgnn_weak.csv (design, repeat, fold, tx_drug, tx_node, weak), txgnn_ctrl.csv.
"""

from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
TXC = HERE.parent / "txgnn_comparison"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sm = load_module(TXC / "score_txgnn_masked.py", "score_txgnn_masked")   # also puts txgnn/ on sys.path
norm = sm.norm


class Scorer:
    def __init__(self):
        self.p = sm.Predictor()
        assert self.p.mapping_check == "ok", self.p.mapping_check
        self.drug_idx = {norm(v): int(k) for k, v in self.p.idx2id["drug"].items()}
        self.dis_idx = {norm(v): int(k) for k, v in self.p.idx2id["disease"].items()}
        self.n_dis = self.p.G.number_of_nodes("disease")

    def idx(self, e: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        miss = [(d, n) for d, n in zip(e.tx_drug, e.tx_node) if d not in self.drug_idx or n not in self.dis_idx]
        assert not miss, f"{len(miss)} unmapped TxGNN ids, e.g. {miss[:3]}"
        dr = np.array([self.drug_idx[d] for d in e.tx_drug])
        di = np.array([self.dis_idx[n] for n in e.tx_node])
        return di, dr

    def weak(self, e: pd.DataFrame) -> np.ndarray:
        """Score e's pairs on a graph without e's own drug-disease edges (union over e)."""
        di, dr = self.idx(e)
        G, _ = sm.remove_edges(self.p.G, self.n_dis, pair_keys=np.unique(dr.astype(np.int64) * self.n_dis + di))
        return sm.score(self.p, G, di, dr)

    def ctrl(self, e: pd.DataFrame) -> np.ndarray:
        di, dr = self.idx(e)
        return sm.score(self.p, self.p.G, di, dr)


def read_edges(path: Path) -> pd.DataFrame:
    e = pd.read_csv(path, dtype={"tx_drug": str, "tx_node": str}, keep_default_na=False)
    e["tx_node"] = e.tx_node.map(norm)
    return e


def check(s: Scorer) -> None:
    """Masking exactly the original test pairs must reproduce txgnn_comparison's weak scores."""
    ref = pd.read_csv(TXC / "txgnn_scores_masked.csv", dtype={"tx_drug": str, "tx_node": str})
    ref["tx_node"] = ref.tx_node.map(norm)
    t0 = time.time()
    got = s.weak(ref)
    dt = time.time() - t0
    err = np.abs(got - ref.weak.to_numpy()).max()
    print(f"check: weak scores of {len(ref)} test pairs reproduce txgnn_comparison (max abs diff {err:.1e}); "
          f"one masked pass took {dt:.1f}s", flush=True)
    assert err < 1e-4, err
    n = len(read_edges(CACHE / "tx_edges.csv").groupby(["design", "repeat", "fold"]))
    print(f"estimated full run: {n} masked passes + 1 ctrl pass ~ {(n + 1) * dt / 60:.0f} min", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="reproduction check and timing only")
    args = ap.parse_args()
    s = Scorer()
    if args.check:
        check(s)
        return
    edges = read_edges(CACHE / "tx_edges.csv")
    uniq = edges[["tx_drug", "tx_node"]].drop_duplicates().reset_index(drop=True)
    t0 = time.time()
    uniq["ctrl"] = s.ctrl(uniq)
    uniq.to_csv(CACHE / "txgnn_ctrl.csv", index=False)
    print(f"ctrl: {len(uniq)} pairs ({time.time() - t0:.0f}s)", flush=True)

    out = []
    groups = list(edges.groupby(["design", "repeat", "fold"], sort=True))
    for i, ((design, r, k), e) in enumerate(groups, 1):
        t0 = time.time()
        out.append(e.assign(weak=s.weak(e)))
        print(f"[{i}/{len(groups)}] {design} r{r} fold {k}: {len(e)} pairs ({time.time() - t0:.0f}s)", flush=True)
    res = pd.concat(out, ignore_index=True)
    assert len(res) == len(edges) and res.weak.notna().all()
    res.to_csv(CACHE / "txgnn_weak.csv", index=False)
    print(f"wrote {CACHE}/txgnn_weak.csv ({len(res)} rows), txgnn_ctrl.csv", flush=True)


if __name__ == "__main__":
    main()
