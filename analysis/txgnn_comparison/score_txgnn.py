#!/usr/bin/env python3
"""Stage 2 of 3 — score every mapped (TxGNN drug, TxGNN disease node) pair with the pretrained TxGNN.

Runs in the isolated TxGNN environment (Python 3.8 / torch 1.12 / DGL 0.9.1), NOT the project venv:

    txgnn/.venv/bin/python analysis/txgnn_comparison/score_txgnn.py

Score = raw ('disease','rev_indication','drug') output of the pretrained Explorer checkpoint
(full_graph split, CPU, no training), i.e. the same quantity txgnn_infer.py ranks on.
All pairs go through one batched forward pass; three diseases are re-scored with the
per-disease path and must agree. Also flags pairs that already exist as a drug-disease edge in
TxGNN's knowledge graph (the checkpoint was fit on those), per relation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
TXGNN = HERE.parent.parent / "txgnn"
sys.path.insert(0, str(TXGNN))
from txgnn_infer import RELATION, Predictor  # noqa: E402

PAIRS, OUT = HERE / "pairs.csv", HERE / "txgnn_scores.csv"


def norm(i) -> str:
    s = str(i)
    return s[:-2] if s.endswith(".0") else s


def main() -> None:
    pairs = pd.read_csv(PAIRS, keep_default_na=False)
    p = Predictor()
    assert p.mapping_check == "ok", p.mapping_check
    drug_idx = {norm(v): int(k) for k, v in p.idx2id["drug"].items()}
    dis_idx = {norm(v): int(k) for k, v in p.idx2id["disease"].items()}

    use = pairs[(pairs.tx_drug != "") & (pairs.tx_nodes != "")]
    edges = sorted({(d, n) for d, ns in zip(use.tx_drug, use.tx_nodes) for n in ns.split("|")})
    miss = [(d, n) for d, n in edges if d not in drug_idx or n not in dis_idx]
    assert not miss, f"{len(miss)} unmapped TxGNN ids, e.g. {miss[:3]}"
    di = np.array([dis_idx[n] for _, n in edges])
    dr = np.array([drug_idx[d] for d, _ in edges])
    print(f"scoring {len(edges)} unique (drug, disease-node) pairs "
          f"({len(set(di))} diseases, {len(set(dr))} drugs)", flush=True)

    et = ("disease", RELATION, "drug")
    g_eval = dgl.heterograph({et: (torch.as_tensor(di), torch.as_tensor(dr))},
                             num_nodes_dict={t: p.G.number_of_nodes(t) for t in p.G.ntypes})
    with torch.no_grad():
        _, scores, _, _ = p.model(p.G, g_eval)
    s = scores[et].reshape(-1).numpy()
    src, dst = (t.numpy() for t in g_eval.edges(etype=et))
    assert (src == di).all() and (dst == dr).all(), "eval-graph edge order changed"

    # batched == per-disease scoring on three diseases
    rng = np.random.default_rng(0)
    for d in rng.choice(sorted(set(di)), 3, replace=False):
        full = p.disease_scores(int(d))                       # all drugs, one disease
        pos = {int(x): j for j, x in enumerate(p.drug_idxs)}
        m = di == d
        ref = np.array([full[pos[int(x)]] for x in dr[m]])
        assert np.allclose(ref, s[m], atol=1e-4), f"batched != per-disease for disease {d}"
    print("batched scoring matches per-disease scoring on 3 diseases", flush=True)

    # existing KG drug-disease edges (any relation), keyed on node idx
    kg = p.tx.df
    flags = {}
    for rel, col in (("indication", "kg_indication"), ("contraindication", "kg_contra"),
                     ("off-label use", "kg_offlabel")):
        e = kg[(kg.relation == rel) & (kg.x_type == "drug")]
        flags[col] = set(zip(e.y_idx.astype(int), e.x_idx.astype(int)))
    out = pd.DataFrame({"tx_drug": [d for d, _ in edges], "tx_node": [n for _, n in edges],
                        "txgnn_score": s})
    for col, st in flags.items():
        out[col] = [(int(a), int(b)) in st for a, b in zip(di, dr)]
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT}  (score range {s.min():.2f}..{s.max():.2f}; "
          f"{out.kg_indication.mean():.1%} of pairs are KG indication edges)")


if __name__ == "__main__":
    main()
