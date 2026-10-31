#!/usr/bin/env python3
"""Stage 2b — re-score the same TxGNN pairs with KG drug-disease edges removed at inference.

Runs in the isolated TxGNN environment, like stage 2:

    txgnn/.venv/bin/python analysis/txgnn_comparison/score_txgnn_masked.py

The checkpoint was fit on every KG drug-disease edge, so an approved pair's own edge (or an adjacent
disease's edge for the same drug) can leak the answer through message passing. Weights are untouched;
edges are removed from an in-memory copy of the graph before the forward pass:

  ctrl    nothing removed (must reproduce txgnn_scores.csv)
  weak    indication / contraindication / off-label edges (and reverses) of each scored (drug, node) pair
  strong  every drug-disease edge (all three relations, and reverses) of every evaluated drug

Only message passing sees the masked graph. TxGNN's prototype step looks up per-disease degrees and a key
set of diseases against a similarity matrix precomputed on the original graph, so that lookup keeps the
original graph (masking it breaks the index). That leaves one unmasked channel: how many drugs a disease
has, not which drugs.

Also writes disease_means.csv: each disease node's mean score over the evaluated drugs (ctrl and strong
graphs), the "disease-only" baseline that ranks diseases identically for every drug.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
TXGNN = HERE.parent.parent / "txgnn"
sys.path.insert(0, str(TXGNN))
from txgnn_infer import RELATION, Predictor  # noqa: E402

PAIRS, STAGE2 = HERE / "pairs.csv", HERE / "txgnn_scores.csv"
OUT, OUT_MEANS = HERE / "txgnn_scores_masked.csv", HERE / "disease_means.csv"
RELS = ("indication", "contraindication", "off-label use")
ETYPES = [("drug", r, "disease") for r in RELS] + [("disease", "rev_" + r, "drug") for r in RELS]
CHUNK = 25                                   # diseases per forward pass for the disease-mean baseline


def norm(i) -> str:
    s = str(i)
    return s[:-2] if s.endswith(".0") else s


def remove_edges(G, n_dis: int, *, pair_keys=None, drugs=None):
    """Copy of G without the drug-disease edges selected by pair key (drug*n_dis+disease) or by drug."""
    removed = {}
    for et in ETYPES:
        a, b = (t.numpy().astype(np.int64) for t in G.edges(etype=et))
        drug, dis = (a, b) if et[0] == "drug" else (b, a)
        hit = np.isin(drug * n_dis + dis, pair_keys) if pair_keys is not None else np.isin(drug, drugs)
        removed[et[1]] = int(hit.sum())
        if hit.any():
            G = dgl.remove_edges(G, torch.as_tensor(np.nonzero(hit)[0]), etype=et)
    return G, removed


def score(p, G, dis_idx, drug_idx) -> np.ndarray:
    et = ("disease", RELATION, "drug")
    g_eval = dgl.heterograph({et: (torch.as_tensor(dis_idx), torch.as_tensor(drug_idx))},
                             num_nodes_dict={t: p.G.number_of_nodes(t) for t in p.G.ntypes})
    m = p.model
    with torch.no_grad(), G.local_scope():
        inp = {nt: G.nodes[nt].data["inp"] for nt in G.ntypes}
        h = {k: torch.nn.functional.leaky_relu(v) for k, v in m.layer1(G, inp).items()}
        h = m.layer2(G, h)                        # message passing runs on the (masked) G ...
        s, _ = m.pred(g_eval, p.G, h, False, mode="train_neg")   # ... prototype keys/degrees use the original
    return s[et].reshape(-1).numpy()


def main() -> None:
    pairs = pd.read_csv(PAIRS, keep_default_na=False)
    p = Predictor()
    assert p.mapping_check == "ok", p.mapping_check
    drug_idx = {norm(v): int(k) for k, v in p.idx2id["drug"].items()}
    dis_idx = {norm(v): int(k) for k, v in p.idx2id["disease"].items()}
    n_dis = p.G.number_of_nodes("disease")

    use = pairs[(pairs.tx_drug != "") & (pairs.tx_nodes != "")]
    edges = sorted({(d, n) for d, ns in zip(use.tx_drug, use.tx_nodes) for n in ns.split("|")})
    di = np.array([dis_idx[n] for _, n in edges])
    dr = np.array([drug_idx[d] for d, _ in edges])
    eval_drugs = np.array(sorted(set(dr)))
    print(f"{len(edges)} pairs, {len(set(di))} diseases, {len(eval_drugs)} drugs", flush=True)

    graphs = {"ctrl": (p.G, {})}
    graphs["weak"] = remove_edges(p.G, n_dis, pair_keys=np.unique(dr.astype(np.int64) * n_dis + di))
    graphs["strong"] = remove_edges(p.G, n_dis, drugs=eval_drugs)
    for name, (G, removed) in graphs.items():
        print(f"{name:6s} edges: {G.number_of_edges()}  removed per relation: {removed}", flush=True)

    out = pd.DataFrame({"tx_drug": [d for d, _ in edges], "tx_node": [n for _, n in edges]})
    for name, (G, _) in graphs.items():
        out[name] = score(p, G, di, dr)
    ref = pd.read_csv(STAGE2)
    assert (ref.tx_drug.astype(str).values == out.tx_drug.values).all() and \
        (ref.tx_node.astype(str).map(norm).values == out.tx_node.map(norm).values).all()
    err = np.abs(out["ctrl"].values - ref["txgnn_score"].values).max()
    assert err < 1e-4, f"unmasked control differs from stage 2 by {err}"
    print(f"control reproduces txgnn_scores.csv (max abs diff {err:.1e})", flush=True)

    flag = ref[["kg_indication", "kg_contra", "kg_offlabel"]].any(axis=1).values
    for name in ("weak", "strong"):
        d = out[name].values - out["ctrl"].values
        print(f"{name}: mean change on pairs WITH a direct KG edge {d[flag].mean():+.3f} (n={flag.sum()}), "
              f"WITHOUT {d[~flag].mean():+.3f} (n={(~flag).sum()})", flush=True)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT}", flush=True)

    # disease-only baseline: mean score of each disease node over the evaluated drugs
    nodes = sorted(set(di))
    inv = {v: k for k, v in dis_idx.items()}
    means = pd.DataFrame({"tx_node": [inv[i] for i in nodes]})
    t0 = time.time()
    for name in ("ctrl", "strong"):
        G, vals = graphs[name][0], []
        for k in range(0, len(nodes), CHUNK):
            chunk = np.array(nodes[k:k + CHUNK])
            s = score(p, G, np.repeat(chunk, len(eval_drugs)), np.tile(eval_drugs, len(chunk)))
            vals.extend(s.reshape(len(chunk), len(eval_drugs)).mean(axis=1))
            if k == 0:
                print(f"  first chunk {time.time() - t0:.1f}s ({len(nodes)//CHUNK + 1} chunks)", flush=True)
        means[f"dis_mean_{name}"] = vals
        print(f"{name}: disease means done ({time.time() - t0:.0f}s)", flush=True)
    means.to_csv(OUT_MEANS, index=False)
    print(f"wrote {OUT_MEANS}")


if __name__ == "__main__":
    main()
