#!/usr/bin/env python3
"""Stage 4d — inputs of TxGNN's DistMult indication head, for fine-tuning that head on our labels.

Runs in the isolated TxGNN environment:

    txgnn/.venv/bin/python analysis/txgnn_comparison/export_head.py

TxGNN's indication score is  sum_k z_disease[k] * w0[k] * h_drug[k]  (model.py DistMultPredictor.apply_edges),
where z_disease is the disease embedding AFTER the prototype step (agg_measure='rarity') and w0 is the
('disease','rev_indication','drug') row of model.w_rels. The cached emb_*.npz are pre-prototype, so they cannot
reproduce the score; this script captures z_disease by wrapping pred.apply_edges (no vendor edits).

Graphs: ctrl (unmasked) and strong (every drug-disease edge of every dataset drug in TxGNN removed, as in
embed_txgnn.py). As in score_txgnn_masked.score(), message passing runs on the masked graph and the prototype
step's key set / degrees / similarity matrix come from the original graph.

Checks (assert): ctrl reconstruction == txgnn_scores.csv; strong graph has no drug-disease edge of any masked drug;
the edge types the similarity profiles are built from (disease_disease, rev_disease_protein) are identical in the
strong graph, so the mask cannot change the prototype similarity matrix.
Output: cache/head_{ctrl,strong}.npz (git-ignored).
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
sys.path.insert(0, str(HERE))
from score_txgnn_masked import ETYPES, norm, remove_edges  # noqa: E402
from txgnn_infer import RELATION, Predictor  # noqa: E402

CACHE = HERE / "cache"
ET = ("disease", RELATION, "drug")
PROFILE_ETYPES = ("disease_disease", "rev_disease_protein")    # model.py: sim_measure='all_nodes_profile'


def head_inputs(p, G, dis_nodes: np.ndarray) -> tuple:
    """(h_drug [all drugs], z_disease [dis_nodes]) — message passing on G, prototype step on the original p.G."""
    m = p.model
    captured = {}
    orig = m.pred.apply_edges

    def capture(edges):
        if edges._etype == ET:
            captured["z"] = edges.src["h"].clone()
        return orig(edges)

    g_eval = dgl.heterograph({ET: (torch.as_tensor(dis_nodes), torch.zeros(len(dis_nodes), dtype=torch.int64))},
                             num_nodes_dict={t: p.G.number_of_nodes(t) for t in p.G.ntypes})
    with torch.no_grad(), G.local_scope():
        inp = {nt: G.nodes[nt].data["inp"] for nt in G.ntypes}
        h = {k: torch.nn.functional.leaky_relu(v) for k, v in m.layer1(G, inp).items()}
        h = m.layer2(G, h)
        h_drug = h["drug"].clone()                      # the prototype step only rewrites disease rows
        m.pred.apply_edges = capture
        try:
            m.pred(g_eval, p.G, h, False, mode="train_neg")
        finally:
            del m.pred.apply_edges                      # restore the class method
    src, _ = g_eval.edges(etype=ET)
    assert (src.numpy() == dis_nodes).all(), "eval-graph edge order changed"
    return h_drug.numpy(), captured["z"].numpy()


def main() -> None:
    rows = pd.read_csv(HERE / "xgb_rows.csv", keep_default_na=False)
    p = Predictor()
    assert p.mapping_check == "ok", p.mapping_check
    drug_idx = {norm(v): int(k) for k, v in p.idx2id["drug"].items()}
    dis_idx = {norm(v): int(k) for k, v in p.idx2id["disease"].items()}
    n_dis = p.G.number_of_nodes("disease")
    w0 = p.model.w_rels[p.model.pred.rel2idx[ET]].detach().numpy().copy()

    need = {n for s in rows.tx_nodes if s for n in s.split("|")}
    # compat_vs_approval.py (Model A): TxGNN's 'fix_dst' negative pool = every disease with >= 1 indication edge,
    # which also contains every indication-positive node
    pool = torch.where(p.G.out_degrees(etype=ET) != 0)[0].numpy()
    pool_ids = np.array(sorted(norm(p.idx2id["disease"][int(i)]) for i in pool))
    need |= set(pool_ids)
    need = sorted(need, key=lambda x: dis_idx[x])
    dis_nodes = np.array([dis_idx[n] for n in need], dtype=np.int64)
    n_keys = int((p.G.out_degrees(etype=ET) != 0).sum())
    assert len(dis_nodes) != n_keys, "query count == key count would trigger TxGNN's training branch"
    deg = p.G.out_degrees(etype=ET).numpy()[dis_nodes]
    print(f"{len(dis_nodes)} disease nodes to export ({n_keys} prototype keys)", flush=True)

    mask_drugs = np.array(sorted({drug_idx[d] for d in rows.tx_drug if d}))
    G_strong, removed = remove_edges(p.G, n_dis, drugs=mask_drugs)
    print(f"strong mask: {len(mask_drugs)} drugs, removed per relation {removed}", flush=True)

    # leakage checks on the strong graph
    for et in ETYPES:
        a, b = (t.numpy() for t in G_strong.edges(etype=et))
        left = np.isin(a if et[0] == "drug" else b, mask_drugs).sum()
        assert left == 0, f"{left} {et[1]} edges of masked drugs survive"
    for rel in PROFILE_ETYPES:
        e0 = np.stack([t.numpy() for t in p.G.edges(etype=rel)])
        e1 = np.stack([t.numpy() for t in G_strong.edges(etype=rel)])
        assert e0.shape == e1.shape and (e0 == e1).all(), f"{rel} edges changed by the mask"
    print("leakage checks ok: no masked drug-disease edges; similarity-profile edge types unchanged", flush=True)

    CACHE.mkdir(exist_ok=True)
    drug_ids = np.array([norm(p.idx2id["drug"][i]) for i in range(p.G.number_of_nodes("drug"))])
    for name, G in (("ctrl", p.G), ("strong", G_strong)):
        t0 = time.time()
        h_drug, z = head_inputs(p, G, dis_nodes)
        np.savez(CACHE / f"head_{name}.npz", drug_ids=drug_ids, drug=h_drug, dis_ids=np.array(need), dis=z,
                 w0=w0, dis_deg_orig=deg, pool_ids=pool_ids)
        print(f"{name}: drug {h_drug.shape} disease {z.shape}  ({time.time() - t0:.0f}s)", flush=True)

        prev = CACHE / f"head_{name}.prev.npz"          # adding query nodes must not change existing nodes' z
        if prev.exists():
            pz = np.load(prev)
            zi = {n: i for i, n in enumerate(need)}
            err = np.abs(z[[zi[n] for n in pz["dis_ids"]]] - pz["dis"]).max()
            assert err < 1e-5, f"z of previously exported nodes changed by {err}"
            assert np.abs(h_drug - pz["drug"]).max() < 1e-5
            print(f"  previously exported nodes unchanged (max abs diff {err:.1e})", flush=True)

        if name == "ctrl":                              # fidelity: reconstruct stage-2 scores
            ref = pd.read_csv(HERE / "txgnn_scores.csv", dtype={"tx_node": str})
            zi = {n: i for i, n in enumerate(need)}
            d = h_drug[[drug_idx[x] for x in ref.tx_drug]]
            e = z[[zi[norm(x)] for x in ref.tx_node]]
            err = np.abs((d * e) @ w0 - ref.txgnn_score.values).max()
            assert err < 1e-3, f"ctrl reconstruction differs from txgnn_scores.csv by {err}"
            print(f"  ctrl reconstruction matches txgnn_scores.csv (max abs diff {err:.1e})", flush=True)
        else:
            ref = np.load(CACHE / "emb_strong.npz")
            assert (ref["drug_ids"] == drug_ids).all()
            err = np.abs(ref["drug"] - h_drug).max()
            assert err < 1e-4, f"strong drug embeddings differ from emb_strong.npz by {err}"
            print(f"  strong drug embeddings match emb_strong.npz (max abs diff {err:.1e})", flush=True)


if __name__ == "__main__":
    main()
