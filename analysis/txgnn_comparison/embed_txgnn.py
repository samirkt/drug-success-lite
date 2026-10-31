#!/usr/bin/env python3
"""Stage 4b — final-layer TxGNN node embeddings (drug, disease) on the unmasked and strong-masked graph.

Runs in the isolated TxGNN environment:

    txgnn/.venv/bin/python analysis/txgnn_comparison/embed_txgnn.py

One forward pass of the two relational layers (the `h` the DistMult head scores from). The unmasked
embeddings are checked against the authors' saved node_emb.pkl when the bundle is available. The strong
graph removes every drug-disease edge (indication / contraindication / off-label, and reverses) of every
dataset drug that exists in TxGNN, train and test, so no embedding carries a known indication of a drug it
is later asked about. Output: cache/emb_{ctrl,strong}.npz (git-ignored).
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
TXGNN = HERE.parent.parent / "txgnn"
sys.path.insert(0, str(TXGNN))
sys.path.insert(0, str(HERE))
from score_txgnn_masked import norm, remove_edges  # noqa: E402
from txgnn_infer import Predictor  # noqa: E402

CACHE = HERE / "cache"
BUNDLE_EMB = Path("/private/tmp/claude-501/-Users-samirtownsley-Documents-projects-drug-success-lite-txgnn/"
                  "dca622a2-e153-4d0b-a14a-71ec9e967d61/scratchpad/bundle/TxGNNExplorer/node_emb.pkl")


def embed(p, G) -> dict:
    m = p.model
    with torch.no_grad(), G.local_scope():
        inp = {nt: G.nodes[nt].data["inp"] for nt in G.ntypes}
        h = {k: torch.nn.functional.leaky_relu(v) for k, v in m.layer1(G, inp).items()}
        h = m.layer2(G, h)
    return {k: v.numpy().astype(np.float32) for k, v in h.items()}


def main() -> None:
    rows = pd.read_csv(HERE / "xgb_rows.csv", keep_default_na=False)
    p = Predictor()
    assert p.mapping_check == "ok", p.mapping_check
    drug_idx = {norm(v): int(k) for k, v in p.idx2id["drug"].items()}
    mask_drugs = np.array(sorted({drug_idx[d] for d in rows.tx_drug if d}))
    n_dis = p.G.number_of_nodes("disease")
    G_strong, removed = remove_edges(p.G, n_dis, drugs=mask_drugs)
    print(f"strong mask: {len(mask_drugs)} drugs, removed per relation {removed}", flush=True)

    CACHE.mkdir(exist_ok=True)
    ids = {k: [norm(p.idx2id[k][i]) for i in range(p.G.number_of_nodes(k))] for k in ("drug", "disease")}
    for name, G in (("ctrl", p.G), ("strong", G_strong)):
        h = embed(p, G)
        np.savez(CACHE / f"emb_{name}.npz", drug_ids=np.array(ids["drug"]), drug=h["drug"],
                 dis_ids=np.array(ids["disease"]), dis=h["disease"])
        print(f"{name}: drug {h['drug'].shape} disease {h['disease'].shape}", flush=True)
        if name == "ctrl" and BUNDLE_EMB.exists():
            ref = pickle.load(open(BUNDLE_EMB, "rb"))
            for k in ("drug", "disease"):
                r = np.asarray(ref[k].detach().cpu() if hasattr(ref[k], "detach") else ref[k])
                print(f"  vs authors' node_emb.pkl [{k}]: max abs diff {np.abs(r - h[k]).max():.1e}", flush=True)


if __name__ == "__main__":
    main()
