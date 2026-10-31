#!/usr/bin/env python3
"""Stage 1 of 3 — build the test (drug, indication) pairs, score them with our model, map to TxGNN.

Pairs follow drug_disease_scan.py --eval-test exactly: held-out test rows, one row per
(DrugBank drug, ICD-code-set), so the pooled within-drug AUC is the Table-S7 basis
(208 mixed-outcome drugs / 1,644 pairs).

Per pair this writes: our model's calibrated probability, a disease-prior baseline (approval rate of
the same ICD set in train rows only — no drug information), and the TxGNN nodes the pair maps to.

  drug     exact DrugBank id == TxGNN drug node id
  disease  ICD-10 -> MONDO via TxGNN's own mondo_references.csv, then MONDO -> TxGNN disease node(s).
           Per ICD set, the most specific tier with any hit wins: exact code, then the code cut to
           5 chars (C83.37 -> C83.3), then to 3 chars (C83). No node-count cap; nodes are
           aggregated downstream (max primary, mean sensitivity).

    DSM_ARTIFACT defaults to repro/models/molecule_disease.pkl (byte-identical to the model in
    drug-approval-forecasting/models; that repo is never touched).

    uv run python analysis/txgnn_comparison/build_pairs.py
"""

from __future__ import annotations

import collections
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DSM_ARTIFACT", "repro/models/molecule_disease.pkl")

from drug_disease_scan import BASE_PRIOR, _key, build_grid, make_scorer, paired_metrics  # noqa: E402
from dsm.datasets import materialize  # noqa: E402
from dsm.experiments import DATASETS  # noqa: E402
from dsm.serve import load_predictor  # noqa: E402

TXGNN = REPO / "txgnn"
OUT = HERE / "pairs.csv"
EXPECT = {"auc": 0.713, "groups": 208, "pairs": 1644}   # scan output for this model (checked below)


def txgnn_maps():
    node = pd.read_csv(TXGNN / "data" / "node.csv", sep="\t", quotechar='"', dtype=str)
    drugs = set(node.loc[node.node_type == "drug", "node_id"])
    dis = node.loc[node.node_type == "disease", "node_id"]
    mondo2nodes: dict[str, set] = collections.defaultdict(set)
    for nid in dis:                      # grouped nodes are '_'-joined MONDO numbers
        for m in nid.split("_"):
            mondo2nodes[m.lstrip("0") or "0"].add(nid)
    ref = pd.read_csv(TXGNN / "vendor" / "TxGNN" / "txgnn" / "data_splits" / "mondo_references.csv", dtype=str)
    ref = ref[ref.ontology == "ICD10"]
    code2nodes: dict[str, set] = collections.defaultdict(set)
    for code, m in zip(ref.ontology_id, ref.mondo_id):
        code2nodes[code.upper()] |= mondo2nodes.get(m.lstrip("0") or "0", set())
    return drugs, code2nodes


def map_disease(key, code2nodes):
    """Most specific tier with any hit -> (sorted node ids, tier)."""
    for tier, cut in (("exact", None), ("sub5", 5), ("cat3", 3)):
        hit: set = set()
        for c in key:
            c = c.upper()
            hit |= code2nodes.get(c if cut is None else c[:cut], set())
        if hit:
            return sorted(hit), tier
    return [], ""


def main() -> None:
    art = load_predictor()
    df = pd.read_parquet(materialize(DATASETS["ours_di"]))
    grid = build_grid(df)
    key2idx = {k: i for i, k in enumerate(grid["key"])}
    score_smiles = make_scorer(art, grid)

    # disease prior from non-test rows only (smoothed toward the global rate, like the grid's `base`)
    trn = df[df["split"] != "test"].assign(_k=lambda d: d["icd_codes"].map(_key))
    g_rate = float(trn["label"].mean())
    agg = trn.groupby("_k")["label"].agg(["sum", "count"])
    prior = ((agg["sum"] + BASE_PRIOR * g_rate) / (agg["count"] + BASE_PRIOR)).to_dict()

    drugs_tx, code2nodes = txgnn_maps()
    rows, mols = [], []
    for dbid, g in df[df["split"] == "test"].groupby("drugbank_id"):
        sm = g.iloc[0]["smiles"]
        if not len(sm):
            continue
        a = pd.DataFrame({"indication": g["indication"].astype(str).values,
                          "key": g["icd_codes"].map(_key).values,
                          "label": g["label"].astype(int).values}).drop_duplicates("key")
        pred = score_smiles(list(sm))
        mols.append({"actuals": a, "score": pred})
        for r in a.itertuples():
            j = key2idx.get(r.key)
            if j is None:
                continue
            nodes, tier = map_disease(r.key, code2nodes)
            rows.append({"drug": dbid, "drug_name": str(g.iloc[0]["drug_name"]),
                         "indication": r.indication, "icd_key": ";".join(r.key), "label": r.label,
                         "ours": float(pred[j]),
                         "prior": float(prior.get(r.key, g_rate)),
                         "tx_drug": dbid if dbid in drugs_tx else "",
                         "tx_nodes": "|".join(nodes), "map_tier": tier})

    # the pair set must reproduce the scan's published basis before anything is compared to it
    auc, ng, npairs = paired_metrics(mols, grid)["drug"]
    print(f"our model, scan basis: within-drug AUC={auc:.3f}  ({ng} drugs, {npairs} pairs)")
    assert (round(auc, 3), ng, npairs) == (EXPECT["auc"], EXPECT["groups"], EXPECT["pairs"]), \
        f"pair set does not reproduce the scan ({EXPECT})"

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    ok_d, ok_s = out["tx_drug"].ne(""), out["tx_nodes"].ne("")
    print(f"pairs={len(out)}  drug in TxGNN={ok_d.sum()}  disease mapped={ok_s.sum()}  both={(ok_d & ok_s).sum()}")
    print("map tiers:", out.loc[ok_s, "map_tier"].value_counts().to_dict())
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
