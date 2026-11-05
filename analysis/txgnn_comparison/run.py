#!/usr/bin/env python3
"""Stage 3 of 3 — pooled within-drug concordance AUC: TxGNN vs our model on the same test pairs.

Question: when a drug has both an approved and a failed indication in the held-out test set, how
often does a model score the approved one higher — and does the pretrained TxGNN beat our
molecule+disease model on the pairs it can actually be asked about?

    uv run python analysis/txgnn_comparison/build_pairs.py                                # stage 1
    txgnn/.venv/bin/python analysis/txgnn_comparison/score_txgnn.py                       # stage 2
    uv run python analysis/txgnn_comparison/run.py                                        # stage 3

Models (all scored on identical pairs within each subset, eligibility re-applied per subset):
  ours         molecule+disease model, repro/models/molecule_disease.pkl
  prior        approval rate of the pair's ICD set in train rows (no drug information)
  txgnn_mean   TxGNN indication logit, mean over the TxGNN nodes the ICD set maps to   (primary)
  txgnn_max    same, max over nodes (optimistic: more nodes -> higher best score)       (sensitivity)
Our model needs no such aggregation (it encodes the whole ICD set at once); TxGNN scores one disease
node at a time, so a multi-node ICD set needs a rule. Pairs mapping to exactly ONE node need no rule
(max == mean) and are reported separately as covered_single_node.
Subsets: scan (all pairs; reproduces Table S7 basis) | covered (drug AND disease map to TxGNN) |
covered_no_kg_edge (also no drug-disease edge of any relation in TxGNN's KG for any mapped node) |
covered_single_node (+ _no_kg_edge) | covered by ICD-match tier.
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import cluster_bootstrap, per_drug_stats, pooled_auc  # noqa: E402

OUT = HERE / "results.csv"
KG = HERE.parent.parent / "txgnn" / "data" / "kg_directed.csv"
DRUG_DIS = ("indication", "contraindication", "off-label use")
MODELS = ["ours", "prior", "txgnn_mean", "txgnn_max",
          "txgnn_weak", "txgnn_strong", "txgnn_weak_max", "txgnn_strong_max",
          "txgnn_dis", "txgnn_dis_strong", "txgnn_resid", "txgnn_resid_strong",
          "xgb_B_strong", "xgb_A_strong", "xgb_C_strong", "xgb_B_ctrl", "xgb_A_ctrl", "xgb_C_ctrl", "xgb_own",
          "txgnn_w0_strong", "txgnn_w0_ctrl", "head_strong", "head_ctrl", "head_scratch_strong", "kg_degree_orig"]
DELTAS = [("txgnn_mean", "ours"), ("txgnn_mean", "prior"), ("ours", "prior"), ("txgnn_max", "ours"),
          ("txgnn_weak", "txgnn_mean"), ("txgnn_strong", "txgnn_mean"),
          ("txgnn_weak", "ours"), ("txgnn_strong", "ours"), ("txgnn_strong", "prior"),
          ("txgnn_strong_max", "ours"), ("txgnn_mean", "txgnn_dis"), ("txgnn_strong", "txgnn_dis_strong"),
          ("ours", "txgnn_dis"), ("txgnn_resid", "prior"), ("txgnn_resid_strong", "prior"),
          ("xgb_B_strong", "ours"), ("xgb_B_strong", "txgnn_strong"), ("xgb_B_strong", "prior"),
          ("xgb_B_strong", "xgb_C_strong"), ("xgb_B_strong", "xgb_own"), ("xgb_own", "ours"),
          ("xgb_B_ctrl", "ours"), ("xgb_B_ctrl", "txgnn_mean"), ("xgb_B_ctrl", "xgb_B_strong"),
          ("xgb_B_ctrl", "xgb_own"), ("xgb_own", "prior"),
          ("head_strong", "txgnn_w0_strong"), ("head_strong", "head_scratch_strong"), ("head_ctrl", "txgnn_w0_ctrl"),
          ("head_strong", "ours"), ("head_strong", "xgb_B_strong"), ("head_scratch_strong", "txgnn_w0_strong"),
          ("txgnn_w0_strong", "kg_degree_orig")]
# stage 5 (compat_vs_approval.py): B = approval head, A_k = compatibility head on negative draw k, A_matched_k
K_DRAWS = 10
COMPAT = ["head_approval"] + [f"head_compat_{k}" for k in range(K_DRAWS)] \
    + [f"head_compat_matched_{k}" for k in range(K_DRAWS)]
MODELS += COMPAT
DELTAS += [("head_approval", f"head_compat_{k}") for k in range(K_DRAWS)] \
    + [("head_approval", f"head_compat_matched_{k}") for k in range(K_DRAWS)] \
    + [(f"head_compat_{k}", "prior") for k in range(K_DRAWS)] + [("head_approval", "prior")] \
    + [(f"head_compat_{k}", "txgnn_w0_strong") for k in range(K_DRAWS)]
OUT_DRAWS = HERE / "compat_draws.csv"


def norm(i) -> str:
    s = str(i)
    return s[:-2] if s.endswith(".0") else s


def kg_neighbourhood():
    """disease -> adjacent diseases (disease_disease), drug -> diseases it has an indication/contra/off-label edge to."""
    kg = pd.read_csv(KG, usecols=["x_type", "x_id", "relation", "y_type", "y_id"], dtype=str)
    adj, drug_dis = collections.defaultdict(set), collections.defaultdict(set)
    dd = kg[kg.relation == "disease_disease"]
    for a, b in zip(dd.x_id.map(norm), dd.y_id.map(norm)):
        adj[a].add(b)
        adj[b].add(a)
    de = kg[(kg.x_type == "drug") & (kg.y_type == "disease") & kg.relation.isin(DRUG_DIS)]
    for d, n in zip(de.x_id, de.y_id.map(norm)):
        drug_dis[d].add(n)
    return adj, drug_dis


def load() -> pd.DataFrame:
    pairs = pd.read_csv(HERE / "pairs.csv", keep_default_na=False)
    sc = pd.read_csv(HERE / "txgnn_scores.csv", dtype={"tx_node": str})
    mk = pd.read_csv(HERE / "txgnn_scores_masked.csv", dtype={"tx_node": str})
    dm = pd.read_csv(HERE / "disease_means.csv", dtype={"tx_node": str}).set_index("tx_node")
    kg = sc.assign(kg_any=sc[["kg_indication", "kg_contra", "kg_offlabel"]].any(axis=1),
                   weak=mk["weak"], strong=mk["strong"])
    adj, drug_dis = kg_neighbourhood()
    rows = []
    for r in pairs.itertuples():
        row = r._asdict()
        row.pop("Index")
        covered = bool(r.tx_drug and r.tx_nodes)
        row["covered"] = covered
        if covered:
            nodes = r.tx_nodes.split("|")
            sub = kg[(kg.tx_drug == r.tx_drug) & kg.tx_node.isin(nodes)]
            mine = drug_dis.get(r.tx_drug, set())
            row.update(txgnn_max=sub.txgnn_score.max(), txgnn_mean=sub.txgnn_score.mean(),
                       txgnn_weak=sub.weak.mean(), txgnn_strong=sub.strong.mean(),
                       txgnn_weak_max=sub.weak.max(), txgnn_strong_max=sub.strong.max(),
                       txgnn_dis=dm.loc[nodes, "dis_mean_ctrl"].mean(),
                       txgnn_dis_strong=dm.loc[nodes, "dis_mean_strong"].mean(),
                       kg_any=bool(sub.kg_any.any()), kg_indication=bool(sub.kg_indication.any()),
                       kg_sibling=any(m in mine for n in nodes for m in adj.get(n, ())),
                       kg_drug_has_edges=bool(mine), n_nodes=len(sub))
            row["txgnn_resid"] = row["txgnn_mean"] - row["txgnn_dis"]
            row["txgnn_resid_strong"] = row["txgnn_strong"] - row["txgnn_dis_strong"]
        rows.append(row)
    out = pd.DataFrame(rows)
    xs = HERE / "xgb_scores.csv"
    if xs.exists():                                   # stage 4 (xgb_on_embeddings.py), keyed on (drug, ICD set)
        x = pd.read_csv(xs, keep_default_na=False)
        out = out.merge(x, on=["drug", "icd_key"], how="left")
    hs = HERE / "head_scores.csv"
    if hs.exists():                                   # stage 4e (finetune_head.py), keyed on (drug, ICD set)
        out = out.merge(pd.read_csv(hs, keep_default_na=False), on=["drug", "icd_key"], how="left")
    cs = HERE / "compat_scores.csv"
    if cs.exists():                                   # stage 5 (compat_vs_approval.py), keyed on (drug, ICD set)
        out = out.merge(pd.read_csv(cs, keep_default_na=False), on=["drug", "icd_key"], how="left")
    return out


def evaluate(df: pd.DataFrame, name: str, rows: list) -> None:
    present = [m for m in MODELS if m in df and df[m].notna().all()]
    stats = per_drug_stats(df, present)
    if stats.empty:
        return
    models = [m for m in MODELS if f"conc:{m}" in stats]

    def stat_fn(s):
        a = {m: pooled_auc(s, m) for m in models}
        out = dict(a)
        for x, y in DELTAS:
            if x in a and y in a:
                out[f"{x}-{y}"] = a[x] - a[y]
        return out

    point, ci = stat_fn(stats), cluster_bootstrap(stats, stat_fn)
    for k, v in point.items():
        rows.append({"subset": name, "metric": k, "auc": v, "ci_lo": ci[k][0], "ci_hi": ci[k][1],
                     "n_drugs": len(stats), "n_pairs": int(stats["pairs"].sum())})


def main() -> None:
    df = load()
    cov = df[df["covered"]].copy()
    flags = ["kg_any", "kg_indication", "kg_sibling", "kg_drug_has_edges"]
    cov[flags] = cov[flags].astype(bool)
    rows: list = []
    evaluate(df, "scan_all_pairs", rows)
    evaluate(cov, "covered", rows)
    evaluate(cov[~cov["kg_any"]], "covered_no_kg_edge", rows)
    evaluate(cov[~cov["kg_indication"]], "covered_no_kg_indication_edge", rows)
    clean = cov[~cov["kg_any"] & ~cov["kg_sibling"]]       # no direct edge, no adjacent-disease edge
    evaluate(clean, "covered_no_direct_or_sibling_edge", rows)
    evaluate(cov[~cov["kg_drug_has_edges"]], "covered_drug_has_no_kg_edges", rows)
    one = cov[cov["n_nodes"] == 1]                      # no aggregation needed: max == mean
    evaluate(one, "covered_single_node", rows)
    evaluate(one[~one["kg_any"]], "covered_single_node_no_kg_edge", rows)
    evaluate(one[~one["kg_any"] & ~one["kg_sibling"]], "covered_single_node_no_direct_or_sibling_edge", rows)
    for tier in ("exact", "sub5", "cat3"):
        evaluate(cov[cov["map_tier"] == tier], f"covered_tier_{tier}", rows)

    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)
    if "head_approval" in set(res.metric):            # one row per draw x subset x comparison
        rx = res.metric.str.extract(r"^(head_approval-head_compat(?:_matched)?|head_compat(?:_matched)?)_(\d+)(?:-(.*))?$")
        d = res[rx[0].notna()].assign(comparison=(rx[0] + rx[2].fillna("").radd("-").where(rx[2].notna(), ""))[rx[0].notna()],
                                      draw=rx[1][rx[0].notna()].astype(int))
        d.to_csv(OUT_DRAWS, index=False)
    pd.set_option("display.width", 200)
    for subset, g in res.groupby("subset", sort=False):
        print(f"\n[{subset}]  {g.n_drugs.iloc[0]} drugs, {g.n_pairs.iloc[0]} pairs")
        for r in g.itertuples():
            print(f"  {r.metric:<22s} {r.auc:+.3f}  [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
