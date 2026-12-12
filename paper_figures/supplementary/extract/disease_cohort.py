#!/usr/bin/env python3
"""Supplementary-text numbers: disease-prioritization cohort construction and TxGNN coverage.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/extract/disease_cohort.py [OUT_DIR]

Counts only; no statistic is recomputed. Sources:
- `analysis/txgnn_cv/cache/pairs.parquet`: every (DrugBank drug, ICD set) pair of the 14,134-program modelling set,
  its TxGNN disease-node mapping tier and coverage, and the conflicting-duplicate flag;
- `analysis/txgnn_cv/oof_full.parquet`: which covered pairs received a TxGNN weak-mask score (drug design);
- `paper_figures/fig4_topk_approval_rate/run.py:load()`: the final Fig 4 cohort (512 drugs, 5,013 pairs per repeat);

Writes disease_cohort_attrition.csv, disease_cohort_mapping.csv (all pairs and, separately, the 5,013-pair Fig 4
evaluation cohort) and disease_cohort_list_lengths.csv to OUT_DIR/_work/extract (internal).
"""
from __future__ import annotations

import importlib.util
import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
TXCV = REPO / "analysis" / "txgnn_cv"
_spec = importlib.util.spec_from_file_location("fig4run", REPO / "paper_figures/fig4_topk_approval_rate/run.py")
fig4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fig4)


def main(out: Path) -> None:
    pairs = pd.read_parquet(TXCV / "cache" / "pairs.parquet")
    oof = pd.read_parquet(TXCV / "oof_full.parquet")
    d0 = oof[(oof["design"] == "drug") & (oof["repeat"] == 0)]
    scored = d0[d0["covered"].astype(bool) & d0["txgnn_weak"].notna()][["drugbank_id", "key"]]
    cohort = fig4.load()
    r0 = cohort[cohort["repeat"] == 0]
    assert (r0["drug"].nunique(), len(r0)) == (fig4.EXPECT["drugs"], fig4.EXPECT["pairs"])

    def step(name, df, source):
        return {"stage": name, "pairs": len(df), "drugs": df["drugbank_id"].nunique() if "drugbank_id" in df
                else df["drug"].nunique(), "approved_pairs": int(df["label"].sum()) if "label" in df else None,
                "source": source}

    cov = pairs[pairs["covered"].astype(bool)]
    nonconf = cov[~cov["conflict"].astype(bool)]
    sc = nonconf.merge(scored, on=["drugbank_id", "key"], how="inner")
    rows = [
        {"stage": "Modelling-set programs (all splits)", "pairs": 14_134, "drugs": None, "approved_pairs": 2_469,
         "source": "repro/data (programs, not pairs)"},
        {"stage": "Programs whose drug maps to DrugBank", "pairs": int(pairs["n_rows"].sum()), "drugs": None,
         "approved_pairs": None, "source": "txgnn_cv pairs.parquet (n_rows)"},
        step("(DrugBank drug, ICD set) pairs", pairs, "txgnn_cv pairs.parquet"),
        step("Pairs whose drug is a TxGNN knowledge-graph node", pairs[pairs["tx_drug"] != ""], "pairs.tx_drug"),
        step("... and whose ICD set maps to a TxGNN disease node (covered)", cov, "pairs.covered"),
        step("Covered pairs without conflicting duplicate labels", nonconf, "pairs.conflict"),
        step("... with a TxGNN weak-mask score", sc, "oof_full.parquet (design = drug)"),
        {**step("Drugs with >=1 approved and >=1 failed candidate (Fig 4 cohort)", r0, "fig4 run.load(), repeat 0"),
         "drugs": r0["drug"].nunique()},
    ]
    attr = pd.DataFrame(rows)
    attr["approval_rate"] = attr["approved_pairs"] / attr["pairs"]
    attr.loc[0, "approval_rate"] = 2_469 / 14_134

    tier = (pairs.assign(map_tier=pairs["map_tier"].replace("", "not mapped"))
            .groupby("map_tier").agg(pairs=("key", "size"), covered=("covered", "sum")).reset_index())
    # analysis/txgnn_comparison/build_pairs.py:map_disease: most specific tier with any ICD10 -> MONDO -> node hit
    tier["note"] = tier["map_tier"].map({"exact": "full ICD-10 code matches a MONDO-referenced TxGNN disease node",
                                         "sub5": "first 5 characters of an ICD-10 code match",
                                         "cat3": "3-character ICD-10 category matches",
                                         "not mapped": "no TxGNN disease node at any tier"})
    conflict = pd.DataFrame([{"map_tier": "conflicting duplicate labels (all pairs)",
                              "pairs": int(pairs["conflict"].sum()), "covered": int(cov["conflict"].sum()),
                              "note": "excluded from evaluation, kept in training"}])
    tier = pd.concat([tier.assign(scope="all pairs"), conflict.assign(scope="all pairs")], ignore_index=True)
    # tiers of the evaluation cohort itself (repeat 0 = the 5,013 pairs)
    ev = r0.merge(pairs[["drugbank_id", "key", "map_tier"]], left_on=["drug", "key"],
                  right_on=["drugbank_id", "key"], how="left", validate="one_to_one")
    assert ev["map_tier"].notna().all() and len(ev) == fig4.EXPECT["pairs"]
    ev_t = (ev.groupby("map_tier").agg(pairs=("key", "size"), drugs=("drug", "nunique"),
                                       approved_pairs=("label", "sum")).reset_index())
    assert ev_t["pairs"].sum() == fig4.EXPECT["pairs"] and "" not in set(ev_t["map_tier"])
    ev_t["note"] = ev_t["map_tier"].map(dict(zip(tier["map_tier"], tier["note"])))
    tier = pd.concat([tier, ev_t.assign(scope="Fig 4 evaluation cohort (5,013 pairs)")], ignore_index=True)

    n = r0.groupby("drug").size()
    lengths = pd.DataFrame([
        {"quantity": "candidates per drug, median", "value": float(n.median())},
        {"quantity": "candidates per drug, min", "value": int(n.min())},
        {"quantity": "candidates per drug, max", "value": int(n.max())},
        {"quantity": "pair approval rate", "value": float(r0["label"].mean())},
        {"quantity": "CV design", "value": "10 folds x 5 repeats, whole drugs held out (txgnn_cv design 'drug')"},
    ])

    tn = out / "_work" / "extract"
    tn.mkdir(parents=True, exist_ok=True)
    attr.to_csv(tn / "disease_cohort_attrition.csv", index=False)
    tier.to_csv(tn / "disease_cohort_mapping.csv", index=False)
    lengths.to_csv(tn / "disease_cohort_list_lengths.csv", index=False)
    print(attr.to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
