"""Step 3: joint coverage = row has >=1 mapped target AND a mapped EFO disease.

Reads cache/uniprot_to_ensembl.csv (step 1) and cache/indication_map.parquet (step 2). Reports, by split
and by cumulative disease-mapping tier set, the share of rows covered, plus a loss waterfall that sums
to 100% of rows: no target annotation -> targets annotated but none mapped -> disease unmapped -> covered.
Writes coverage.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / "cache"

TIER_SETS = {
    "T1": ["t1"],
    "T1+T2a": ["t1", "t2a"],
    "strict (T1+T2a+T3)": ["t1", "t2a", "t3"],
    "all (T1+T2a+T2b+T3)": ["t1", "t2a", "t2b", "t3"],
}


def main():
    d = pd.read_parquet(ROOT / "data/datasets/ours_di.parquet")
    m = pd.read_csv(CACHE / "uniprot_to_ensembl.csv")
    mapped = set(m.accession)
    dm = pd.read_parquet(CACHE / "indication_map.parquet")

    d["n_annot"] = d.drug_targets.map(len)
    d["has_annot"] = d.n_annot > 0
    d["has_target"] = d.drug_targets.map(lambda l: any(a in mapped for a in l))
    d["mkey"] = d.mesh_indication.fillna("")
    d["ikey"] = d.icd_codes.map(lambda x: tuple(sorted(x)))
    dm["ikey"] = dm.icd_key.map(lambda x: tuple(x))
    dm["mkey"] = dm.mesh_key
    key = ["indication", "mkey", "ikey"]
    j = d.merge(dm[key + ["t1", "t2a", "t2b", "t3"]], on=key, how="left", validate="many_to_one")
    assert len(j) == len(d) and j.t1.notna().all(), "row/key join failed"
    for c in ("t1", "t2a", "t2b", "t3"):
        j[c + "_n"] = j[c].map(len)

    res = dict(rows=len(j), by_split_rows=j.split.value_counts().to_dict(), joint={}, waterfall={})
    assert res["by_split_rows"] == {"train": 11497, "test": 2637}, res["by_split_rows"]
    for name, cols in TIER_SETS.items():
        j["dis"] = sum(j[c + "_n"] for c in cols) > 0
        j["joint"] = j.has_target & j.dis
        res["joint"][name] = {
            "all": dict(rows=int(j.joint.sum()), frac=float(j.joint.mean())),
            **{s: dict(rows=int(g.joint.sum()), frac=float(g.joint.mean()), n=len(g))
               for s, g in j.groupby("split")},
            "disease_mapped_frac": float(j.dis.mean()),
        }
        wf = {}
        for s, g in [("all", j)] + list(j.groupby("split")):
            n = len(g)
            wf[s] = dict(
                no_target_annotation=float((~g.has_annot).sum() / n),
                annotated_none_mapped=float((g.has_annot & ~g.has_target).sum() / n),
                target_mapped_disease_unmapped=float((g.has_target & ~g.dis).sum() / n),
                covered=float(g.joint.sum() / n),
            )
            assert abs(sum(wf[s].values()) - 1) < 1e-9
        res["waterfall"][name] = wf
    # candidate (target, EFO) pairs per covered row, under the strict tier set
    cols = TIER_SETS["strict (T1+T2a+T3)"]
    j["dis"] = sum(j[c + "_n"] for c in cols) > 0
    cov = j[j.has_target & j.dis]
    res["strict_candidate_efo_per_row_median"] = float(
        cov.apply(lambda r: len(set(r.t1) | set(r.t2a) | set(r.t3)), axis=1).median())
    (HERE / "coverage.json").write_text(json.dumps(res, indent=2))
    for name, v in res["joint"].items():
        print(f"{name:24s} all {v['all']['frac']:.3f}  train {v['train']['frac']:.3f}  test {v['test']['frac']:.3f} "
              f"({v['test']['rows']}/{v['test']['n']})  disease_mapped {v['disease_mapped_frac']:.3f}")
    print("waterfall strict:", json.dumps(res["waterfall"]["strict (T1+T2a+T3)"], indent=1))
    print("median candidate EFO terms per covered row:", res["strict_candidate_efo_per_row_median"])


if __name__ == "__main__":
    main()
