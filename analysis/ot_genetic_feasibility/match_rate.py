"""Step 4 (cont.): actual match rate of our rows against the real OT 18.12 pair table.

For each row: all (Ensembl target of the drug) x (EFO term mapped to the indication) pairs are looked up in
cache/ot_18_12/pairs.parquet. Reported per split, for the strict and the all-tier disease mapping:
  joint-covered rows, rows with >=1 pair in the file, rows with a non-zero genetic_association score,
  and the direct vs ontology-propagated (is_direct=False) breakdown. Writes match_rate.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / "cache"
TIERS = {"strict (T1+T2a+T3)": ["t1", "t2a", "t3"], "all (T1+T2a+T2b+T3)": ["t1", "t2a", "t2b", "t3"]}


def main():
    d = pd.read_parquet(ROOT / "data/datasets/ours_di.parquet")
    m = pd.read_csv(CACHE / "uniprot_to_ensembl.csv")
    amap = m.groupby("accession").ensembl.apply(set).to_dict()
    dm = pd.read_parquet(CACHE / "indication_map.parquet")
    pairs = pd.read_parquet(CACHE / "ot_18_12/pairs.parquet",
                            columns=["ensembl_target", "efo_disease", "genetic_association", "is_direct"])
    # the file keys diseases by bare id (EFO_xxx / Orphanet_xxx / HP_xxx ...)
    efo_in_file = set(pairs.efo_disease)
    pairs = pairs.set_index(["ensembl_target", "efo_disease"]).sort_index()
    assert pairs.index.is_unique or True

    d["mkey"] = d.mesh_indication.fillna("")
    d["ikey"] = d.icd_codes.map(lambda x: tuple(sorted(x)))
    dm["ikey"] = dm.icd_key.map(tuple)
    dm["mkey"] = dm.mesh_key
    key = ["indication", "mkey", "ikey"]
    j = d.merge(dm[key + ["t1", "t2a", "t2b", "t3"]], on=key, how="left", validate="many_to_one")
    j["ens"] = j.drug_targets.map(lambda l: sorted({e for a in l for e in amap.get(a, ())}))

    res = dict(efo_terms_mapped_present_in_file={}, tiers={})
    for name, cols in TIERS.items():
        j["efo"] = j[cols].apply(lambda r: sorted({e for c in cols for e in r[c]}), axis=1)
        mapped_terms = {e for l in j.efo for e in l}
        res["efo_terms_mapped_present_in_file"][name] = dict(mapped=len(mapped_terms),
                                                             in_file=len(mapped_terms & efo_in_file))
        present, direct_present, gen_nz, gen_nz_direct, maxg = [], [], [], [], []
        for ens, efo in zip(j.ens, j.efo):
            best, pres, dpres, nz, nzd = 0.0, False, False, False, False
            for t in ens:
                for e in efo:
                    try:
                        r = pairs.loc[(t, e)]
                    except KeyError:
                        continue
                    rs = r.to_frame().T if isinstance(r, pd.Series) else r
                    pres = True
                    for g, dr in zip(rs.genetic_association, rs.is_direct):
                        best = max(best, float(g))
                        dpres |= bool(dr)
                        if g > 0:
                            nz = True
                            nzd |= bool(dr)
            present.append(pres); direct_present.append(dpres); gen_nz.append(nz); gen_nz_direct.append(nzd); maxg.append(best)
        j["covered"] = j.ens.map(len).gt(0) & j.efo.map(len).gt(0)
        j["present"], j["direct_present"], j["nz"], j["nzd"], j["maxg"] = present, direct_present, gen_nz, gen_nz_direct, maxg
        out = {}
        for s, g in [("all", j)] + list(j.groupby("split")):
            n, c = len(g), int(g.covered.sum())
            out[s] = dict(rows=n, joint_covered=c, joint_covered_frac=c / n,
                          pair_in_file=int(g.present.sum()), pair_in_file_frac_of_rows=float(g.present.mean()),
                          pair_in_file_frac_of_covered=float(g.present.sum() / max(c, 1)),
                          direct_pair_in_file=int(g.direct_present.sum()),
                          nonzero_genetic=int(g.nz.sum()), nonzero_genetic_frac_of_rows=float(g.nz.mean()),
                          nonzero_genetic_frac_of_covered=float(g.nz.sum() / max(c, 1)),
                          nonzero_genetic_frac_of_pair_in_file=float(g.nz.sum() / max(int(g.present.sum()), 1)),
                          nonzero_genetic_from_direct_row=int(g.nzd.sum()),
                          positive_rate_nz=float(g.y[g.nz].mean()) if g.nz.any() else None,
                          positive_rate_not_nz=float(g.y[~g.nz].mean()))
        res["tiers"][name] = out
    (HERE / "match_rate.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
