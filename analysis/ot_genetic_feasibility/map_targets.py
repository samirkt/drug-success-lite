"""Step 1: map drug_targets (UniProt accessions) to Ensembl gene IDs.

Uses the UniProt ID-mapping service (UniProtKB_AC-ID -> Ensembl, gene-level IDs) on the unique
accessions only. Accessions that already look like Ensembl gene IDs are kept as-is. One-to-many
mappings are kept in full. Writes cache/uniprot_to_ensembl.csv and target_mapping.json.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / "cache"
API = "https://rest.uniprot.org"
UA = {"User-Agent": "curl/8.0"}
ENSG = re.compile(r"^ENSG\d{11}$")


def _req(url, data=None):
    r = urllib.request.Request(url, data=data, headers=UA)
    return urllib.request.urlopen(r, timeout=120)


def idmap(ids: list[str]) -> pd.DataFrame:
    body = urllib.parse.urlencode(
        {"from": "UniProtKB_AC-ID", "to": "Ensembl", "ids": ",".join(ids)}
    ).encode()
    job = json.load(_req(f"{API}/idmapping/run", body))["jobId"]
    while True:
        st = json.load(_req(f"{API}/idmapping/status/{job}"))
        if "results" in st or st.get("jobStatus") == "FINISHED":
            break
        if st.get("jobStatus") in ("ERROR", "FAILED"):
            raise RuntimeError(st)
        time.sleep(2)
    rows, url = [], f"{API}/idmapping/results/{job}?size=500"
    while url:
        resp = _req(url)
        page = json.load(resp)
        rows += [(x["from"], x["to"]) for x in page["results"]]
        link = resp.headers.get("Link", "")
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return pd.DataFrame(rows, columns=["accession", "ensembl"])


def main():
    d = pd.read_parquet(ROOT / "data/datasets/ours_di.parquet")
    acc = sorted({a for l in d.drug_targets for a in l})
    already = [a for a in acc if ENSG.match(a)]
    todo = [a for a in acc if not ENSG.match(a)]
    CACHE.mkdir(exist_ok=True)
    out = CACHE / "uniprot_to_ensembl.csv"
    m = idmap(todo)
    # UniProt returns transcript/gene mixed IDs depending on the entry; keep gene IDs only, strip versions
    m["ensembl"] = m.ensembl.str.replace(r"\.\d+$", "", regex=True)
    m = m[m.ensembl.str.match(ENSG)].drop_duplicates()
    m = pd.concat([m, pd.DataFrame({"accession": already, "ensembl": already})])
    m.to_csv(out, index=False)

    mapped = set(m.accession)
    unmapped = [a for a in acc if a not in mapped]
    amap = m.groupby("accession").ensembl.apply(set).to_dict()

    ann = d.drug_targets.map(len) > 0
    d["n_mapped"] = d.drug_targets.map(lambda l: sum(a in mapped for a in l))
    d["has_mapped"] = d.n_mapped > 0
    per_drug = d.groupby("drugbank_id").agg(annot=("drug_targets", lambda s: any(len(x) for x in s)),
                                            mapped=("has_mapped", "max"))
    res = dict(
        mapping_source="UniProt ID-mapping UniProtKB_AC-ID -> Ensembl (gene IDs)",
        retrieved=str(date.today()),
        unique_accessions=len(acc),
        accessions_already_ensembl=already,
        accessions_mapped=len(mapped),
        accessions_unmapped=len(unmapped),
        multi_map_rate=float(sum(len(v) > 1 for v in amap.values()) / max(len(amap), 1)),
        drugs=int(len(per_drug)),
        drugs_no_annotation_frac=float(1 - per_drug.annot.mean()),
        drugs_with_mapped_frac=float(per_drug.mapped.mean()),
        annotated_drugs_none_mapped_frac=float(1 - per_drug[per_drug.annot].mapped.mean()),
        rows_no_annotation_frac=float(1 - ann.mean()),
        rows_with_mapped_frac=float(d.has_mapped.mean()),
        rows_with_mapped_frac_by_split=d.groupby("split").has_mapped.mean().to_dict(),
        unmapped_accessions=unmapped,
    )
    (HERE / "target_mapping.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "unmapped_accessions"}, indent=2))
    print("unmapped sample:", unmapped[:15])


if __name__ == "__main__":
    main()
