"""Step 4: verify md5 and stream-extract the OT 18.12 pair table.

Keeps (ensembl_target, efo_disease, genetic_association, overall, is_direct, symbol, genetic_evidence_count).
The known_drug datatype is NOT extracted (ChEMBL indication evidence would leak labels), and `overall`
is kept only for reporting because it includes known_drug.
Writes cache/ot_18_12/pairs.parquet and pairs_summary.json.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
D = HERE / "cache/ot_18_12"
GZ = D / "18.12_association_data.json.gz"


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    want = (D / "18.12_association_data.json.gz.md5sum").read_text().split()[0]
    got = md5(GZ)
    assert got == want, f"md5 mismatch {got} != {want}"
    rows, n = [], 0
    with gzip.open(GZ, "rt") as f:
        for line in f:
            r = json.loads(line)
            t, e = r["id"].split("-", 1)
            dt = r["association_score"]["datatypes"]
            rows.append((t, e, dt.get("genetic_association", 0.0), r["association_score"]["overall"],
                         bool(r["is_direct"]), r["target"]["gene_info"]["symbol"],
                         r["evidence_count"]["datatypes"].get("genetic_association", 0.0)))
            n += 1
    df = pd.DataFrame(rows, columns=["ensembl_target", "efo_disease", "genetic_association", "overall",
                                     "is_direct", "symbol", "genetic_evidence_count"])
    df.to_parquet(D / "pairs.parquet")
    s = dict(md5=got, md5_ok=True, rows=n, targets=int(df.ensembl_target.nunique()),
             diseases=int(df.efo_disease.nunique()),
             nonzero_genetic_frac=float((df.genetic_association > 0).mean()),
             direct_frac=float(df.is_direct.mean()),
             nonzero_genetic_by_direct=df.groupby("is_direct").genetic_association.apply(lambda s: float((s > 0).mean())).to_dict())
    (HERE / "pairs_summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
