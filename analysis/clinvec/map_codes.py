"""Step 2: exact-match coverage of our ICD-10 codes against ClinVec ICD-10-CM.

    uv run python analysis/clinvec/map_codes.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from clinvec_lookup import CACHE, DATASET, load_clinvec, norm

OUT = Path(__file__).parent


def main() -> None:
    index, emb = load_clinvec()
    df = pd.read_parquet(DATASET, columns=["example_id", "split", "label", "indication", "icd_codes"])
    df["disease"] = df["icd_codes"].map(lambda l: "|".join(sorted({norm(c) for c in l})))
    df["n_codes"] = df["icd_codes"].map(lambda l: len({norm(c) for c in l}))
    df["n_matched"] = df["icd_codes"].map(lambda l: len({norm(c) for c in l if norm(c) in index}))
    df["covered"] = df["n_matched"] > 0
    df["fully_covered"] = df["n_matched"] == df["n_codes"]
    train = df[df.split != "test"]; test = df[df.split == "test"]

    all_codes = sorted({norm(c) for l in df["icd_codes"] for c in l})
    unm = pd.DataFrame({"code": all_codes})
    unm["matched"] = unm["code"].isin(index)
    cnt = df.explode("icd_codes").assign(code=lambda d: d["icd_codes"].map(norm)).groupby("code")["example_id"].nunique()
    unm["n_pairs"] = unm["code"].map(cnt)
    unm[~unm.matched].sort_values("n_pairs", ascending=False).drop(columns="matched").to_csv(OUT / "unmatched_codes.csv", index=False)

    def pct(m): return float(m.mean())
    dis = df.drop_duplicates("disease")
    cov = {
        "clinvec_icd10cm_codes": len(index), "clinvec_dim": int(emb.shape[1]),
        "our_unique_codes": len(all_codes), "codes_matched": int(unm.matched.sum()),
        "codes_matched_pct": pct(unm.matched),
        "unique_diseases(code sets)": len(dis), "diseases_covered_pct": pct(dis.covered),
        "diseases_fully_covered_pct": pct(dis.fully_covered),
        "unique_indication_strings": int(df.indication.nunique()),
        "pairs_covered_pct_all": pct(df.covered), "pairs_fully_covered_pct_all": pct(df.fully_covered),
        "pairs_covered_pct_train": pct(train.covered), "pairs_covered_pct_test": pct(test.covered),
        "test_pairs": len(test), "test_pairs_covered": int(test.covered.sum()),
        "mean_frac_codes_matched_among_covered": float((df.n_matched / df.n_codes)[df.covered].mean()),
        "pos_rate_covered_test": float(test[test.covered].label.mean()),
        "pos_rate_uncovered_test": float(test[~test.covered].label.mean()),
    }
    # top-level unmatched breakdown by code length (are only the longest/most specific codes missing?)
    unm["len"] = unm.code.str.len()
    cov["code_match_rate_by_length"] = unm.groupby("len")["matched"].mean().round(3).to_dict()
    (OUT / "coverage.json").write_text(json.dumps(cov, indent=2, default=str))
    print(json.dumps(cov, indent=2, default=str))


if __name__ == "__main__":
    main()
