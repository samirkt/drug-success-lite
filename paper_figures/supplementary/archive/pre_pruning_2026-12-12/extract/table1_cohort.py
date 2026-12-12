#!/usr/bin/env python3
"""Table S1: dataset attrition, cohort composition and mapping coverage, from the released (repro) data.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/extract/table1_cohort.py [OUT_DIR]

Ported from `../make_supplementary.py:build_table_s2` (which read the superseded runs_final data) onto
`repro/data/`, using the release's own label policy and row filter (`repro/src/data.py`: `apply_label`,
`flat_icd`, `_row_filter`), so every count from the SMILES filter onward is recomputed, not copied.

The upstream pipeline stages (AACT retrieval through the SMILES filter) happen before the released source
table and are not recomputable from this repository. They are fixed constants taken from the
drug-success-report `pipeline.log`, as recorded in ../make_supplementary.py, and are marked as such
(`recomputed = False`). The 55,350 programs after the SMILES filter are checked against the released table.

Writes tableS1_attrition.csv, tableS1_composition.csv and tableS1_mapping_coverage.csv to OUT_DIR/tables.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "repro" / "src"))
from config import LabelConfig  # noqa: E402
from data import _row_filter, apply_label, flat_icd  # noqa: E402

DATA = REPO / "repro" / "data"
LOG_SRC = "drug-success-report pipeline.log (not recomputable here; vendored in ../make_supplementary.py)"
# (stage, remaining, removed, unit) — upstream of the released source table
UPSTREAM = [
    ("AACT interventional studies retrieved (>=1 drug intervention and >=1 condition)", 196_291, None, "studies"),
    ("Expanded to study x drug x condition tuples", 679_338, None, "tuples"),
    ("After removing placebo and healthy-volunteer rows", 596_300, 83_038, "tuples"),
    ("Collapsed to unique drug-indication candidates", 178_035, None, "programs"),
    ("After restriction to programs starting 2009 or later", 144_731, 33_304, "programs"),
    ("After SMILES availability filter", 55_350, 89_381, "programs"),
]
EXPECT = {"final": 14_134, "approved": 2_469, "train": 11_497, "test": 2_637, "mature": 1_486}


def drug_of(cid: pd.Series) -> pd.Series:
    return cid.astype(str).str.split("__").str[0]


def main(out: Path) -> None:
    cd = pd.read_parquet(DATA / "candidate_detail.parquet")
    assert len(cd) == UPSTREAM[-1][1], "released source table != logged post-SMILES count"

    # ---- attrition, recomputed with the release's label policy and row filter
    lab = apply_label(cd, LabelConfig()).reset_index(drop=True)
    icd = lab["icd10_codes"].map(flat_icd)
    keep, n_no_mol, n_no_icd = _row_filter(lab["molecule_fp"], icd)
    final = lab.loc[keep].reset_index(drop=True)
    n_appr = int(final["y"].sum())
    assert (len(final), n_appr) == (EXPECT["final"], EXPECT["approved"])

    rows = [dict(stage=s, remaining=r, removed=d, unit=u, recomputed=False, source=LOG_SRC) for s, r, d, u in UPSTREAM]
    src = "repro/data/candidate_detail.parquet + repro/src/data.py label policy and row filter"
    rows += [
        dict(stage="After removing unresolved (Ongoing) programs", remaining=len(lab), removed=len(cd) - len(lab),
             unit="programs", recomputed=True, source=src),
        dict(stage="After removing programs without a molecular fingerprint", remaining=len(lab) - n_no_mol,
             removed=n_no_mol, unit="programs", recomputed=True, source=src),
        dict(stage="After ICD-10 availability filter (final cohort)", remaining=len(final), removed=n_no_icd,
             unit="programs", recomputed=True, source=src),
        dict(stage="  of which approved", remaining=n_appr, removed=None, unit="programs", recomputed=True, source=src),
        dict(stage="  of which failed", remaining=len(final) - n_appr, removed=None, unit="programs", recomputed=True,
             source=src),
    ]
    attr = pd.DataFrame(rows)
    attr["pct_retained_from_previous"] = np.nan
    for i in range(1, len(attr)):
        prev, cur = attr.loc[i - 1, "remaining"], attr.loc[i, "remaining"]
        if attr.loc[i, "removed"] is not None and not pd.isna(attr.loc[i, "removed"]):
            attr.loc[i, "pct_retained_from_previous"] = 100 * cur / prev
    outcome_counts = cd["outcome"].value_counts().rename_axis("outcome").reset_index(name="n_source_programs")
    final_outcomes = final["outcome"].value_counts().rename_axis("outcome").reset_index(name="n_final_cohort")
    outcomes = outcome_counts.merge(final_outcomes, on="outcome", how="left").fillna({"n_final_cohort": 0})

    # ---- composition, from the released split files
    tr = pd.concat([pd.read_parquet(DATA / "train.parquet").assign(part="train"),
                    pd.read_parquet(DATA / "validation.parquet").assign(part="early_stopping")], ignore_index=True)
    te = pd.read_parquet(DATA / "test.parquet").assign(part="test")
    allp = pd.concat([tr, te], ignore_index=True)
    allp = allp.merge(cd[["candidate_id", "outcome"]], on="candidate_id", how="left",
                      validate="one_to_one")
    allp["year"] = pd.to_datetime(allp["earliest_start_date"]).dt.year
    cohorts = {
        "All programs": allp,
        "Training period (start <= 2019)": allp[allp["part"] != "test"],
        "  of which early-stopping slice (10%)": allp[allp["part"] == "early_stopping"],
        "Test set (start >= 2020)": allp[allp["part"] == "test"],
        "Mature test cohort (start 2020-2021)": allp[(allp["part"] == "test") & allp["year"].between(2020, 2021)],
    }
    comp = []
    for name, d in cohorts.items():
        codes = d["icd_codes"].map(lambda v: tuple(sorted(v)))
        flat = pd.Series([c for v in d["icd_codes"] for c in v])
        comp.append({
            "cohort": name, "programs": len(d), "drugs": drug_of(d["candidate_id"]).nunique(),
            "indication_strings": d["indication"].nunique(), "icd10_code_sets": codes.nunique(),
            "icd10_codes": flat.nunique(), "icd10_3char_categories": flat.str[:3].nunique(),
            "approved": int(d["label"].sum()), "failed": int((d["label"] == 0).sum()),
            "approval_rate": d["label"].mean(),
            **{f"failed_{p.split()[-1]}": int((d["outcome"] == p).sum())
               for p in ("Failed Phase 1", "Failed Phase 2", "Failed Phase 3")},
            "start_year_min": int(d["year"].min()), "start_year_median": float(d["year"].median()),
            "start_year_max": int(d["year"].max()),
            "programs_per_drug_median": float(drug_of(d["candidate_id"]).value_counts().median()),
        })
    comp = pd.DataFrame(comp)
    got = dict(zip(comp["cohort"], comp["programs"]))
    assert got["All programs"] == EXPECT["final"] and got["Training period (start <= 2019)"] == EXPECT["train"]
    assert got["Test set (start >= 2020)"] == EXPECT["test"]
    assert got["Mature test cohort (start 2020-2021)"] == EXPECT["mature"]

    # ---- mapping coverage: share of programs with each annotation source
    admet_cols = [c for c in allp.columns if c.startswith("admet_")]
    flags = {
        "Molecular fingerprint (ECFP4 + MACCS)": allp["molecule_fp"].notna(),
        "ICD-10 code (>=1)": allp["icd_codes"].map(len) > 0,
        "ADMET predictions (all 52 present)": allp[admet_cols].notna().all(axis=1),
        "Open Targets target annotation": allp["has_target_data"].fillna(0).astype(bool),
        "Open Targets mechanism of action": allp["opentargets_moa"].map(lambda v: v is not None and len(v) > 0),
        "Genetic support for the indication": allp["has_genetic_support"].fillna(0).astype(bool),
        "LOEUF constraint": allp["has_loeuf_data"].fillna(0).astype(bool),
        "Reactome pathway annotation": allp["reactome_has_data"].fillna(0).astype(bool),
    }
    cov = []
    for src_name, f in flags.items():
        for name, d in cohorts.items():
            m = f.loc[d.index]
            cov.append({"annotation": src_name, "cohort": name, "n_programs": len(d), "n_with": int(m.sum()),
                        "pct_with": 100 * m.mean()})
    cov = pd.DataFrame(cov)
    # pipeline-level mapping yields
    pipe = pd.DataFrame([
        {"annotation": "Drug name -> SMILES (pipeline stage)", "cohort": "Programs starting 2009 or later",
         "n_programs": 144_731, "n_with": 55_350, "pct_with": 100 * 55_350 / 144_731},
        {"annotation": "Condition -> ICD-10 (resolved programs with a fingerprint)", "cohort": "Resolved programs",
         "n_programs": len(lab) - n_no_mol, "n_with": len(final), "pct_with": 100 * len(final) / (len(lab) - n_no_mol)},
    ])
    cov = pd.concat([pipe, cov], ignore_index=True)

    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    attr.to_csv(tables / "tableS1_attrition.csv", index=False)
    outcomes.to_csv(tables / "tableS1_outcomes.csv", index=False)
    comp.to_csv(tables / "tableS1_composition.csv", index=False)
    cov.to_csv(tables / "tableS1_mapping_coverage.csv", index=False)
    print(f"tableS1: final {len(final):,} programs ({n_appr:,} approved); no fingerprint {n_no_mol}, "
          f"no ICD {n_no_icd:,}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
