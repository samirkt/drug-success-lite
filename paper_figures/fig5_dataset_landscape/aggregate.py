#!/usr/bin/env python3
"""Aggregated tables behind Figure 5 (offline: reads the dataset and classyfire_cache.json only).

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/fig5_dataset_landscape/aggregate.py

panel_a_matrix.csv  superclass x ICD-10 chapter: programs (fractional), approved (fractional), approval_frac
panel_b_drugs.csv   one row per drug ID: n_diseases, n_approved, frac_approved, category
panel_b_points.csv  drugs grouped by identical (n_diseases, n_approved): drugs, category
summary.json        cohort counts, classification counts, Other-folding, mixed-outcome share
Every row of the final dataset is used; no filtering.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
DATASET = HERE.parent.parent / "data" / "datasets" / "ours_di.parquet"
CACHE = HERE / "classyfire_cache.json"

N_PROGRAMS, N_DRUGS, N_DISEASES = 14134, 3238, 4190
MIN_CHAPTER = 150      # chapters with fewer (fractional) programs are folded into "Other"
MIN_SUPERCLASS = 150   # superclasses with fewer programs are folded into "Other"
UNCLASSIFIED, OTHER = "Unclassified", "Other"
PARTIAL = "--partial" in sys.argv  # layout preview while classify.py is running: unfetched -> Unclassified

# ICD-10 chapters (short labels), in chapter order. D00-D49 are neoplasms in ICD-10-CM.
CHAPTERS = ["Infectious", "Neoplasms", "Blood & immune", "Endocrine & metabolic", "Mental & behavioural",
            "Nervous system", "Eye", "Ear", "Circulatory", "Respiratory", "Digestive", "Skin", "Musculoskeletal",
            "Genitourinary", "Pregnancy", "Perinatal", "Congenital", "Symptoms & signs", "Injury & poisoning",
            "External causes", "Health factors"]
_LETTER = {"A": 0, "B": 0, "C": 1, "E": 3, "F": 4, "G": 5, "I": 8, "J": 9, "K": 10, "L": 11, "M": 12, "N": 13,
           "O": 14, "P": 15, "Q": 16, "R": 17, "S": 18, "T": 18, "V": 19, "W": 19, "X": 19, "Y": 19, "Z": 20}


# Chapters that describe circumstances rather than a disease. The dataset's ICD-10 codes were matched to indications
# automatically and often land here by mistake (hypertension -> P29.2 neonatal hypertension, type 2 diabetes ->
# O24.92 diabetes in pregnancy, covid-19 -> Z28.31 underimmunization). Their codes are ignored when a program also
# has a disease code; programs with only such codes go to "Other".
NON_DISEASE = {"Pregnancy", "Perinatal", "Congenital", "Symptoms & signs", "Injury & poisoning", "External causes",
               "Health factors"}


def chapter(code: str) -> str:
    c = code.strip().upper()
    L = c[0]
    if L == "U":  # emergency-use codes: U07.1 COVID-19, U09.9 post-COVID condition (viral) -> Infectious, as in
        return CHAPTERS[9] if c.startswith("U07.0") else CHAPTERS[0]  # ICD-11; U07.0 vaping lung injury -> Respiratory
    if L in ("D", "H"):
        num = int(c[1]) * 10 + (int(c[2]) if c[2].isdigit() else 0)  # e.g. D3A (ICD-10-CM)
        if L == "D":
            return CHAPTERS[1] if num < 50 else CHAPTERS[2]
        return CHAPTERS[6] if num < 60 else CHAPTERS[7]
    return CHAPTERS[_LETTER[L]]


def inchikey(s: str) -> str:
    m = Chem.MolFromSmiles(s)
    k = Chem.MolToInchiKey(m) if m is not None else ""
    return k or f"NOKEY:{s}"


def main():
    d = pd.read_parquet(DATASET, columns=["example_id", "indication", "smiles_canonical", "icd10_codes", "y"])
    d["drug"] = d["example_id"].str.split("__").str[0]
    assert len(d) == N_PROGRAMS and d["drug"].nunique() == N_DRUGS and d["indication"].nunique() == N_DISEASES

    # ---- superclass per row via the cache (fails if anything was never fetched)
    entries = json.loads(CACHE.read_text())["entries"] if CACHE.exists() or not PARTIAL else {}
    smi = d["smiles_canonical"].unique()
    key = {s: inchikey(s) for s in smi}
    missing = [s for s in smi if key[s] not in entries]
    if missing and not PARTIAL:
        raise SystemExit(f"{len(missing)} structures are not in {CACHE.name}; run classify.py first")
    get = lambda s: entries.get(key[s], {"status": "pending"})  # noqa: E731 (pending only with --partial)
    sc_of = {s: (get(s).get("superclass") or UNCLASSIFIED) for s in smi}
    d["superclass_raw"] = d["smiles_canonical"].map(sc_of)

    # ---- fractional chapter allocation: 1/k to each of a program's k distinct chapters
    d["chapters_all"] = d["icd10_codes"].map(lambda a: sorted({chapter(c) for c in a}))
    d["chapters"] = d["chapters_all"].map(lambda l: [c for c in l if c not in NON_DISEASE] or [OTHER])
    assert d["chapters"].map(len).min() >= 1
    long = d[["drug", "superclass_raw", "y", "chapters"]].explode("chapters").rename(columns={"chapters": "chapter_raw"})
    long["w"] = 1.0 / long.groupby(level=0)["chapter_raw"].transform("size")
    assert np.isclose(long["w"].sum(), N_PROGRAMS)

    # ---- fold rare chapters / superclasses into Other (after allocation, so weights are preserved)
    ch_tot = long.groupby("chapter_raw")["w"].sum()
    keep_ch = set(ch_tot[ch_tot >= MIN_CHAPTER].index)
    long["chapter"] = long["chapter_raw"].where(long["chapter_raw"].isin(keep_ch), OTHER)
    sc_tot = d["superclass_raw"].value_counts()
    keep_sc = set(sc_tot[sc_tot >= MIN_SUPERCLASS].index) | {UNCLASSIFIED}
    long["superclass"] = long["superclass_raw"].where(long["superclass_raw"].isin(keep_sc), OTHER)

    long["wy"] = long["w"] * long["y"]
    m = long.groupby(["superclass", "chapter"], as_index=False).agg(programs=("w", "sum"), approved=("wy", "sum"))
    m["approval_frac"] = m["approved"] / m["programs"]
    assert np.isclose(m["programs"].sum(), N_PROGRAMS)
    ch_order = [c for c in CHAPTERS if c in keep_ch] + ([OTHER] if (long["chapter"] == OTHER).any() else [])
    m["chapter"] = pd.Categorical(m["chapter"], ch_order, ordered=True)
    m = m.sort_values(["superclass", "chapter"])
    m.to_csv(HERE / "panel_a_matrix.csv", index=False, float_format="%.4f")

    # ---- panel B: one row per drug
    g = d.groupby("drug")["y"].agg(n_diseases="size", n_approved="sum").reset_index()
    g["frac_approved"] = g["n_approved"] / g["n_diseases"]
    g["category"] = np.select([g["n_approved"] == g["n_diseases"], g["n_approved"] == 0],
                              ["approved only", "unapproved only"], "mixed")
    g.to_csv(HERE / "panel_b_drugs.csv", index=False, float_format="%.4f")
    b = (g.groupby(["n_diseases", "n_approved", "frac_approved", "category"], as_index=False)
         .agg(drugs=("drug", "size")))
    assert b["drugs"].sum() == N_DRUGS
    b.to_csv(HERE / "panel_b_points.csv", index=False, float_format="%.4f")
    multi = g[g["n_diseases"] >= 2]
    n_mixed = int((multi["category"] == "mixed").sum())

    folded_sc = sorted(set(sc_tot.index) - keep_sc)
    status = pd.Series([get(s)["status"] for s in smi])
    summary = {
        "programs": N_PROGRAMS, "drugs": N_DRUGS, "diseases": N_DISEASES,
        "approved_programs": int(d["y"].sum()),
        "unique_smiles": int(len(smi)), "unique_inchikeys": int(len(set(key.values()))),
        "partial_preview": PARTIAL, "smiles_not_yet_fetched": len(missing),
        "smiles_classified": int((status == "ok").sum()), "smiles_unclassified": int((status == "unclassified").sum()),
        "programs_unclassified": int((d["superclass_raw"] == UNCLASSIFIED).sum()),
        "programs_multi_chapter": int((d["chapters"].map(len) > 1).sum()),
        "programs_non_disease_only": int((d["chapters"].map(lambda l: l == [OTHER])).sum()),
        "chapter_programs": {k: round(float(v), 2) for k, v in ch_tot.sort_values(ascending=False).items()},
        "chapters_folded_into_other": sorted(set(ch_tot.index) - keep_ch),
        "superclass_programs": {k: int(v) for k, v in sc_tot.items()},
        "superclasses_folded_into_other": folded_sc,
        "drug_categories": {k: int(v) for k, v in g["category"].value_counts().items()},
        "drugs_multi_disease": int(len(multi)), "drugs_multi_disease_mixed": n_mixed,
        "pct_multi_disease_mixed": round(100 * n_mixed / len(multi), 1),
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
