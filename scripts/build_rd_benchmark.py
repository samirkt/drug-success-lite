#!/usr/bin/env python3
"""Build a test set with no pair overlap with the RepurposeDrugs (RD) training data.

    uv run python scripts/build_rd_benchmark.py --xlsx ~/Downloads/supplemenatry_file_1_bbae328.xlsx \
        [--level pair|drug|disease|either] [--out data/rd_benchmark]

RD represents drugs by standard InChIKey and diseases by UMLS CUI. Our test split
(`ours_di.parquet`, split == 'test') has neither, so:
  * drugs: InChIKey is computed with RDKit from the largest fragment of `smiles_canonical`;
    matched to RD at full-key, then 14-char connectivity-block, then normalized-name level;
  * diseases: no UMLS Metathesaurus is available, so the CUI is inherited from RD rows whose
    `Disease_name` matches our `mesh_indication` / `indication` after normalization (exact,
    then token-set). Unmatched diseases are treated as non-overlapping and flagged.

`--level` picks what counts as overlap and is dropped: `pair` (default; same drug AND disease
as an RD single-drug row, positive or negative), `drug`, `disease`, or `either`.
All other levels are always reported. Combination sheets are informational only.

Outputs (in --out): test_nonoverlap.parquet, overlap_report.csv, disease_map.csv, summary.json.
The workbook is read with zipfile + ElementTree (openpyxl is not a dependency).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dsm.config import DATASETS_DIR, DATA_ROOT

log = logging.getLogger(__name__)

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
RELS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
PKG_RELS = "{http://schemas.openxmlformats.org/package/2006/relationships}"

SINGLE_SHEETS = {
    "Single drugs positive class": 1,
    "Single drugs negative class": 0,
}
COMBO_SHEETS = {
    "Combinations positive class": 1,
    "Combinations negative class": 0,
}

# Reviewable disease synonyms: normalized-form -> normalized RD-form. Extend after auditing
# disease_map.csv.
DISEASE_SYNONYMS: dict[str, str] = {}
FILLER = {"disease", "disorder", "of", "the", "and", "with", "in"}


# ---------------------------------------------------------------- xlsx reader
def _col_index(ref: str) -> int:
    letters = re.match(r"[A-Z]+", ref).group(0)
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path: Path) -> dict[str, pd.DataFrame]:
    """Return {sheet name: DataFrame of strings}, first row as header."""
    with zipfile.ZipFile(path) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
        rels = {
            r.get("Id"): r.get("Target")
            for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        }
        out: dict[str, pd.DataFrame] = {}
        for sheet in ET.fromstring(z.read("xl/workbook.xml")).find("m:sheets", NS):
            target = rels[sheet.get(RELS)].lstrip("/")
            target = target if target.startswith("xl/") else f"xl/{target}"
            rows: list[list[str | None]] = []
            for row in ET.fromstring(z.read(target)).iter(f"{{{NS['m']}}}row"):
                cells: dict[int, str | None] = {}
                for c in row:
                    t = c.get("t")
                    v = c.find("m:v", NS)
                    if t == "inlineStr":
                        val = "".join(x.text or "" for x in c.iter(f"{{{NS['m']}}}t"))
                    elif v is None:
                        val = None
                    elif t == "s":
                        val = shared[int(v.text)]
                    else:
                        val = v.text
                    cells[_col_index(c.get("r"))] = val
                width = max(cells) + 1 if cells else 0
                rows.append([cells.get(i) for i in range(width)])
            if not rows:
                out[sheet.get("name")] = pd.DataFrame()
                continue
            header, body = rows[0], rows[1:]
            body = [r + [None] * (len(header) - len(r)) for r in body]
            out[sheet.get("name")] = pd.DataFrame([r[: len(header)] for r in body], columns=header)
    return out


# ---------------------------------------------------------------- normalization
def norm_drug(name) -> str:
    if not isinstance(name, str):
        return ""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)


def _stem(tok: str) -> str:
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def disease_tokens(name) -> tuple[str, ...]:
    if not isinstance(name, str):
        return ()
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"'s\b", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    toks = [_stem(t) for t in s.split() if t not in FILLER]
    return tuple(toks)


def disease_keys(name) -> tuple[str, str]:
    """(ordered key, sorted token-set key) after synonym substitution."""
    toks = disease_tokens(name)
    ordered = DISEASE_SYNONYMS.get(" ".join(toks), " ".join(toks))
    return ordered, " ".join(sorted(ordered.split()))


# ---------------------------------------------------------------- InChIKey
def inchikey_from_smiles(smiles) -> str | None:
    """InChIKey of the largest fragment; None if the SMILES is missing or unparsable."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    if smiles is None:
        return None
    if not isinstance(smiles, str):
        smiles = next((s for s in smiles if isinstance(s, str) and s), None)
        if smiles is None:
            return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True)
    mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    try:
        return Chem.MolToInchiKey(mol) or None
    except Exception:  # noqa: BLE001 - RDKit raises on unsupported valence/etc.
        return None


# ---------------------------------------------------------------- RD indexes
def build_rd_indexes(sheets: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    singles = []
    for name, label in SINGLE_SHEETS.items():
        d = sheets[name].copy()
        d["rd_label"] = label
        d["rd_sheet"] = name
        d["nct"] = d["NCT_IDs"] if "NCT_IDs" in d else d.get("StudyIds")
        singles.append(d)
    rd = pd.concat(singles, ignore_index=True)
    rd["block"] = rd["Standard_inchiKey"].str[:14]
    rd["name_key"] = rd["Drug_name"].map(norm_drug)

    idx: dict[str, dict[str, list[int]]] = {"full": {}, "block": {}, "name": {}}
    for i, r in rd.iterrows():
        if isinstance(r["Standard_inchiKey"], str):
            idx["full"].setdefault(r["Standard_inchiKey"], []).append(i)
            idx["block"].setdefault(r["block"], []).append(i)
        if r["name_key"]:
            idx["name"].setdefault(r["name_key"], []).append(i)

    combos = []
    for name, label in COMBO_SHEETS.items():
        d = sheets[name].copy()
        d["rd_label"] = label
        combos.append(d)
    return rd, idx, pd.concat(combos, ignore_index=True)


def build_disease_lookup(sheets: dict[str, pd.DataFrame]) -> tuple[dict, dict, dict]:
    """ordered key -> {cui}, token-set key -> {cui}, cui -> display name, over all 4 sheets."""
    ordered: dict[str, set[str]] = {}
    tokset: dict[str, set[str]] = {}
    display: dict[str, str] = {}
    for d in sheets.values():
        if "Disease_name" not in d:
            continue
        for nm, cui in zip(d["Disease_name"], d["Disease_UML_CUI"]):
            if not isinstance(nm, str) or not isinstance(cui, str):
                continue
            o, t = disease_keys(nm)
            ordered.setdefault(o, set()).add(cui)
            tokset.setdefault(t, set()).add(cui)
            display.setdefault(cui, nm)
    return ordered, tokset, display


def map_disease(term, ordered: dict, tokset: dict) -> tuple[set[str], str]:
    if not isinstance(term, str) or not term.strip():
        return set(), "none"
    o, t = disease_keys(term)
    if o in ordered:
        return ordered[o], "exact"
    if t in tokset:
        return tokset[t], "token_set"
    return set(), "none"


# ---------------------------------------------------------------- core
def annotate(test: pd.DataFrame, sheets: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rd, idx, combos = build_rd_indexes(sheets)
    ordered, tokset, display = build_disease_lookup(sheets)

    cui_cache: dict[str, tuple[set[str], str]] = {}
    rows_by_cui = rd.groupby("Disease_UML_CUI").groups

    def cui_for(row) -> tuple[set[str], str]:
        for term in (row.get("mesh_indication"), row.get("indication")):
            if not isinstance(term, str):
                continue
            if term not in cui_cache:
                cui_cache[term] = map_disease(term, ordered, tokset)
            if cui_cache[term][0]:
                return cui_cache[term]
        return set(), "none"

    recs = []
    for _, row in test.iterrows():
        smi = row.get("smiles_canonical")
        if not isinstance(smi, str) or not smi:
            smi = row.get("smiles")
        key = inchikey_from_smiles(smi)
        block = key[:14] if key else None

        full_hits = set(idx["full"].get(key, [])) if key else set()
        block_hits = set(idx["block"].get(block, [])) if block else set()
        name_hits: set[int] = set()
        for col in ("drug_name", "drug_name_raw", "mesh_drug"):
            nk = norm_drug(row.get(col))
            if nk:
                name_hits |= set(idx["name"].get(nk, []))
        if full_hits:
            tier = "full_key"
        elif block_hits:
            tier = "block"
        elif name_hits:
            tier = "name"
        else:
            tier = "none"
        drug_rows = full_hits | block_hits | name_hits

        cuis, dtier = cui_for(row)
        disease_rows = {i for c in cuis for i in rows_by_cui.get(c, [])}
        pair_rows = sorted(drug_rows & disease_rows)

        names = {norm_drug(row.get(c)) for c in ("drug_name", "drug_name_raw", "mesh_drug")} - {""}
        combo_hit = False
        for _, c in combos.iterrows():
            if c["Disease_UML_CUI"] in cuis and (
                norm_drug(c["Drug1"]) in names or norm_drug(c["Drug2"]) in names
            ):
                combo_hit = True
                break

        recs.append(
            {
                "example_id": row["example_id"],
                "inchikey": key,
                "inchikey_block": block,
                "rd_cui": ";".join(sorted(cuis)) or None,
                "drug_match_tier": tier,
                "disease_match_tier": dtier,
                "overlap_drug": bool(drug_rows),
                "overlap_disease": bool(disease_rows),
                "overlap_pair": bool(pair_rows),
                "pair_full_key": bool(set(pair_rows) & full_hits),
                "rd_labels": ";".join(sorted({str(rd.at[i, "rd_label"]) for i in pair_rows})) or None,
                "rd_ncts": ";".join(str(rd.at[i, "nct"]) for i in pair_rows if rd.at[i, "nct"]) or None,
                "our_label": row["label"],
                "label_disagrees": bool(pair_rows)
                and any(int(rd.at[i, "rd_label"]) != int(row["label"]) for i in pair_rows),
                "overlap_combo_info": combo_hit,
                "disease_unmapped_drug_in_rd": bool(drug_rows) and not cuis,
            }
        )
    report = pd.DataFrame(recs)

    dmap = pd.DataFrame(
        [
            {
                "our_term": t,
                "tier": tier,
                "cui": ";".join(sorted(c)) or None,
                "matched_rd_name": ";".join(display[x] for x in sorted(c)) or None,
            }
            for t, (c, tier) in sorted(cui_cache.items())
        ]
    )
    return report, dmap


def select(report: pd.DataFrame, level: str) -> pd.Series:
    """Boolean mask of rows to DROP."""
    return {
        "pair": report["overlap_pair"],
        "drug": report["overlap_drug"],
        "disease": report["overlap_disease"],
        "either": report["overlap_drug"] | report["overlap_disease"],
    }[level]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--xlsx", type=Path, required=True)
    ap.add_argument("--test", type=Path, default=DATASETS_DIR / "ours_di.parquet")
    ap.add_argument("--level", choices=["pair", "drug", "disease", "either"], default="pair")
    ap.add_argument("--out", type=Path, default=DATA_ROOT / "rd_benchmark")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    sheets = read_xlsx(args.xlsx)
    test = pd.read_parquet(args.test)
    test = test[test["split"] == "test"].reset_index(drop=True)
    log.info("test rows: %d", len(test))

    report, dmap = annotate(test, sheets)
    drop = select(report, args.level)
    keep = test[~drop.values].copy()
    keep = keep.merge(
        report[["example_id", "inchikey", "inchikey_block", "rd_cui", "drug_match_tier", "disease_match_tier"]],
        on="example_id",
        how="left",
    )

    args.out.mkdir(parents=True, exist_ok=True)
    keep.to_parquet(args.out / "test_nonoverlap.parquet", index=False)
    report.to_csv(args.out / "overlap_report.csv", index=False)
    dmap.to_csv(args.out / "disease_map.csv", index=False)

    kept_rep = report[~drop.values]
    summary = {
        "level": args.level,
        "n_test": len(test),
        "n_kept": len(keep),
        "n_dropped": int(drop.sum()),
        "overlap_pair": int(report["overlap_pair"].sum()),
        "overlap_pair_full_key": int(report["pair_full_key"].sum()),
        "overlap_drug": int(report["overlap_drug"].sum()),
        "overlap_disease": int(report["overlap_disease"].sum()),
        "label_disagrees": int(report["label_disagrees"].sum()),
        "combo_info_overlap": int(report["overlap_combo_info"].sum()),
        "drug_tier_counts": report["drug_match_tier"].value_counts().to_dict(),
        "disease_tier_counts": report["disease_match_tier"].value_counts().to_dict(),
        "kept_drug_in_rd_disease_unmapped": int(kept_rep["disease_unmapped_drug_in_rd"].sum()),
        "label_counts_before": test["label"].value_counts().to_dict(),
        "label_counts_after": keep["label"].value_counts().to_dict(),
    }
    if "outcome" in test:
        summary["outcome_before"] = test["outcome"].value_counts().to_dict()
        summary["outcome_after"] = keep["outcome"].value_counts().to_dict()
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=int))
    log.info("kept %d / %d (level=%s); see %s", len(keep), len(test), args.level, args.out)
    log.info("summary: %s", json.dumps(summary, default=int))


if __name__ == "__main__":
    main()
