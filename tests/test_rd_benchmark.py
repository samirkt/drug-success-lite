"""Tests for scripts/build_rd_benchmark.py (synthetic workbook, no real data)."""

from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "build_rd_benchmark", Path(__file__).resolve().parents[1] / "scripts" / "build_rd_benchmark.py"
)
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
ASPIRIN_KEY = b.inchikey_from_smiles(ASPIRIN)
IBU = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"


def _sheet(rows: list[list[str]]) -> str:
    out = ""
    for r, row in enumerate(rows, 1):
        cells = "".join(
            f'<c r="{chr(65 + c)}{r}" t="inlineStr"><is><t>{v}</t></is></c>' for c, v in enumerate(row)
        )
        out += f'<row r="{r}">{cells}</row>'
    return (
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{out}</sheetData></worksheet>"
    )


def _write_xlsx(path: Path, sheets: dict[str, list[list[str]]]) -> None:
    names = list(sheets)
    wb = "".join(f'<sheet name="{n}" sheetId="{i}" r:id="rId{i}"/>' for i, n in enumerate(names, 1))
    rels = "".join(
        f'<Relationship Id="rId{i}" Target="worksheets/sheet{i}.xml"/>' for i in range(1, len(names) + 1)
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f"<sheets>{wb}</sheets></workbook>",
        )
        z.writestr("xl/_rels/workbook.xml.rels", f"<Relationships>{rels}</Relationships>")
        for i, n in enumerate(names, 1):
            z.writestr(f"xl/worksheets/sheet{i}.xml", _sheet(sheets[n]))


def _sheets(tmp_path) -> dict[str, pd.DataFrame]:
    h = ["Drug_name", "Standard_inchiKey", "Disease_UML_CUI", "Disease_name", "NCT_IDs"]
    p = tmp_path / "rd.xlsx"
    _write_xlsx(
        p,
        {
            "Single drugs positive class": [h, ["Aspirin", ASPIRIN_KEY, "C1", "Rheumatoid arthritis", "NCT1"]],
            "Single drugs negative class": [h, ["Biologic X", "", "C2", "Asthma", "NCT2"]],
            "Combinations positive class": [["Disease_UML_CUI", "Disease_name", "Drug1", "Drug2", "NCT"]],
            "Combinations negative class": [["Disease_UML_CUI", "Disease_name", "Drug1", "Drug2", "NCT"]],
        },
    )
    return b.read_xlsx(p)


def test_read_xlsx(tmp_path):
    s = _sheets(tmp_path)
    assert s["Single drugs positive class"].loc[0, "Drug_name"] == "Aspirin"
    assert len(s) == 4


def test_disease_normalization():
    assert b.disease_keys("Arthritis, Rheumatoid")[1] == b.disease_keys("rheumatoid arthritis")[1]
    assert b.disease_keys("Sjogren's syndromes")[0] == b.disease_keys("sjogren syndrome")[0]


def test_inchikey_largest_fragment():
    assert b.inchikey_from_smiles("[Na+].[O-]C(=O)c1ccccc1OC(C)=O") is not None
    assert b.inchikey_from_smiles(["not a smiles"]) is None


def test_annotate_pair_drug_disease(tmp_path):
    test = pd.DataFrame(
        {
            "example_id": ["a", "b", "c", "d"],
            "smiles_canonical": [ASPIRIN, ASPIRIN, IBU, None],
            "smiles": [None, None, None, None],
            "drug_name": ["aspirin", "aspirin", "ibuprofen", "biologic x"],
            "drug_name_raw": [None] * 4,
            "mesh_drug": [None] * 4,
            "indication": ["rheumatoid arthritis", "gout", "asthma", "asthma"],
            "mesh_indication": ["Arthritis, Rheumatoid", None, None, None],
            "label": [0, 0, 0, 1],
        }
    )
    rep, _ = b.annotate(test, _sheets(tmp_path))
    rep = rep.set_index("example_id")
    assert rep.loc["a", "overlap_pair"] and rep.loc["a", "pair_full_key"]
    assert rep.loc["a", "label_disagrees"]  # RD positive, ours negative
    assert rep.loc["b", "overlap_drug"] and not rep.loc["b", "overlap_pair"]
    assert rep.loc["c", "overlap_disease"] and not rep.loc["c", "overlap_drug"]
    assert rep.loc["d", "overlap_pair"] and rep.loc["d", "drug_match_tier"] == "name"
    assert b.select(rep.reset_index(), "pair").sum() == 2
    assert b.select(rep.reset_index(), "either").sum() == 4
