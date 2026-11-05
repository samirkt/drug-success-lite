"""Step 2: map our indications to EFO terms (EFO release v2018-11-15, i.e. before OT 18.12).

Tiers are computed independently per distinct indication and reported cumulatively; a tier never
overrides another, and every EFO hit keeps its tier label.
  T1  MeSH      our mesh_indication -> MeSH descriptor ID (MeSH 2018, exact name or entry term,
                disambiguated by tree numbers) -> EFO terms carrying that MSH xref
  T2a ICD-10    an icd_codes entry equals an EFO ICD10 xref exactly (dots/case normalised)
  T2b ICD-10    same, but at the 3-character category level (separate tier, looser)
  T3  text      normalised indication / mesh_indication equals an EFO label or synonym
Candidate EFO universe: descendants of disease (EFO_0000408) and phenotype (EFO_0000651).
Writes cache/indication_map.parquet and disease_mapping.json.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / "cache"
OWL = CACHE / "efo_2018_11_15/efo.owl"
MESH = CACHE / "mesh_2018/d2018.bin"
NS = {
    "owl": "http://www.w3.org/2002/07/owl#",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "efo": "http://www.ebi.ac.uk/efo/",
    "oio": "http://www.geneontology.org/formats/oboInOwl#",
}
RDF_ABOUT = "{%s}about" % NS["rdf"]
RDF_RES = "{%s}resource" % NS["rdf"]
ROOTS = {"EFO_0000408", "EFO_0000651"}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def code_norm(c: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(c).upper())


def local(iri: str) -> str:
    return iri.rsplit("/", 1)[-1].rsplit("#", 1)[-1]


def parse_efo():
    label, syn, msh, icd, parents = {}, defaultdict(set), defaultdict(set), defaultdict(set), defaultdict(set)
    for _, el in ET.iterparse(OWL, events=("end",)):
        if el.tag != "{%s}Class" % NS["owl"]:
            continue
        about = el.get(RDF_ABOUT)
        if not about:
            el.clear()
            continue
        tid = local(about)
        for ch in el:
            tag = ch.tag.rsplit("}", 1)[-1]
            txt = (ch.text or "").strip()
            if tag == "label" and txt:
                label[tid] = txt
            elif tag in ("alternative_term", "hasExactSynonym", "hasRelatedSynonym") and txt:
                syn[tid].add(txt)
            elif tag == "MSH_definition_citation" and txt.upper().startswith("MSH:"):
                msh[tid].add(txt.split(":", 1)[1].strip())
            elif tag == "ICD10_definition_citation" and txt.upper().startswith("ICD10:"):
                icd[tid].add(code_norm(txt.split(":", 1)[1]))
            elif tag == "subClassOf" and ch.get(RDF_RES):
                parents[tid].add(local(ch.get(RDF_RES)))
        el.clear()
    return label, syn, msh, icd, parents


def descendants(parents):
    kids = defaultdict(set)
    for c, ps in parents.items():
        for p in ps:
            kids[p].add(c)
    seen, stack = set(ROOTS), list(ROOTS)
    while stack:
        for k in kids.get(stack.pop(), ()):
            if k not in seen:
                seen.add(k)
                stack.append(k)
    return seen


def parse_mesh():
    """name/entry -> list of (descriptor UI, set(tree numbers))."""
    recs, cur = [], None
    for line in MESH.read_text(errors="ignore").splitlines():
        if line.startswith("*NEWRECORD"):
            cur = dict(names=set(), trees=set(), ui=None)
            recs.append(cur)
        elif cur is not None and " = " in line:
            k, v = line.split(" = ", 1)
            if k == "MH":
                cur["names"].add(v.strip()); cur["mh"] = v.strip()
            elif k == "UI":
                cur["ui"] = v.strip()
            elif k == "MN":
                cur["trees"].add(v.strip())
            elif k in ("ENTRY", "PRINT ENTRY"):
                cur["names"].add(v.split("|")[0].strip())
    idx = defaultdict(list)
    for r in recs:
        for n in r["names"]:
            idx[norm(n)].append((r["ui"], r["trees"]))
    return idx


def main():
    d = pd.read_parquet(ROOT / "data/datasets/ours_di.parquet")
    label, syn, msh, icd, parents = parse_efo()
    universe = descendants(parents)
    print("EFO classes", len(label), "disease/phenotype universe", len(universe))

    msh_to_efo, icd_to_efo, icd3_to_efo, text_to_efo = defaultdict(set), defaultdict(set), defaultdict(set), defaultdict(set)
    for t in universe:
        for m in msh.get(t, ()):
            msh_to_efo[m].add(t)
        for c in icd.get(t, ()):
            icd_to_efo[c].add(t)
            icd3_to_efo[c[:3]].add(t)
        for s in [label.get(t, "")] + list(syn.get(t, ())):
            if s:
                text_to_efo[norm(s)].add(t)
    mesh_idx = parse_mesh()

    # one record per distinct (indication, mesh_indication, icd set): mesh/icd vary within an indication string
    d["ikey"] = d.icd_codes.map(lambda x: tuple(sorted(x)))
    d["mkey"] = d.mesh_indication.fillna("")
    g = d.groupby(["indication", "mkey", "ikey"])
    incons = int((d.groupby("indication").mkey.nunique() > 1).sum())
    ind = g.agg(n_rows=("y", "size"),
                trees=("mesh_condition_tree_numbers", lambda s: set().union(*[set(x) for x in s]))).reset_index()
    ind["mesh"] = ind.mkey.where(ind.mkey != "", None)
    ind["icd"] = ind.ikey.map(set)

    recs = []
    for r in ind.itertuples():
        t1, t2a, t2b, t3 = set(), set(), set(), set()
        mesh_uis = set()
        if isinstance(r.mesh, str):
            cands = mesh_idx.get(norm(r.mesh), [])
            # disambiguate by tree numbers when several descriptors share the name
            hit = [ui for ui, trees in cands if trees & r.trees] or [ui for ui, _ in cands]
            mesh_uis = set(hit)
            for ui in mesh_uis:
                t1 |= msh_to_efo.get(ui, set())
        codes = {code_norm(c) for c in r.icd}
        for c in codes:
            t2a |= icd_to_efo.get(c, set())
            t2b |= icd3_to_efo.get(c[:3], set())
        for s in (r.indication, r.mesh):
            if isinstance(s, str):
                t3 |= text_to_efo.get(norm(s), set())
        recs.append(dict(indication=r.indication, n_rows=r.n_rows, mesh=r.mesh, mesh_key=r.mkey, icd_key=list(r.ikey), mesh_resolved=bool(mesh_uis),
                         t1=sorted(t1), t2a=sorted(t2a), t2b=sorted(t2b), t3=sorted(t3)))
    m = pd.DataFrame(recs)
    m.to_parquet(CACHE / "indication_map.parquet")

    n_rows = m.n_rows.sum()

    def ind_frac(hit):  # an indication counts as mapped if any of its (mesh, icd) variants mapped
        return float(hit.groupby(m.indication).any().mean())

    res = dict(efo_release="v2018-11-15", efo_universe_terms=len(universe), mesh_release="2018",
               distinct_indications=int(m.indication.nunique()), distinct_keys=len(m), rows=int(n_rows),
               mesh_inconsistent_within_indication=incons,
               mesh_name_resolved_frac=float(m.mesh_resolved.mean()),
               tiers={})
    cum = pd.Series(False, index=m.index)
    for name, cols in [("T1_mesh", ["t1"]), ("T2a_icd_exact", ["t2a"]), ("T2b_icd_3char", ["t2b"]), ("T3_text", ["t3"])]:
        hit = m[cols[0]].map(len) > 0
        cum |= hit
        res["tiers"][name] = dict(
            indications_frac=ind_frac(hit), rows_frac=float(m.n_rows[hit].sum() / n_rows),
            cumulative_indications_frac=ind_frac(cum), cumulative_rows_frac=float(m.n_rows[cum].sum() / n_rows),
            median_efo_per_mapped=float(m[cols[0]][hit].map(len).median()),
            multi_efo_rate=float((m[cols[0]][hit].map(len) > 1).mean()),
        )
    no_loose = m[["t1", "t2a", "t3"]].apply(lambda r: any(len(x) for x in r), axis=1)
    res["strict_cumulative_excl_T2b"] = dict(indications_frac=ind_frac(no_loose),
                                              rows_frac=float(m.n_rows[no_loose].sum() / n_rows))
    top = m[~cum].sort_values("n_rows", ascending=False).head(25)[["indication", "n_rows"]]
    res["top_unmapped"] = top.to_dict("records")
    (HERE / "disease_mapping.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "top_unmapped"}, indent=2))
    print(top.to_string(index=False))


if __name__ == "__main__":
    main()
