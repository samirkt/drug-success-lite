"""Flag ongoing programs whose drug already has a US label for the program's disease (openFDA).

    uv run python scripts/fda_label_check.py            # fetch labels (cached, resumable) and write the table
    OPENFDA_API_KEY=... uv run python scripts/fda_label_check.py   # a free key lifts the 1,000 requests/day limit

For each drug name it fetches up to 5 current labels from openFDA (searching the generic/substance name,
then the product ingredient list for newer labels). A program is matched to its disease by comparing the
program's disease terms with the label's "Indications and Usage" text. The match is automatic and rough:

    yes       the full disease phrase appears in the label text
    likely    every specific word of the disease appears in the label text
    possible  some specific word appears
    no        a label was found but none of the disease terms appear
    no_label  no label found for the drug name (drug not approved, or name not recognised)

Decisions made by reading the label text for 'yes'/'likely'/'possible' programs are stored in
repro/analysis/ongoing_overlap/fda_review.csv (candidate_id, decision, note) and override the automatic result.
Output: repro/analysis/ongoing_overlap/fda_status.csv
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "repro" / "analysis" / "ongoing_overlap"
CACHE = ROOT / "data" / "fda_label_cache.json"
API = "https://api.fda.gov/drug/label.json"

STOP_DRUG = (r"\b(tablets?|tabs?|pills?|capsules?|injections?|infusions?|iv|oral|orally|mg|mcg|g|ml|xr|er|sr|extended release|release|"
             r"challenge test|combination|solution|cream|gel|ointment|spray|patch|placebo|plus|and|or|dose|daily|bid|tid|qd|po|sc|im|"
             r"therapy|treatment|group|arm|standard|care|drug|medication|administration|of|the|with|followed|by|versus|vs|active|comparator)\b")
GENERIC = {"disease", "diseases", "syndrome", "disorder", "disorders", "acute", "chronic", "primary", "secondary", "severe", "mild", "moderate",
           "patient", "patients", "treatment", "type", "types", "advanced", "metastatic", "recurrent", "refractory", "adult", "adults", "childhood",
           "early", "late", "stage", "with", "without", "and", "the", "for", "induced", "related", "associated", "chronic", "post", "other",
           "unspecified", "disorder", "failure", "complication", "complications", "issues", "safety", "control", "prevention"}


def clean_name(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"\d+(\.\d+)?\s*(mg|mcg|g|ml|%|iu|units?)?", " ", s)
    s = re.sub(STOP_DRUG, " ", s)
    s = re.sub(r"[^a-z\- ]", " ", s)
    return " ".join(re.sub(r"\s+", " ", s).strip().split()[:2])


SYNONYMS = [(r"\b(neoplasms?|neoplastic|carcinomas?|adenocarcinomas?|malignan\w*|tumou?rs?|cancers)\b", "cancer"),
            (r"\bprostatic\b", "prostate"), (r"\bmammary\b", "breast"), (r"\brenal cell\b", "kidney"),
            (r"\bdiabetes mellitus\b", "diabetes"), (r"\bhypertensive\b", "hypertension"), (r"\binfections?\b", "infection")]


def norm(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", str(s).lower())
    for pat, rep in SYNONYMS:
        s = re.sub(pat, rep, s)
    return " ".join(w[:-1] if len(w) > 4 and w.endswith("s") else w for w in s.split())


def call(search: str):
    params = {"search": search, "limit": 5}
    if os.environ.get("OPENFDA_API_KEY"):
        params["api_key"] = os.environ["OPENFDA_API_KEY"]
    try:
        with urllib.request.urlopen(f"{API}?{urllib.parse.urlencode(params)}", timeout=40) as r:
            return json.loads(r.read())["results"]
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return []
        if e.code == 429:
            raise SystemExit("openFDA rate limit reached: rerun later (cache is saved) or set OPENFDA_API_KEY")
        if e.code in (400, 500):  # openFDA rejects some odd queries; treat as "no label"
            return []
        raise


def fetch(names: list[str], cache: dict) -> None:
    todo = [n for n in names if n not in cache]
    print(f"{len(names)} drug names, {len(todo)} to fetch")
    for i, n in enumerate(todo):
        if n.endswith("*"):  # prefix search for misspelled names
            res = call(f"openfda.generic_name:{n} OR openfda.substance_name:{n}")
        else:
            res = call(f'openfda.generic_name:"{n}" OR openfda.substance_name:"{n}"') or call(f'spl_product_data_elements:"{n}"')
        cache[n] = [{"generic": (x.get("openfda", {}).get("generic_name") or [""])[0],
                     "brand": (x.get("openfda", {}).get("brand_name") or [""])[0],
                     "indications": " ".join(x.get("indications_and_usage") or [])[:8000]} for x in res]
        if i % 50 == 0:
            CACHE.write_text(json.dumps(cache))
            print(f"  {i}/{len(todo)}", flush=True)
        time.sleep(0.25)
    CACHE.write_text(json.dumps(cache))


def match(terms: list[str], text: str) -> str:
    t = norm(text)
    best = "no"
    for term in terms:
        nt = norm(term)
        if not nt:
            continue
        if f" {nt} " in f" {t} ":
            return "yes"
        specific = [w for w in nt.split() if w not in GENERIC and len(w) > 3]
        if specific and all(w in t.split() for w in specific):
            best = "likely"
        elif specific and any(w in t.split() for w in specific) and best == "no":
            best = "possible"
    return best


def main() -> None:
    cols = ["candidate_id", "drug_name", "drug_name_raw", "indication", "mesh_indication", "trial_ids", "earliest_start_date"]
    dev = pd.read_parquet(ROOT / "data" / "candidate_detail.parquet", columns=cols)
    rel = pd.read_parquet(ROOT / "repro" / "data" / "candidate_detail.parquet",
                          columns=["candidate_id", "drug_name_raw", "indication", "trial_ids", "earliest_start_date"])
    key = lambda d: (d["trial_ids"].map(lambda x: "|".join(sorted(x))) + "##" + d["indication"].astype(str) + "##"
                     + d["drug_name_raw"].astype(str) + "##" + d["earliest_start_date"].astype(str))
    dev["k"], rel["k"] = key(dev), key(rel)
    prog = pd.read_csv(OUTDIR / "candidates.csv", usecols=["candidate_id"]).merge(
        rel[["candidate_id", "k"]], on="candidate_id").merge(dev.drop(columns=["candidate_id", "trial_ids"]).drop_duplicates("k"),
                                                             on="k", suffixes=("", "_dev"))
    prog["names"] = [sorted({n for n in (clean_name(a), clean_name(b)) if len(n) >= 4})
                     for a, b in zip(prog["drug_name"], prog["drug_name_raw_dev"] if "drug_name_raw_dev" in prog else prog["drug_name_raw"])]

    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    fetch(sorted({n for ns in prog["names"] for n in ns}), cache)
    # multi-word names that found nothing (e.g. "sacubitril valsartan") are retried word by word
    words = lambda n: [w for w in n.replace("-", " ").split() if len(w) >= 6 and w not in GENERIC]
    retry = sorted({w for ns in prog["names"] for n in ns if not cache.get(n) and " " in n for w in words(n)})
    fetch(retry, cache)
    stem = lambda n: n[:max(6, len(n) - 2)] + "*"
    misspelt = sorted({stem(n) for ns in prog["names"] for n in ns if " " not in n and len(n) >= 8 and not cache.get(n)})
    fetch(misspelt, cache)

    rows = []
    for r in prog.itertuples():
        labels = [l for n in r.names for l in cache.get(n, [])]
        if not labels:
            labels = [l for n in r.names if " " in n for w in words(n) for l in cache.get(w, [])]
        if not labels:
            labels = [l for n in r.names if " " not in n and len(n) >= 8 for l in cache.get(stem(n), [])]
        text = " ".join(l["indications"] for l in labels)
        terms = [t for t in (r.indication, r.mesh_indication) if isinstance(t, str) and t.strip()]
        auto = "no_label" if not labels else match(terms, text)
        rows.append({"candidate_id": r.candidate_id, "drug_query": "; ".join(r.names), "label_products": "; ".join(sorted({l["generic"].lower() or l["brand"].lower() for l in labels}))[:150],
                     "auto_match": auto})
    out = pd.DataFrame(rows)
    review = OUTDIR / "fda_review.csv"
    if review.exists():
        rv = pd.read_csv(review)
        out = out.merge(rv[["candidate_id", "decision", "note"]], on="candidate_id", how="left")
    else:
        out["decision"], out["note"] = None, None
    out["approved_for_indication"] = out["decision"].map({"approved": True, "not_approved": False}).fillna(out["auto_match"].eq("yes"))
    out.to_csv(OUTDIR / "fda_status.csv", index=False)
    print(out["auto_match"].value_counts().to_dict())


if __name__ == "__main__":
    main()
