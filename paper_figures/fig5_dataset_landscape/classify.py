#!/usr/bin/env python3
"""ClassyFire superclasses for every unique standardized structure in the dataset (the only networked step).

    uv run python paper_figures/fig5_dataset_landscape/classify.py [--retry-unclassified] [--batch 1000]

Cache: classyfire_cache.json next to this file, keyed by InChIKey (RDKit, from smiles_canonical). It is written
atomically after every request that adds results, so an interrupted run resumes without re-fetching:
  {"entries": {inchikey: {smiles, status: ok|unclassified, kingdom, superclass, class, reason}},
   "queries": {query_id: [inchikey, ...]}}   # batch queries already submitted (polled again, never resubmitted)
Step 1: batch POST /queries.json (<= --batch structures per query), poll until Done, read result pages.
Step 2: for keys still missing, GET /entities/<InChIKey>.json (precomputed entries).
Anything still without a superclass is stored as "unclassified" with a reason.
All requests are throttled to one every THROTTLE seconds and retried with exponential backoff on transient errors.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
DATASET = HERE.parent.parent / "data" / "datasets" / "ours_di.parquet"
CACHE = HERE / "classyfire_cache.json"
BASE = "http://classyfire.wishartlab.com"
THROTTLE = 5.0
RETRIES = int(os.environ.get("CF_RETRIES", 5))
TRANSIENT = {429, 500, 502, 503, 504}
OUTAGE_WAIT = 60  # seconds between attempts once a lookup has exhausted its retries


class Client:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers.update({"Accept": "application/json", "User-Agent": "classyfire-batch-client"})
        self.last = 0.0
        self.n = 0
        self.t0 = time.time()

    def req(self, method, path, **kw):
        """Throttled request with retries. Returns the Response for any non-transient status (incl. 404)."""
        for attempt in range(RETRIES + 1):
            wait = self.last + THROTTLE - time.time()
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            self.n += 1
            try:
                r = self.s.request(method, BASE + path, timeout=60, **kw)
                if r.status_code not in TRANSIENT or attempt == RETRIES:
                    return r  # a persistent HTTP error is returned to the caller, which records it
                err = f"HTTP {r.status_code}"
            except requests.RequestException as e:  # no response at all: network down or host unreachable
                err = type(e).__name__
                if attempt == RETRIES:
                    raise RuntimeError(f"{method} {path} failed after {RETRIES} retries: {err}")
            back = THROTTLE * 2 ** attempt
            log(f"  transient error ({err}) on {method} {path}; retry {attempt + 1}/{RETRIES} in {back:.0f}s")
            time.sleep(back)


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def load_cache():
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    return {"entries": {}, "queries": {}}


def save_cache(c):
    tmp = CACHE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(c, indent=1, sort_keys=True))
    os.replace(tmp, CACHE)


def name(node):
    return node.get("name") if isinstance(node, dict) else None


def entry_from(ent, smiles):
    sc = name(ent.get("superclass"))
    e = {"smiles": smiles, "kingdom": name(ent.get("kingdom")), "superclass": sc, "class": name(ent.get("class"))}
    e.update({"status": "ok"} if sc else {"status": "unclassified", "reason": "no superclass returned"})
    return e


def structures():
    """{inchikey: smiles} over the unique smiles_canonical; structures RDKit cannot key are returned separately."""
    smi = sorted(pd.read_parquet(DATASET, columns=["smiles_canonical"])["smiles_canonical"].unique())
    keys, bad = {}, []
    for s in smi:
        m = Chem.MolFromSmiles(s)
        k = Chem.MolToInchiKey(m) if m is not None else ""
        if k:
            keys.setdefault(k, s)  # distinct canonical SMILES can share an InChIKey; first one is submitted
        else:
            bad.append(s)
    return smi, keys, bad


# Same ClassyFire superclass under an older capitalisation in some DrugBank exports (mostly peptides).
SUPERCLASS_ALIASES = {"Organic Acids": "Organic acids and derivatives"}


def seed_from_csv(path: Path, keys: dict, E: dict) -> None:
    """Fill missing or unclassified cache entries from a local file of DrugBank ClassyFire labels
    (columns drug_id, cf_superclass, cf_class, inchi). Matched by InChIKey (from the file's InChI) first, then by
    the dataset's DrugBank ID for the structure. Entries already classified by the API are never overwritten."""
    f = pd.read_csv(path, usecols=["drug_id", "cf_superclass", "cf_class", "inchi"], dtype=str)
    f = f[f["cf_superclass"].notna()].drop_duplicates()
    f["cf_superclass"] = f["cf_superclass"].replace(SUPERCLASS_ALIASES)

    def ik(i):
        try:
            return Chem.InchiToInchiKey(i) if isinstance(i, str) else None
        except Exception:
            return None

    f["ik"] = f["inchi"].map(ik)
    by_ik = f.dropna(subset=["ik"]).drop_duplicates("ik").set_index("ik")
    by_id = f.drop_duplicates("drug_id").set_index("drug_id")
    d = pd.read_parquet(DATASET, columns=["smiles_canonical", "drugbank_id"]).dropna().drop_duplicates()
    ids_of = d.groupby("smiles_canonical")["drugbank_id"].agg(sorted).to_dict()
    n = {"inchikey": 0, "drugbank_id": 0}
    for k, smi in keys.items():
        if k in E and E[k]["status"] == "ok":
            continue
        row, how = (by_ik.loc[k], "inchikey") if k in by_ik.index else (None, None)
        if row is None:
            hit = [i for i in ids_of.get(smi, []) if i in by_id.index]
            if hit:
                row, how = by_id.loc[hit[0]], "drugbank_id"
        if row is not None:
            E[k] = {"smiles": smi, "status": "ok", "kingdom": None, "superclass": row["cf_superclass"],
                    "class": row["cf_class"] if isinstance(row["cf_class"], str) else None,
                    "source": f"{path.name} ({how} match)"}
            n[how] += 1
    log(f"seeded from {path.name}: {n['inchikey']} by InChIKey, {n['drugbank_id']} by DrugBank ID")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retry-unclassified", action="store_true")
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--seed-csv", type=Path, help="local ClassyFire labels to load before querying the API")
    args = ap.parse_args()

    smi, keys, bad = structures()
    total = len(keys)
    cache = load_cache()
    E = cache["entries"]
    if args.retry_unclassified:
        for k in [k for k, v in E.items() if v["status"] != "ok"]:
            del E[k]
    if args.seed_csv:
        seed_from_csv(args.seed_csv, keys, E)
        save_cache(cache)
    cl = Client()

    def status(phase):
        ok = sum(v["status"] == "ok" for k, v in E.items() if k in keys)
        un = sum(v["status"] != "ok" for k, v in E.items() if k in keys)
        el = time.time() - cl.t0
        log(f"{phase} | classified {ok}/{total}, unclassified {un}, requests {cl.n}, elapsed {el / 60:.1f} min")

    log(f"{len(smi)} unique canonical SMILES -> {total} InChIKeys ({len(bad)} not parseable by RDKit); "
        f"{sum(k in E for k in keys)} already cached")
    todo = [k for k in keys if k not in E]

    # ---- step 1: batch queries (resume pending ones first, then submit the rest)
    pending_in_queries = {k for ks in cache["queries"].values() for k in ks}
    new = [k for k in todo if k not in pending_in_queries]
    for i in range(0, len(new), args.batch):
        chunk = new[i:i + args.batch]
        body = {"label": f"dataset_{i // args.batch}", "query_type": "STRUCTURE",
                "query_input": "\n".join(f"{k}\t{keys[k]}" for k in chunk)}
        try:
            r = cl.req("POST", "/queries.json", json=body)
        except RuntimeError as e:
            log(f"batch submission unreachable ({e}); all remaining structures go to the per-InChIKey fallback")
            break
        if r.status_code not in (200, 201):
            # seen 2026-12-11: HTTP 500 even for a single structure, so the endpoint itself was down
            log(f"batch submission failed (HTTP {r.status_code}); all remaining structures go to the "
                f"per-InChIKey fallback")
            break
        qid = str(r.json()["id"])
        cache["queries"][qid] = chunk
        save_cache(cache)
        log(f"submitted query {qid} with {len(chunk)} structures")

    for qid in list(cache["queries"]):
        qkeys = cache["queries"][qid]
        want = {k for k in qkeys if k not in E}
        # poll until Done
        poll_start = time.time()
        while True:
            r = cl.req("GET", f"/queries/{qid}.json")
            if r.status_code != 200:
                log(f"query {qid}: HTTP {r.status_code}; dropping it (keys go to the fallback)")
                break
            q = r.json()
            st = q.get("classification_status")
            if st == "Done":
                break
            log(f"query {qid}: status '{st}', waited {(time.time() - poll_start) / 60:.1f} min")
            time.sleep(25)  # +5 s throttle = one poll every ~30 s
        if r.status_code != 200:
            del cache["queries"][qid]
            save_cache(cache)
            continue
        npages = q.get("number_of_pages") or 1
        log(f"query {qid}: Done; {q.get('number_of_elements')} elements over {npages} pages, "
            f"{len(q.get('invalid_entities') or [])} invalid")
        page_t0, page_n = time.time(), 0
        for p in range(1, npages + 1):
            if not want:
                break
            r = q if p == 1 else None
            if r is None:
                resp = cl.req("GET", f"/queries/{qid}.json", params={"page": p})
                if resp.status_code != 200:
                    log(f"query {qid} page {p}: HTTP {resp.status_code}; skipping")
                    continue
                r = resp.json()
            page_n += 1
            ents = r.get("entities") or []
            for ent in ents:
                k = ent.get("identifier")
                if k not in want:  # fall back to ClassyFire's own InChIKey for the entity
                    k = (ent.get("inchikey") or "").replace("InChIKey=", "")
                if k in want:
                    E[k] = entry_from(ent, keys[k])
                    want.discard(k)
            save_cache(cache)
            per = (time.time() - page_t0) / page_n
            status(f"query {qid} page {p}/{npages} ({len(ents)} entities), ETA for this query "
                   f"{per * (npages - p) / 60:.1f} min")
        del cache["queries"][qid]
        save_cache(cache)

    # ---- step 2: per-InChIKey fallback
    missing = [k for k in keys if k not in E]
    if missing:
        log(f"fallback: {len(missing)} structures via /entities/<InChIKey>.json "
            f"(~{len(missing) * THROTTLE / 60:.0f} min)")
    for j, k in enumerate(missing, 1):
        while True:  # wait out network/server outages instead of exiting (the cache already holds all progress)
            try:
                r = cl.req("GET", f"/entities/{k}.json")
                break
            except RuntimeError as e:
                log(f"  {e}; network unavailable, retrying in {OUTAGE_WAIT}s")
                time.sleep(OUTAGE_WAIT)
        if r.status_code == 200:
            try:
                E[k] = entry_from(r.json(), keys[k])
            except ValueError:
                E[k] = {"smiles": keys[k], "status": "unclassified", "reason": "unparseable entity response"}
        else:
            E[k] = {"smiles": keys[k], "status": "unclassified", "reason": f"entity lookup HTTP {r.status_code}"}
        save_cache(cache)
        if j % 10 == 0 or j == len(missing):
            status(f"fallback {j}/{len(missing)}, ETA {(len(missing) - j) * THROTTLE / 60:.1f} min")

    for s in bad:
        E.setdefault(f"NOKEY:{s}", {"smiles": s, "status": "unclassified", "reason": "RDKit could not parse"})
    save_cache(cache)
    status("finished")


if __name__ == "__main__":
    sys.exit(main())
