"""Download pretrained ClinVec ICD-10-CM embeddings + node metadata (Harvard Dataverse, doi:10.7910/DVN/Z6H1A8)."""
import hashlib, json, urllib.request
from pathlib import Path

CACHE = Path(__file__).parent / "cache"
FILES = {  # name -> (dataverse file id, md5 from dataset listing)
    "ClinVec_icd10cm.csv": (11296214, "64fd2007750dd5fd3459b002d218190e"),
    "ClinGraph_nodes.csv": (11296211, "b71a71856410694eac071384e7ba4b96"),
}

def main():
    CACHE.mkdir(exist_ok=True)
    meta = {}
    for name, (fid, md5) in FILES.items():
        path = CACHE / name
        if not path.exists():
            req = urllib.request.Request(f"https://dataverse.harvard.edu/api/access/datafile/{fid}?format=original",
                                         headers={"User-Agent": "curl/8.0"})
            with urllib.request.urlopen(req) as r:
                path.write_bytes(r.read())
        got = hashlib.md5(path.read_bytes()).hexdigest()
        assert got == md5, f"{name}: md5 {got} != {md5}"
        meta[name] = {"md5": got, "bytes": path.stat().st_size}
    (CACHE / "download_meta.json").write_text(json.dumps(meta, indent=2))
    print(meta)

if __name__ == "__main__":
    main()
