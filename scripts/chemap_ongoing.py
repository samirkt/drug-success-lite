"""Score every Ongoing program with ChemAP and flag the ones with a live trial, in release ids.

One command, run from the development repo root:

    uv run python scripts/chemap_ongoing.py

It builds the ChemAP input (same SMILES/ICD cleaning as the ours_di dataset), runs the pretrained
ChemAP via chemap/run_experiment.py, and maps the scores onto the release's opaque candidate_ids.
The two tables match 1:1 on (NCT ids, indication, drug name, start date), which is unique in both.
Output: repro/analysis/ongoing_overlap/external_scores.csv  (candidate_id, chemap_prob, live_trial).
Trial status is not in the release snapshot, so it is exported here too.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from dsm.datasets import _flat_icd, _row_filter, _smiles_list, normalize_phase

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "repro" / "analysis" / "ongoing_overlap" / "external_scores.csv"
LIVE = ["Recruiting", "Active, not recruiting", "Active not recruiting"]
COLS = ["candidate_id", "outcome", "drug_name_raw", "indication", "trial_ids", "earliest_start_date"]


def key(df: pd.DataFrame) -> pd.Series:
    return (df["trial_ids"].map(lambda x: "|".join(sorted(x))) + "##" + df["indication"].astype(str)
            + "##" + df["drug_name_raw"].astype(str) + "##" + df["earliest_start_date"].astype(str))


def chemap_input(dev: pd.DataFrame, path: Path) -> None:
    """Canonical-schema parquet of Ongoing programs that ChemAP's runner reads (split == 'test')."""
    src = pd.read_parquet(ROOT / "data" / "candidate_detail.parquet")
    src = src[src["outcome"] == "Ongoing"].reset_index(drop=True)
    smiles = src["smiles_canonical" if "smiles_canonical" in src.columns else "smiles"].map(_smiles_list)
    icd = src["icd10_codes"].map(_flat_icd)
    keep, _, _ = _row_filter(smiles, icd)  # a structure and at least one ICD-10 code, like our model
    pd.DataFrame({
        "example_id": src["candidate_id"].astype(str), "label": 0,
        "phase": src["highest_phase"].map(normalize_phase), "smiles": smiles, "icd_codes": icd,
        "criteria": "", "split": "test",
    })[keep].to_parquet(path, index=False)


def main() -> None:
    dev = pd.read_parquet(ROOT / "data" / "candidate_detail.parquet", columns=COLS)
    rel = pd.read_parquet(ROOT / "repro" / "data" / "candidate_detail.parquet", columns=COLS)
    dev["k"], rel["k"] = key(dev), key(rel)
    assert dev["k"].is_unique and rel["k"].is_unique
    ids = dev.merge(rel, on="k", suffixes=("_dev", "_rel"))
    assert len(ids) == len(rel) and (ids["outcome_dev"] == ids["outcome_rel"]).all()

    with tempfile.TemporaryDirectory() as tmp:
        inp, pred = Path(tmp) / "ongoing.parquet", Path(tmp) / "pred.parquet"
        chemap_input(dev, inp)
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}  # let uv use chemap/'s own venv
        subprocess.run(["uv", "run", "--project", str(ROOT / "chemap"), "python", "run_experiment.py",
                        "--dataset", str(inp), "--out", str(pred)], cwd=str(ROOT / "chemap"), check=True, env=env)
        scores = pd.read_parquet(pred).rename(columns={"example_id": "candidate_id_dev", "y_proba": "chemap_prob"})

    trials = pd.read_parquet(ROOT / "data" / "trial_detail.parquet", columns=["candidate_id", "trial_status"])
    live = set(trials.loc[trials["trial_status"].isin(LIVE), "candidate_id"])
    out = ids[["candidate_id_dev", "candidate_id_rel"]].merge(scores[["candidate_id_dev", "chemap_prob"]], on="candidate_id_dev")
    out["live_trial"] = out["candidate_id_dev"].isin(live)
    out = out.rename(columns={"candidate_id_rel": "candidate_id"})[["candidate_id", "chemap_prob", "live_trial"]]
    assert out["candidate_id"].is_unique and out["chemap_prob"].notna().all()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"wrote {len(out)} programs ({int(out['live_trial'].sum())} with a live trial) -> {OUT}")


if __name__ == "__main__":
    main()
