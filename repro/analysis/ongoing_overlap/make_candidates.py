"""Build the list of eligible ongoing programs, score them with our model, and write the LLM input.

    python analysis/ongoing_overlap/make_candidates.py

Eligible = outcome still Ongoing, a molecular structure, at least one ICD-10 code, earliest trial
started after TIME_SPLIT_YEAR (the rule that defines data/test.parquet), and at least one live trial.
Programs whose drug already has a US label for the program's disease are then excluded, so what remains is
still ongoing. Trial status and ChemAP scores are not in the release snapshot; they come from
external_scores.csv (scripts/chemap_ongoing.py in the development repo). The approval flags come from
fda_status.csv (scripts/fda_label_check.py, openFDA labels plus manual review in fda_review.csv).

Writes: llm_input.csv + llm_prompt.md (what the LLMs were given and asked: all eligible programs, before the
exclusion), candidates.csv (still-ongoing programs with scores), excluded_approved.csv (the excluded programs).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from config import MODELS_DIR, TIME_SPLIT_YEAR  # noqa: E402
from data import flat_icd  # noqa: E402
from train import load_artifact, score  # noqa: E402

PROMPT = """\
You are a drug-development analyst. The attached CSV (llm_input.csv) lists drug-indication programs
that are still in clinical development, so their outcome is not yet known. For every row, estimate
the probability (0 to 1) that the drug is eventually approved by the FDA for that indication.

Use your own knowledge of the drug, the disease and the development landscape. Do not assume any
model scores exist. Do not look up current trial results; use what you know.

Output: write a downloadable CSV file named predictions.csv with exactly one row per input row and
the header
candidate_id,prob,rationale
Copy candidate_id exactly as given. Keep each rationale under 15 words. Include ALL rows; do not
stop early or sample. If you cannot create a file, reply with the CSV in blocks of 200 rows and wait
for me to say "continue" between blocks. When you finish, state how many rows you wrote.
"""


def main() -> None:
    src = pd.read_parquet(HERE.parents[1] / "data" / "candidate_detail.parquet")
    src = src[src["outcome"] == "Ongoing"].assign(icd_codes=lambda d: d["icd10_codes"].map(flat_icd))
    src = src[src["molecule_fp"].notna() & (src["icd_codes"].map(len) > 0)]
    src["start_year"] = pd.to_datetime(src["earliest_start_date"]).dt.year
    src = src[src["start_year"] > TIME_SPLIT_YEAR]

    ext = pd.read_csv(HERE / "external_scores.csv")
    src = src.merge(ext[ext["live_trial"]][["candidate_id", "chemap_prob"]], on="candidate_id", validate="1:1")
    src = src.sort_values("candidate_id").reset_index(drop=True)
    src[["candidate_id", "drug_name_raw", "indication"]].rename(columns={"drug_name_raw": "drug"}).to_csv(HERE / "llm_input.csv", index=False)

    fda = pd.read_csv(HERE / "fda_status.csv")
    src = src.merge(fda[["candidate_id", "approved_for_indication", "label_products", "note"]], on="candidate_id", validate="1:1")
    src[src["approved_for_indication"]][["candidate_id", "drug_name_raw", "indication", "start_year", "label_products", "note"]].to_csv(
        HERE / "excluded_approved.csv", index=False)
    n_eligible, src = len(src), src[~src["approved_for_indication"]].reset_index(drop=True)

    src["ours_prob"] = score(load_artifact(MODELS_DIR / "molecule_disease.pkl"), src[["molecule_fp", "icd_codes"]])
    src["nct_ids"] = src["trial_ids"].map(lambda x: "; ".join(sorted(set(x))))
    src[["candidate_id", "drug_name_raw", "indication", "start_year", "nct_ids", "ours_prob", "chemap_prob"]].to_csv(
        HERE / "candidates.csv", index=False)
    (HERE / "llm_prompt.md").write_text(PROMPT)
    print(f"{n_eligible} eligible programs, {n_eligible - len(src)} already approved for the disease and excluded, {len(src)} still ongoing -> {HERE}/")


if __name__ == "__main__":
    main()
