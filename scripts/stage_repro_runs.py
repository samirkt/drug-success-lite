#!/usr/bin/env python3
"""Stage the re-baselined `repro/` outputs as a `runs_repro/` tree the figure pipeline can read.

    uv run python scripts/stage_repro_runs.py

The figure and analysis scripts key on the original experiment ids (`abl_md`, `abl_mdtpa`, ...)
and read `<runs>/<exp>/predictions.parquet`. `repro/` releases the same twelve models under
descriptive names. This copies them across under the old ids, alongside the HINT and ChemAP
transfer baselines (unchanged — they were not retrained), so that

    DSM_RUNS=runs_repro python figures_v3/make_curves_fig3_4.py

regenerates the figures from the re-baselined models without touching `runs/` or `runs_final/`.
"""

from __future__ import annotations

import datetime as dt
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REPRO = REPO / "repro"
SOURCE_RUNS = REPO / "runs"          # transfer baselines are copied from here, read-only
TARGET = REPO / "runs_repro"
# repro/ ships opaque drug keys (d00042__slug); the figure/analysis scripts here key on the
# original ids, so predictions are re-identified through the map the release builder wrote.
ID_MAP = REPO / "data" / "repro_drug_id_map.csv"

# released name in repro/ -> experiment id the figure scripts expect
NAME_MAP = {
    "molecule": "abl_molecule",
    "disease": "abl_disease",
    "admet": "abl_admet",
    "target": "abl_target",
    "pathway": "abl_pathway",
    "molecule_disease": "abl_md",
    "molecule_disease_admet": "abl_mda",
    "molecule_disease_target": "abl_mdt",
    "molecule_disease_pathway": "abl_mdp",
    "molecule_disease_target_pathway": "abl_mdtp",
    "full": "abl_mdtpa",
}
# not retrained in repro/; copied verbatim from runs/
BASELINES = ("hint_di_2019", "chemap_di_2019")

PROTECTED = {REPO / "runs", REPO / "runs_final", REPO / "runs_final_old", REPO / "runs_old"}


def main() -> None:
    if TARGET.resolve() in {p.resolve() for p in PROTECTED}:
        sys.exit(f"refusing to write into a protected run directory: {TARGET}")
    for src in (REPRO / "results", REPRO / "models"):
        if not src.exists():
            sys.exit(f"{src} not found — run repro/scripts/reproduce_main_results.py first")

    if not ID_MAP.exists():
        sys.exit(f"{ID_MAP} not found — run scripts/build_repro_release.py first")
    import pandas as pd
    idmap = pd.read_csv(ID_MAP).set_index("opaque_key")["original_key"]

    def reidentify(example_id: str) -> str:
        key, slug = example_id.split("__", 1)
        return f"{idmap[key]}__{slug}"

    TARGET.mkdir(exist_ok=True)
    staged = []
    for name, exp in NAME_MAP.items():
        preds = REPRO / "results" / f"{name}_predictions.parquet"
        metrics = REPRO / "results" / f"{name}_metrics.json"
        if not (preds.exists() and metrics.exists()):
            sys.exit(f"missing outputs for {name!r} in repro/results/")
        d = TARGET / exp
        d.mkdir(exist_ok=True)
        df = pd.read_parquet(preds)
        # repro/ names the row key `candidate_id`; the figure/analysis scripts here read `example_id`
        df = df.rename(columns={"candidate_id": "example_id"})
        df["example_id"] = df["example_id"].astype(str).map(reidentify)
        df.to_parquet(d / "predictions.parquet", index=False)
        shutil.copy2(metrics, d / "metrics.json")
        staged.append((exp, f"repro/results/{name}_* (ids re-identified)"))

    for exp in BASELINES:
        src = SOURCE_RUNS / exp
        d = TARGET / exp
        d.mkdir(exist_ok=True)
        for f in ("predictions.parquet", "metrics.json"):
            if not (src / f).exists():
                sys.exit(f"baseline {exp} missing {f} under runs/")
            shutil.copy2(src / f, d / f)
        staged.append((exp, f"runs/{exp}/ (unchanged transfer baseline)"))

    import json
    seed = json.loads((REPRO / "results" / "full_metrics.json").read_text()).get("seed")
    lines = [
        "# runs_repro/",
        "",
        f"Staged {dt.date.today().isoformat()} by `scripts/stage_repro_runs.py` from the",
        f"re-baselined models in `repro/` (seed {seed}). Read it with `DSM_RUNS=runs_repro`.",
        "",
        "Do not edit by hand — re-run the staging script after retraining in `repro/`.",
        "",
        "| experiment id | source |",
        "|---|---|",
        *[f"| `{exp}` | `{src}` |" for exp, src in staged],
    ]
    (TARGET / "README.md").write_text("\n".join(lines) + "\n")
    print(f"staged {len(staged)} runs -> {TARGET.relative_to(REPO)}/")
    for exp, src in staged:
        print(f"  {exp:<18} <- {src}")


if __name__ == "__main__":
    main()
