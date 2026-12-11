#!/usr/bin/env python3
"""S0: archive the manuscript-v1 results and record checksums and the environment.

Copies small result files into validation/archive/manuscript_v1/ (tracked in git). Large or private inputs
(model-ready parquets, upstream pipeline outputs, the manuscript docx) are recorded by sha256 only. Read-only with
respect to repro/ and every source file.

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/s0/archive.py
    cd validation/archive/manuscript_v1 && shasum -a 256 -c MANIFEST.sha256      # verify copied files
"""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "validation" / "archive" / "manuscript_v1"
MANUSCRIPT = Path.home() / "Downloads" / "LOA_Prediction_Manuscript_Clinical_Translation_Revised.docx"

COPY = (
    sorted((REPO / "repro" / "results").glob("*_predictions.parquet"))
    + [REPO / "repro" / "results" / "ablation_summary.csv"]
    + sorted((REPO / "paper_figures" / "fig3_program_prioritization" / "data").glob("*.csv"))
    + [REPO / "paper_figures" / "fig4_topk_approval_rate" / f for f in ("results.csv", "comparisons.csv")]
    + [REPO / "analysis" / "brier_comparison" / f for f in ("results.csv", "comparisons.csv", "sensitivity.csv", "scores.parquet")]
    + [REPO / "analysis" / "baseline_incremental_value" / f for f in ("results_temporal.csv", "results_cv.csv")]
    + [REPO / "analysis" / "cluster_ci" / f for f in ("results.csv", "figure_cis.csv")]
    + [HERE / "manuscript_numbers.csv"]
)
HASH_ONLY = (
    sorted((REPO / "repro" / "data").glob("*.parquet"))
    + sorted((REPO / "repro" / "models").glob("*.pkl"))
    + [REPO.parent / "drug-success-report" / "outputs" / f for f in ("candidate_detail.parquet", "trial_detail.parquet")]
    + [MANUSCRIPT]
)
PACKAGES = ("numpy", "pandas", "scikit-learn", "xgboost", "scipy", "pyarrow", "matplotlib")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    for src in COPY:
        rel = src.relative_to(REPO)
        dst = OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        assert sha256(src) == sha256(dst)
        lines.append(f"{sha256(dst)}  {rel}")
    (OUT / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")

    ext = []
    for p in HASH_ONLY:
        name = p.relative_to(REPO.parent) if REPO.parent in p.parents else p.name
        ext.append(f"{sha256(p)}  {p.stat().st_size:>12d}  {name}")
    (OUT / "EXTERNAL.sha256").write_text(
        "# sha256  bytes  path (not copied: large, regenerable or private). Paths relative to the projects folder.\n"
        + "\n".join(ext) + "\n")

    git = lambda *a: subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()  # noqa: E731
    env = [
        f"date_utc: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"git_commit: {git('rev-parse', 'HEAD')}",
        f"git_dirty_files: {len(git('status', '--porcelain').splitlines())}",
        f"uv.lock sha256: {sha256(REPO / 'uv.lock')}",
        f"repro/uv.lock sha256: {sha256(REPO / 'repro' / 'uv.lock')}",
        f"python: {sys.version.split()[0]}",
        f"platform: {platform.platform()}",
        *(f"{p}: {md.version(p)}" for p in PACKAGES),
        "",
        "Reproduction checks (S0):",
        "- repro/tests: 9 passed (artifacts reproduce reported predictions bit-for-bit; training deterministic)",
        "- retrain from scratch (copy of repro/, its own uv env): all 11 *_predictions.parquet and ablation_summary.csv identical",
        "- reran baseline_incremental_value, brier_comparison, fig3 run_selection, fig4 run, cluster_ci: outputs identical",
        "  (cluster_ci/run.py needs DSM_RUNS=runs_repro; figure_cis.py uses the default runs/; see DEVIATIONS.md)",
        "- manuscript reconciliation: see manuscript_numbers.csv",
    ]
    (OUT / "ENV.txt").write_text("\n".join(env) + "\n")
    print(f"archived {len(COPY)} files, hashed {len(HASH_ONLY)} external files -> {OUT}")


if __name__ == "__main__":
    main()
