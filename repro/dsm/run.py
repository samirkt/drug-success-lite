"""The one entry point: resolve an experiment, run it, write standardized metrics.

`run_experiment(name)`:
  1. materialize the dataset (canonical example parquet) if needed,
  2. train + predict -> runs/<name>/predictions.parquet,
  3. evaluate -> runs/<name>/metrics.json (overall + per-phase, one schema).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from . import adapter, evaluate
from .config import RUNS_DIR
from .datasets import materialize
from .experiments import DATASETS, EXPERIMENTS, ExperimentSpec

logger = logging.getLogger(__name__)


def run_experiment(
    name: str,
    *,
    output_root: Optional[Path] = None,
    bootstrap_ci: int = 1000,
    force_materialize: bool = False,
) -> dict:
    if name not in EXPERIMENTS:
        raise KeyError(f"unknown experiment {name!r}; known: {sorted(EXPERIMENTS)}")
    spec: ExperimentSpec = EXPERIMENTS[name]
    out_dir = Path(output_root or RUNS_DIR) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "predictions.parquet"

    dataset_path = materialize(DATASETS[spec.dataset], force=force_materialize)

    logger.info("=== experiment %s: model=%s features=%s ===", name, spec.model, spec.features)
    adapter.run(
        dataset_path=dataset_path,
        features=list(spec.features),
        out_path=preds_path,
        model=spec.model,
        pca=spec.pca,
    )

    payload = {
        "experiment": name,
        "model": spec.model,
        "features": list(spec.features),
        "dataset": spec.dataset,
        **evaluate.evaluate_predictions(preds_path, bootstrap_ci=bootstrap_ci),
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2, default=str))
    o = payload["overall"]
    logger.info("%s: ROC-AUC=%.4f PR-AUC=%.4f F1=%.4f (n=%d) -> %s",
                name, o["roc_auc"], o["pr_auc"], o["f1"], payload["n"], out_dir / "metrics.json")
    return payload


def collect_results(output_root: Optional[Path] = None) -> list[dict]:
    """Scan runs/*/metrics.json into flat rows (overall metrics per experiment)."""
    root = Path(output_root or RUNS_DIR)
    rows: list[dict] = []
    for mj in sorted(root.glob("*/metrics.json")):
        try:
            d = json.loads(mj.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        o = d.get("overall", {})
        rows.append({
            "experiment": d.get("experiment", mj.parent.name),
            "model": d.get("model", ""),
            "dataset": d.get("dataset") or "",
            "n": d.get("n"),
            "n_pos": d.get("n_pos"),
            "roc_auc": o.get("roc_auc"),
            "pr_auc": o.get("pr_auc"),
            "f1": o.get("f1"),
            **{f"{m}_{b}": o.get(f"{m}_{b}")
               for m in ("roc_auc", "pr_auc", "f1") for b in ("lo", "hi")},
        })
    return rows


def reeval_all(*, output_root: Optional[Path] = None, bootstrap_ci: int = 1000) -> int:
    """Recompute metrics (with bootstrap CIs) from already-saved predictions — NO retraining."""
    root = Path(output_root or RUNS_DIR)
    n_reg = 0
    for name, spec in EXPERIMENTS.items():
        preds_path = root / name / "predictions.parquet"
        if not preds_path.exists():
            continue
        payload = {
            "experiment": name,
            "model": spec.model,
            "features": list(spec.features),
            "dataset": spec.dataset,
            **evaluate.evaluate_predictions(preds_path, bootstrap_ci=bootstrap_ci),
        }
        (root / name / "metrics.json").write_text(json.dumps(payload, indent=2, default=str))
        n_reg += 1
    return n_reg


def materialize_dataset(name: str, *, force: bool = False) -> Path:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(DATASETS)}")
    return materialize(DATASETS[name], force=force)
