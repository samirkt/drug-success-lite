"""Contract tests for the minimal reproduction pipeline.

Covers the two things that must never drift: the materialized cohort (row counts,
label policy, temporal split) and cross-process training determinism.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from dsm.config import CANDIDATE_DETAIL
from dsm.datasets import CANONICAL_CORE
from dsm.evaluate import evaluate_predictions
from dsm.experiments import DATASETS
from dsm.run import materialize_dataset

pytestmark = pytest.mark.skipif(
    not CANDIDATE_DETAIL.exists(),
    reason=f"input not present at {CANDIDATE_DETAIL}",
)

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return pd.read_parquet(materialize_dataset("ours_di"))


def test_canonical_schema(dataset):
    for col in CANONICAL_CORE:
        assert col in dataset.columns
    assert dataset["split"].isin({"train", "test"}).all()
    assert dataset["label"].isin({0, 1}).all()
    assert dataset["phase"].isin(
        {"P1", "P2", "P3", "P4", "P1P2", "P2P3", "EarlyP1", "other"}).all()
    # the row filter is what makes the cohort: both inputs must be non-empty
    assert (dataset["smiles"].map(len) > 0).all()
    assert (dataset["icd_codes"].map(len) > 0).all()
    assert not dataset["example_id"].duplicated().any()


def test_cohort_is_frozen(dataset):
    """The published cohort: 14,134 rows split 11,497 / 2,637 at the 2019 cutoff."""
    assert len(dataset) == 14134
    train, test = dataset[dataset.split == "train"], dataset[dataset.split == "test"]
    assert (len(train), len(test)) == (11497, 2637)
    assert (int(train.label.sum()), int(test.label.sum())) == (1845, 624)
    assert train.earliest_start_date.map(lambda d: d.year).max() == 2019
    assert test.earliest_start_date.map(lambda d: d.year).min() == 2020


def test_adapter_runs(tmp_path, dataset):
    from dsm import adapter

    out = tmp_path / "predictions.parquet"
    adapter.run(dataset_path=DATASETS["ours_di"].path(),
                features=["molecule", "disease"], out_path=out, pca=50)
    preds = pd.read_parquet(out)
    assert list(preds.columns) == ["example_id", "label", "phase", "y_proba"]
    assert len(preds) == 2637
    m = evaluate_predictions(preds)
    assert math.isfinite(m["overall"]["roc_auc"]) and 0.5 < m["overall"]["roc_auc"] < 1.0
    assert m["per_phase"]


_DETERMINISM_SNIPPET = """
import sys, pandas as pd
sys.path.insert(0, {repo!r})
from dsm.adapter import fit_encoders_clf
from dsm.experiments import DATASETS
df = pd.read_parquet(DATASETS["ours_di"].path())
tr = df[df.split == "train"].reset_index(drop=True)
te = df[df.split == "test"].reset_index(drop=True)
pipe, clf = fit_encoders_clf(tr, ["molecule", "disease"], pca=50)
print(repr(float(clf.predict_proba(pipe.transform(te))[:, 1].sum())))
"""


def test_training_is_deterministic_across_processes(dataset):
    """Two fresh interpreters must agree exactly.

    They only do so because the encoder vocabularies are ranked with an explicit
    tie-break (`encoders.rank_vocab`). Ordering them by `Counter.most_common`
    alone makes the fitted column order depend on PYTHONHASHSEED, which moves
    ROC-AUC by ~0.01 between runs.
    """
    snippet = _DETERMINISM_SNIPPET.format(repo=str(REPO))
    outs = [
        subprocess.run([sys.executable, "-c", snippet], cwd=REPO,
                       capture_output=True, text=True, check=True).stdout.strip()
        for _ in range(2)
    ]
    assert outs[0] == outs[1], f"nondeterministic across processes: {outs}"
