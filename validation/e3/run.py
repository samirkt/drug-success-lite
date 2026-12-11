#!/usr/bin/env python3
"""E3 Part B: add unresolved (Ongoing) programs that started 2020-2021 to the mature test cohort (PROTOCOL 2, E3-B).

Endpoint: approved by May 2026 (Ongoing = 0). Frozen models, no retraining. Part A was dropped (DEVIATIONS D11).

Steps
  1. Cohort: repro/src/data.py:canonical_frame with LabelConfig(ongoing_policy="fail") (read-only import), i.e. the
     same structure/ICD filters and temporal split, with Ongoing kept as negatives.
     Gate: the default policy ("drop") reproduces repro/data/test.parquet ids and labels exactly, and the "fail"
     frame contains every one of them with unchanged labels.
  2. Scores: frozen md and full artifacts (raw predict_proba, the E2 basis); combined/drug/disease rates refit on
     the unchanged training pool (train + validation). Frozen test rows and the added rows are scored as separate
     batches (the released pipelines are batch-dependent at float32 rounding). Gate: on resolved test rows they equal E2's scores exactly.
  3. Evaluate the mature cohort (starts 2020-2021) resolved-only vs resolved + unresolved, re-ranked within each:
     harness.ranking, B = 2,000, seed 0. Holm family (protocol): full - combined and full - md, top-10%, expanded.

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/e3/run.py
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "validation"))
sys.path.insert(0, str(REPO / "repro" / "src"))
import harness as H  # noqa: E402

C = H.C
RES, PRED = HERE / "results", HERE / "predictions"
METHODS = ["full", "md", "combined", "drug_rate", "disease"]
REF = "combined"


def build() -> pd.DataFrame:
    from config import LabelConfig, MODELS_DIR, TEST_PATH, TRAIN_PATH, VALIDATION_PATH
    from data import canonical_frame, load_split
    from train import load_artifact, score

    frozen = load_split(TEST_PATH)
    d0, _, te0 = canonical_frame(LabelConfig())
    t0 = d0.iloc[te0].reset_index(drop=True)
    assert (t0["candidate_id"].to_numpy() == frozen["candidate_id"].to_numpy()).all()
    assert (t0["label"].to_numpy() == frozen["label"].to_numpy()).all()

    d1, _, te1 = canonical_frame(LabelConfig(ongoing_policy="fail"))
    t = d1.iloc[te1].reset_index(drop=True)
    t["resolved"] = t["candidate_id"].isin(set(frozen["candidate_id"]))
    chk = t[t.resolved].set_index("candidate_id")["label"].reindex(frozen["candidate_id"])
    assert chk.notna().all() and (chk.to_numpy() == frozen["label"].to_numpy()).all()
    assert (t.loc[~t.resolved, "label"] == 0).all()

    # The released pipelines are batch-dependent at float32 rounding (PCA), which flips some XGBoost splits
    # (DEVIATIONS S3-1). Resolved rows are therefore scored as the frozen test batch (= E2 scores exactly) and the
    # added unresolved rows as one separate batch.
    for m, art in (("md", "molecule_disease"), ("full", "full")):
        a = load_artifact(MODELS_DIR / f"{art}.pkl")
        s = pd.Series(score(a, frozen, raw=True), index=frozen["candidate_id"].to_numpy())
        un = t[~t.resolved]
        s = pd.concat([s, pd.Series(score(a, un.reset_index(drop=True), raw=True), index=un["candidate_id"].to_numpy())])
        t[m] = s.loc[t["candidate_id"]].to_numpy()

    pool = pd.concat([load_split(TRAIN_PATH), load_split(VALIDATION_PATH)], ignore_index=True)
    for df in (pool, t):
        df["drug"] = df["candidate_id"].str.split("__").str[0]
        df["cat"] = df["icd_codes"].map(C.flat).map(C.cat_key)
        df["label"] = df["label"].astype(int)
    assert not pool["candidate_id"].isin(t["candidate_id"]).any()
    b, _ = C.baselines(pool, t, 1, grouped=False, seed=0)
    for m in ("combined", "drug_rate", "disease"):
        t[m] = b[m].to_numpy()
    t["start_year"] = pd.to_datetime(t["earliest_start_date"]).dt.year

    e2 = pd.read_parquet(REPO / "validation" / "e2" / "predictions" / "scores_test.parquet").set_index("candidate_id")
    r = t[t.resolved].set_index("candidate_id").loc[e2.index]
    for m in METHODS:
        diff = np.abs(r[m].to_numpy() - e2[m].to_numpy()).max()
        assert diff < 1e-12, (m, diff)
    print("gates passed: cohort rebuild = frozen test; scores on resolved rows = E2 (max diff < 1e-12)")
    return t[["candidate_id", "label", "resolved", "drug", "start_year", *METHODS]]


def main() -> None:
    t = build()
    PRED.mkdir(exist_ok=True)
    t.to_parquet(PRED / "scores_test_with_ongoing.parquet", index=False)
    mat = t[t.start_year.between(2020, 2021)]
    cohorts = {"resolved": mat[mat.resolved], "expanded": mat}
    curves, levels, diffs, desc = [], [], [], []
    for name, u in cohorts.items():
        cu, lev, dif = H.ranking(u, METHODS, REF, pairs=[("full", "md")], B=2000, seed=0)
        curves.append(cu.assign(cohort=name)), levels.append(lev.assign(cohort=name)), diffs.append(
            dif.assign(cohort=name))
        desc.append({"cohort": name, "n": len(u), "n_drugs": u.drug.nunique(), "n_approved": int(u.label.sum()),
                     "prevalence": u.label.mean(), "n_unresolved": int((~u.resolved).sum())})
    # unresolved share by start year and in each method's top 10% of the expanded cohort
    for y in (2020, 2021):
        u = mat[mat.start_year == y]
        desc.append({"cohort": f"expanded_{y}", "n": len(u), "n_drugs": u.drug.nunique(),
                     "n_approved": int(u.label.sum()), "prevalence": u.label.mean(),
                     "n_unresolved": int((~u.resolved).sum())})
    k = int(np.ceil(0.10 * len(mat)))
    top = [{"method": m, "k": k, "unresolved_share_top10": float((~mat.nlargest(k, m).resolved).mean()),
            "unresolved_share_cohort": float((~mat.resolved).mean())} for m in METHODS]

    lev, dif = pd.concat(levels, ignore_index=True), pd.concat(diffs, ignore_index=True)
    dif["holm_family"] = (dif.cohort == "expanded") & (dif.metric == "top10") & (dif.a == "full") & dif.b.isin(
        ["combined", "md"])
    dif["p_holm"] = np.nan
    dif.loc[dif.holm_family, "p_holm"] = H.holm(dif.loc[dif.holm_family, "p"].to_numpy())

    RES.mkdir(exist_ok=True)
    pd.concat(curves, ignore_index=True).to_csv(RES / "curves.csv", index=False)
    lev.to_csv(RES / "levels.csv", index=False)
    dif.to_csv(RES / "differences.csv", index=False)
    pd.DataFrame(desc).to_csv(RES / "cohorts.csv", index=False)
    pd.DataFrame(top).to_csv(RES / "top10_composition.csv", index=False)

    f = lambda x: f"{x:.4f}"  # noqa: E731
    print(pd.DataFrame(desc).to_string(index=False, float_format=f))
    print(lev[lev.metric.isin(["top10", "auroc", "pr_auc"])].pivot_table(
        index="method", columns=["cohort", "metric"], values="estimate").to_string(float_format=f))
    print(dif[dif.metric.isin(["top10", "auroc"])][["cohort", "metric", "a", "b", "diff", "lo", "hi", "p", "p_holm"]]
          .to_string(index=False, float_format=f))
    print(pd.DataFrame(top).to_string(index=False, float_format=f))


if __name__ == "__main__":
    main()
