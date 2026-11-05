#!/usr/bin/env python3
"""Repeat the evidence-stratified comparison with the full model (molecule, disease, target, pathway, ADMET).

No training: reuses the saved test predictions in runs_repro/abl_mdtpa and the levels from run.py.

    uv run python analysis/evidence_stratified/run.py        # first: writes evidence_by_pair.csv
    uv run python analysis/evidence_stratified/run_full.py

Pair rows hold one row per (drug, ICD set), keeping the first test row (as build_pairs.py does). The full model can
score duplicate rows differently, so averaging them is run as a sensitivity. Control: abl_md goes through the same
alignment and must reproduce the molecule+disease scores used in run.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
import run as base  # noqa: E402
from common import eligible, per_drug_stats, pooled_auc  # noqa: E402

RUNS = REPO / "runs_repro"
MD, FULL = "ours", "full"
MED_HI = 4.0


def test_rows() -> pd.DataFrame:
    d = pd.read_parquet(REPO / "data" / "datasets" / "ours_di.parquet",
                        columns=["example_id", "split", "drugbank_id", "icd_codes", "label"])
    d = d[d["split"] == "test"].copy()
    d["icd_key"] = d.icd_codes.map(lambda c: ";".join(sorted({str(x) for x in c})))
    return d


def attach(pairs: pd.DataFrame, tests: pd.DataFrame, exp: str, col: str, how: str = "first") -> pd.DataFrame:
    f = pd.read_parquet(RUNS / exp / "predictions.parquet")
    assert (f.example_id.astype(str).to_numpy() == tests.example_id.astype(str).to_numpy()).all(), exp
    t = tests.assign(y=f.y_proba.astype(float).to_numpy())
    agg = t.groupby(["drugbank_id", "icd_key"], sort=False).agg(y=("y", how), first_label=("label", "first")).reset_index()
    out = pairs.merge(agg, left_on=["drug", "icd_key"], right_on=["drugbank_id", "icd_key"], how="left", validate="1:1")
    assert out.y.notna().all() and (out.label == out.first_label).all(), f"{exp}: rows or labels do not match"
    return out.drop(columns=["drugbank_id", "first_label"]).rename(columns={"y": col})


def relabel(rows: list, tx_name: str = "txgnn") -> list:
    for r in rows:
        if "metric" in r:
            r["metric"] = r["metric"].replace("ours", "full").replace("txgnn", tx_name)
    return rows


def main() -> None:
    pairs = pd.read_csv(HERE / "evidence_by_pair.csv", keep_default_na=False)
    assert len(pairs) == 623 and len(eligible(pairs)) == 623
    tests = test_rows()

    # control: same alignment, molecule+disease run, against the scores run.py used
    ctrl = attach(pairs, tests, "abl_md", "ctrl")
    rho = ctrl[["ctrl", MD]].corr("spearman").iloc[0, 1]
    st = per_drug_stats(ctrl, ["ctrl", MD])
    a_ctrl, a_md = pooled_auc(st, "ctrl"), pooled_auc(st, MD)
    print(f"control abl_md: spearman with run.py scores {rho:.3f}; within-drug AUROC {a_ctrl:.3f} vs {a_md:.3f}")
    assert rho > 0.99 and abs(a_ctrl - a_md) < 0.005

    df = attach(pairs, tests, "abl_mdtpa", FULL)
    dup = tests[tests.duplicated(["drugbank_id", "icd_key"], keep=False)]
    n_dup = pairs.merge(dup[["drugbank_id", "icd_key"]].drop_duplicates(), left_on=["drug", "icd_key"],
                        right_on=["drugbank_id", "icd_key"]).shape[0]
    print(f"rows with duplicate test records: {n_dup} of {len(df)}")

    # run.py's functions read the module-level model name; point them at the full model. Levels are unchanged.
    base.OURS = FULL
    rows, tst, assigned = base.stratified("primary", df, "evidence", MED_HI)
    assert (assigned.level.to_numpy() == pairs.level.to_numpy()).all()
    models = [FULL, base.TX, base.PRIOR]
    info = {"all": {"evidence_range": "all", "n_rows": len(df), "n_rows_in_eligible_drugs": len(df),
                    "n_disease_sets": df.icd_key.nunique(), "approval_rate": df.label.mean()}}
    rows += base.group_rows("primary", {"all": per_drug_stats(df, models)}, models, base.TX, info)
    relabel(rows)

    # paired: full vs molecule+disease on identical comparisons
    pr, pt, _ = base.stratified("full_vs_molecule_disease", df, "evidence", MED_HI, tx=MD)
    models2 = [FULL, MD, base.PRIOR]
    pr += base.group_rows("full_vs_molecule_disease", {"all": per_drug_stats(df, models2)}, models2, MD, info)
    relabel(pr, "molecule_disease")

    sens_r, sens_t = [], []

    def add(name, data, ev, cut):
        r, t, _ = base.stratified(name, data, ev, cut)
        sens_r.extend(relabel(r))
        sens_t.extend(t)

    add("cut_0_1-3_4+", df, "evidence", 3)
    add("cut_0_1-7_8+", df, "evidence", 7)
    add("evidence_mean_per_node", df, "evidence_mean_node", base.cut_rule(df.evidence_mean_node))
    add("single_node_rows", df[df.single_node.astype(str) == "True"], "evidence", MED_HI)
    add("exact_icd_tier", df[df.map_tier == "exact"], "evidence", MED_HI)
    add("exclude_eligible_drugs_only", df, "evidence_ex_eligible", base.cut_rule(df.evidence_ex_eligible))
    add("average_duplicate_rows", attach(pairs, tests, "abl_mdtpa", FULL, "mean"), "evidence", MED_HI)
    r, t, comp, direction = base.all_comparison("all_comparisons", df, "evidence")
    assert len(comp) == 785
    sens_r += relabel(r)
    sens_t += t
    infl = base.influence(assigned, models)
    top = infl[infl.level == "low"].iloc[0]
    print(f"largest Low drug: {top.drug_name}, {top.share_of_level:.0%} of Low; full {top.ours:.3f} vs TxGNN {top.txgnn:.3f}; "
          f"Low gap without it {top.level_gap_without_drug:+.3f}")
    add("drop_largest_low_drug", df[df.drug != top.drug], "evidence", MED_HI)
    sens_t += base.macro_tests("macro_per_drug", assigned, models)

    pd.DataFrame(rows + pr).to_csv(HERE / "full_model_results.csv", index=False)
    pd.DataFrame(tst + pt).to_csv(HERE / "full_model_tests.csv", index=False)
    pd.concat([pd.DataFrame(sens_r).assign(kind="group"), pd.DataFrame(sens_t).assign(kind="test")]) \
        .to_csv(HERE / "full_model_sensitivity.csv", index=False)
    infl.to_csv(HERE / "full_model_influence.csv", index=False)

    pd.set_option("display.width", 220, "display.max_rows", 500, "display.max_columns", 30)
    print(pd.DataFrame(rows).pivot(index="level", columns="metric", values="est").round(3).to_string())
    a = pd.DataFrame(rows + pr)
    print(a[a.metric.isin(["full", "full-txgnn", "full-molecule_disease", "full-prior"])][
        ["analysis", "level", "metric", "n_drugs", "n_comparisons", "est", "lo", "hi"]].round(3).to_string(index=False))
    print("\nTESTS\n", pd.DataFrame(tst + pt).drop(columns="n_boot_valid").round(4).to_string(index=False))
    st = pd.DataFrame(sens_t)
    print("\nSENS TESTS\n", st[(~st.test.str.startswith("gap_")) | st.analysis.eq("macro_per_drug")].drop(columns="n_boot_valid").round(4).to_string(index=False))
    sr = pd.DataFrame(sens_r)
    print(sr[sr.metric == "full-txgnn"][["analysis", "level", "n_drugs", "n_comparisons", "est", "lo", "hi"]].round(3).to_string(index=False))
    print("direction", direction)


if __name__ == "__main__":
    main()
