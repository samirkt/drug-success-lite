#!/usr/bin/env python3
"""E2 step 4-5: harness gate, then every model and baseline on the same cohorts (PROTOCOL 2, E2).

Gate: the harness, run with the manuscript's settings (B = 1,000, seed 0) on the Fig 3 methods, must reproduce the
frozen paper_figures/fig3_program_prioritization/data/{curves,comparisons}{,_2020_2021}.csv exactly. Nothing else
runs until it passes.

Evaluation (B = 2,000, seed 0): full, md, combined, drug_rate, disease, logreg (MD features), molecule-only XGBoost,
disease-only XGBoost, random. Cohorts: test (2,637) and mature test (2020-21, 1,486; re-ranked within it).
Reference = strongest baseline from strongest_baseline.json (chosen on training CV and committed first).
Holm family: full - each other method, top-10%, test cohort. Probability metrics on the mature cohort only.

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/e2/run.py
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "validation"))
import harness as H  # noqa: E402

C = H.C
F3 = REPO / "paper_figures" / "fig3_program_prioritization" / "data"
RES, PRED = HERE / "results", HERE / "predictions"
FIG3_METHODS = ["full", "md", "combined", "drug_rate", "disease"]
METHODS = ["full", "md", "combined", "drug_rate", "disease", "logreg", "molecule", "disease_xgb"]
COHORTS = {"test": (None, (2637, 1137, 624)), "mature": ((2020, 2021), (1486, 798, 210))}


def load() -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location("biv_run", REPO / "analysis" / "baseline_incremental_value" / "run.py")
    biv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(biv)
    train, test = biv.load()  # full, md = raw released-model scores; training labels only for the rates
    b, _ = C.baselines(train, test, 1, grouped=False, seed=0)
    t = pd.concat([test, b[["disease", "drug_rate", "combined"]]], axis=1)

    lr = pd.read_parquet(PRED / "logreg_md.parquet")
    xs = pd.read_parquet(PRED / "xgb_single_group.parquet")
    br = pd.read_parquet(REPO / "analysis" / "brier_comparison" / "scores.parquet")
    for d in (lr, xs, br):
        assert (d["candidate_id"].to_numpy() == t["candidate_id"].to_numpy()).all()
        assert (d["label"].to_numpy() == t["label"].to_numpy()).all()
    t["logreg"] = lr["y_score"].to_numpy()
    t["molecule"] = xs["molecule_raw"].to_numpy()
    t["disease_xgb"] = xs["disease_xgb_raw"].to_numpy()
    t["start_year"] = br["start_year"].to_numpy()
    # calibrated probabilities (mature-cohort metrics only)
    for m in ("full", "md", "disease", "drug_rate", "combined"):
        t[f"{m}_prob"] = br[m].to_numpy()
    assert np.allclose(br["full_raw"], t["full"]) and np.allclose(br["md_raw"], t["md"])
    assert np.allclose(br["disease"], t["disease"]) and np.allclose(br["drug_rate"], t["drug_rate"])
    t["logreg_prob"] = lr["y_proba_calibrated"].to_numpy()
    t["molecule_prob"] = xs["molecule_cal"].to_numpy()
    t["disease_xgb_prob"] = xs["disease_xgb_cal"].to_numpy()
    return t


def cohort(t: pd.DataFrame, name: str) -> pd.DataFrame:
    years, expected = COHORTS[name]
    u = t if years is None else t[t["start_year"].between(*years)]
    assert (len(u), u["drug"].nunique(), int(u["label"].sum())) == expected, name
    return u.reset_index(drop=True)


def gate(t: pd.DataFrame) -> None:
    for name, suffix in (("test", ""), ("mature", "_2020_2021")):
        u = cohort(t, name)
        pairs = [(m, b) for m in ("full", "md") for b in ("combined", "drug_rate", "disease")]
        cur, _, diffs = H.ranking(u, FIG3_METHODS, None, pairs=pairs, B=1000, seed=0)
        ref = pd.read_csv(F3 / f"curves{suffix}.csv")
        m = cur.merge(ref, on=["method", "pct_selected"], suffixes=("", "_ref"))
        assert len(m) == len(ref) == 600, len(m)
        for c in ("approval_rate", "lo", "hi"):
            assert np.allclose(m[c], m[f"{c}_ref"], atol=1e-12, rtol=0), (name, c)
        comp = pd.read_csv(F3 / f"comparisons{suffix}.csv")
        for r in comp.itertuples():
            d = diffs[(diffs.a == r.model) & (diffs.b == r.baseline) & (diffs.metric == f"top{r.pct_selected}")].iloc[0]
            assert np.allclose([d["diff"], d.lo, d.hi, d.p], [r.pp_gap, r.pp_lo, r.pp_hi, r.p], atol=1e-12, rtol=0), \
                (name, r.model, r.baseline, r.pct_selected)
        print(f"gate passed: {name} ({len(m)} curve points, {len(comp)} comparisons identical to frozen Fig 3)")


def main() -> None:
    RES.mkdir(exist_ok=True)
    t = load()
    gate(t)
    ref = json.loads((HERE / "strongest_baseline.json").read_text())["strongest_baseline"]
    print(f"reference (strongest baseline, chosen on training CV): {ref}")

    t[["candidate_id", "label", "drug", "start_year", *METHODS, *[f"{m}_prob" for m in METHODS]]].to_parquet(
        PRED / "scores_test.parquet", index=False)

    pairs = [("full", m) for m in METHODS if m != "full"] + [("md", m) for m in METHODS if m not in ("md", ref)]
    all_cur, all_lev, all_dif = [], [], []
    for name in COHORTS:
        u = cohort(t, name)
        cur, lev, dif = H.ranking(u, METHODS, ref, pairs=pairs, B=2000, seed=0)
        all_cur.append(cur.assign(cohort=name)), all_lev.append(lev.assign(cohort=name))
        all_dif.append(dif.assign(cohort=name))
    cur, lev, dif = (pd.concat(x, ignore_index=True) for x in (all_cur, all_lev, all_dif))

    fam = (dif.cohort == "test") & (dif.a == "full") & (dif.metric == "top10") & (dif.b != "random")
    dif["holm_family"] = fam
    dif.loc[fam, "p_holm"] = H.holm(dif.loc[fam, "p"].to_numpy())
    dif = dif.drop_duplicates(subset=["cohort", "a", "b", "metric"])

    mat = cohort(t, "mature")
    prob_cols = [f"{m}_prob" for m in METHODS]
    cal_lev, cal_dif = H.calibration(mat, prob_cols, f"{ref}_prob", B=2000, seed=0)
    rel = pd.concat([H.reliability(mat, c) for c in prob_cols], ignore_index=True)
    for df in (cal_lev, cal_dif, rel):
        for col in ("method", "a", "b"):
            if col in df:
                df[col] = df[col].str.replace("_prob", "", regex=False)

    cur.to_csv(RES / "curves.csv", index=False)
    lev.to_csv(RES / "levels.csv", index=False)
    dif.to_csv(RES / "differences.csv", index=False)
    cal_lev.to_csv(RES / "calibration.csv", index=False)
    cal_dif.to_csv(RES / "calibration_differences.csv", index=False)
    rel.to_csv(RES / "reliability.csv", index=False)

    pv = lev[lev.metric.isin(["top10", "auroc", "pr_auc"])].pivot_table(
        index="method", columns=["cohort", "metric"], values="estimate").round(3)
    print(pv.to_string())
    show = dif[(dif.a == "full") & (dif.metric == "top10")][["cohort", "b", "diff", "lo", "hi", "p", "p_holm"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(cal_lev[cal_lev.metric == "brier"][["method", "estimate", "lo", "hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
