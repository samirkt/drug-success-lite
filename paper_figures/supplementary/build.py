#!/usr/bin/env python3
"""Build the supplementary export: exactly what the manuscript reports, every statistic at B = 1,000.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/build.py                 # full build (~1 min)
    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/build.py --skip-extract  # reuse _work/
    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/build.py --regenerate    # rerun fig3/fig4 first

Released (repro) models and their saved scores only: nothing is retrained or re-predicted.
1. `--regenerate` only: rerun the fig3 selection and fig4 top-k / ranking generators (cheap, deterministic).
2. Extractors (`extract/`): the B = 1,000 re-bootstrap of every non-primary statistic (`bootstrap_b1000.py`), the
   three figures, and the cohort / feature / disease-cohort counts. Their numeric outputs go to `_work/` (internal).
3. Identity checks: wherever a recomputed statistic overlaps a primary one, the two must be equal to 1e-12.
4. Write `tables/tableS2a ... tableS8c`, `text_numbers/supplementary_text_numbers.csv` and `MANIFEST.csv`.
Any failed check stops the build with a non-zero exit, before anything is written.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
W, X = HERE / "_work" / "b1000", HERE / "_work" / "extract"
F3 = REPO / "paper_figures/fig3_program_prioritization/data"
F4 = REPO / "paper_figures/fig4_topk_approval_rate"
BIV = REPO / "analysis/baseline_incremental_value/results_temporal.csv"
E1_RES = REPO / "validation/e1/results"

EXTRACTORS = ["bootstrap_b1000.py", "figS1_brier.py", "figS2_calibration.py", "figS3_score_distributions.py",
              "table1_cohort.py", "features.py", "disease_cohort.py"]
REGENERATE = ["paper_figures/fig3_program_prioritization/run_selection.py", "paper_figures/fig4_topk_approval_rate/run.py",
              "paper_figures/fig4_topk_approval_rate/run_ranking.py"]

BOOT = "drug-cluster bootstrap B = 1,000, seed 0, primary draws; two-sided p"
A_PRIMARY = f"primary analysis ({BOOT})"
A_RECOMP = f"recomputed on saved scores ({BOOT}; identical to the primary where they overlap)"
A_DISEASE = "primary disease analysis (drug-level bootstrap B = 1,000, seed 0, 512-drug cohort; two-sided p)"
A_COUNT = "counts / fitted-model attributes (no bootstrap)"
COH = {"test": "Test (start >= 2020)", "mature": "Mature (start 2020-21)"}
LABEL = {"full": "Full model", "md": "Molecule + disease", "combined": "Historical combined rate (M = 1)",
         "drug_rate": "Historical drug rate", "disease": "Historical disease rate",
         "logreg": "Logistic regression (L2; molecule + disease features)", "molecule": "Molecule-only XGBoost",
         "disease_xgb": "Disease-only XGBoost", "random": "Random selection"}
LABEL["molecule"] += " (= molecule feature configuration)"
LABEL["disease_xgb"] += " (= disease feature configuration)"
COMPARATORS = ["combined", "md", "drug_rate", "disease", "logreg", "molecule", "disease_xgb"]
BUDGETS = [5, 10, 20, 50]
UNIT = {"top10": "difference in top-10% approval rate (fraction)", "auroc": "difference in ROC-AUC"}
SRC = {
    "f3": "paper_figures/fig3_program_prioritization/data/{curves,comparisons}{,_2020_2021}.csv",
    "biv": "analysis/baseline_incremental_value/results_temporal.csv",
    "e2": "extract/bootstrap_b1000.py: validation/e2/predictions/scores_test.parquet",
    "abl": "extract/bootstrap_b1000.py: runs_repro/*/predictions.parquet",
    "brier": "extract/bootstrap_b1000.py: validation/e2/predictions/scores_test.parquet (saved probabilities)",
    "e1": "extract/bootstrap_b1000.py: validation/e1 saved predictions; validation/e1/results/attrition.csv",
    "e1band": "validation/e1/results/subsample_band.csv (20 point estimates; no bootstrap)",
    "e3": "extract/bootstrap_b1000.py: validation/e3/predictions/scores_test_with_ongoing.parquet",
    "e4": "extract/bootstrap_b1000.py: validation/e2 scores + validation/e4/results/program_strata.csv",
    "t1": "extract/table1_cohort.py: repro/data/*.parquet (upstream stages: drug-success-report pipeline.log)",
    "f4": "paper_figures/fig4_topk_approval_rate/{results,comparisons,ranking_metrics,ranking_comparisons}.csv",
    "feat": "extract/features.py: repro/models/full.pkl; repro/data/*.parquet",
    "dis": "extract/disease_cohort.py: analysis/txgnn_cv/cache/pairs.parquet, oof_full.parquet; fig4 run.load()",
    "s3": "extract/figS3_score_distributions.py: validation/e2 scores + validation/e4 program strata",
}

rd = pd.read_csv


def run(cmd: list[str]) -> None:
    print("  $", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, cwd=REPO, check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})


def maxdiff(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape and len(a), "empty or misaligned comparison"
    return float(np.nanmax(np.abs(a - b)))


# --------------------------------------------------------------------------- inputs
def load():
    d = {k: rd(W / f"{k}.csv") for k in ("e2_levels", "e2_differences", "abl_levels", "brier_levels",
                                          "brier_comparisons", "calibration_levels", "e1_levels", "e1_differences",
                                          "e3_levels", "e3_differences", "e3_cohorts", "e4_levels",
                                          "e4_differences", "e4_subgroups")}
    for coh, suf in (("test", ""), ("mature", "_2020_2021")):
        d[f"f3_curves_{coh}"] = rd(F3 / f"curves{suf}.csv")
        d[f"f3_comp_{coh}"] = rd(F3 / f"comparisons{suf}.csv")
    d["biv"] = rd(BIV)
    return d


def biv_rows(d, variant="all", M=1, kind=None):
    b = d["biv"]
    b = b[(b.variant == variant) & (b.M == M)]
    return b if kind is None else b[b.kind == kind]


# --------------------------------------------------------------------------- identity checks
def checks(d) -> list[str]:
    out = []

    def ok(name, cond, detail=""):
        out.append(f"{'PASS' if cond else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")

    tol = 1e-12
    e2l, e2d = d["e2_levels"], d["e2_differences"]
    for coh in ("test", "mature"):
        c = d[f"f3_curves_{coh}"]
        c = c[c.pct_selected.isin(BUDGETS)].assign(metric=lambda x: "top" + x.pct_selected.astype(str))
        m = c.merge(e2l[e2l.cohort == coh], on=["method", "metric"], suffixes=("", "_r"))
        ok(f"{coh}: recomputed budget rates == Fig 3 primary ({len(m)} rows)", len(m) == 24 and max(
            maxdiff(m.approval_rate, m.estimate), maxdiff(m.lo, m.lo_r), maxdiff(m.hi, m.hi_r)) <= tol)
        k = d[f"f3_comp_{coh}"].assign(metric=lambda x: "top" + x.pct_selected.astype(str))
        m = k.merge(e2d[e2d.cohort == coh], left_on=["model", "baseline", "metric"], right_on=["a", "b", "metric"])
        ok(f"{coh}: recomputed comparisons == Fig 3 primary ({len(m)} rows)", len(m) == len(k) == 24 and max(
            maxdiff(m.pp_gap, m["diff"]), maxdiff(m.pp_lo, m.lo), maxdiff(m.pp_hi, m.hi), maxdiff(m.p_x, m.p_y)) <= tol)
    mm = {"roc": "auroc", "pr": "pr_auc", "rate10": "top10", "rate20": "top20", "rate50": "top50"}
    bl = biv_rows(d, kind="level")
    bl = bl[bl.metric.isin(mm) & bl.scorer.isin(LABEL)].assign(metric=lambda x: x.metric.map(mm))
    m = bl.merge(e2l[e2l.cohort == "test"], left_on=["scorer", "metric"], right_on=["method", "metric"])
    ok(f"test: recomputed levels == baseline_incremental_value primary ({len(m)} rows)", len(m) == 25 and max(
        maxdiff(m.estimate_x, m.estimate_y), maxdiff(m.lo_x, m.lo_y), maxdiff(m.hi_x, m.hi_y)) <= tol)
    bd = biv_rows(d, kind="delta")
    bd = bd[bd.metric.isin(mm)].assign(metric=lambda x: x.metric.map(mm))
    bd[["a", "b"]] = bd.scorer.str.split(" - ", expand=True)
    m = bd.merge(e2d[e2d.cohort == "test"], on=["a", "b", "metric"])
    ok(f"test: recomputed deltas == baseline_incremental_value primary ({len(m)} rows)", len(m) == 35 and max(
        maxdiff(m.estimate, m["diff"]), maxdiff(m.lo_x, m.lo_y), maxdiff(m.hi_x, m.hi_y)) <= tol)
    ab = d["abl_levels"].replace({"method": {"molecule_disease": "md"}}).query("method in ['full', 'md']")
    m = ab.merge(e2l[e2l.cohort == "test"], on=["method", "metric"])
    ok("ablation block: full and molecule + disease == primary", len(m) == 4 and max(
        maxdiff(m.estimate_x, m.estimate_y), maxdiff(m.lo_x, m.lo_y), maxdiff(m.hi_x, m.hi_y)) <= tol)
    e1 = d["e1_levels"]
    for mod in ("full", "md"):
        r = e1[(e1.method == f"{mod}_fulldata") & (e1.metric == "top10")]
        p = e2l.query("cohort == 'test' and method == @mod and metric == 'top10'").iloc[0]
        ok(f"E1 unrestricted {mod} top 10% == primary (all T)", len(r) == 3 and max(
            maxdiff(r.estimate, [p.estimate] * 3), maxdiff(r.lo, [p.lo] * 3), maxdiff(r.hi, [p.hi] * 3)) <= tol,
           f"{p.estimate:.3f} [{p.lo:.3f}, {p.hi:.3f}]")
    old = rd(E1_RES / "levels.csv").query("cohort == 'test'")
    m = e1.merge(old, on=["method", "metric", "T", "model"])
    ok("E1 point estimates == committed validation/e1 results", len(m) == len(e1) and
       maxdiff(m.estimate_x, m.estimate_y) <= tol)
    for kind, key in (("levels", ["method", "metric"]), ("differences", ["a", "b", "metric"])):
        x = d[f"e3_{kind}"].query("cohort == 'resolved'")
        y = d[f"e2_{kind}"].query("cohort == 'mature'")
        m = x.merge(y, on=key)
        cols = ["estimate", "lo", "hi"] if kind == "levels" else ["diff", "lo", "hi", "p"]
        ok(f"E3 resolved {kind} == mature cohort ({len(m)} rows)", len(m) == (36 if kind == "levels" else 18) and
           max(maxdiff(m[f"{c}_x"], m[f"{c}_y"]) for c in cols) <= tol)
    for sg, var in (("seen_drug", "drug_available"), ("unseen_drug", "drug_unavailable")):
        x = d["e4_differences"].query("subgroup == @sg and a == 'full' and b == 'combined' and metric == 'top10'")
        y = biv_rows(d, variant=var).query("scorer == 'full - combined' and metric == 'rate10'")
        ok(f"E4 {sg} full - combined top 10% == baseline_incremental_value {var}",
           maxdiff(x[["diff", "lo", "hi"]].to_numpy(), y[["estimate", "lo", "hi"]].to_numpy()) <= tol,
           f"{x['diff'].iloc[0] * 100:+.1f} pp [{x.lo.iloc[0] * 100:.1f}, {x.hi.iloc[0] * 100:.1f}]")
    br = d["brier_levels"].set_index("method")
    old = rd(REPO / "analysis/brier_comparison/results.csv").query("cohort == 'all' and window == '2020-2021'")
    old = old.set_index("method")
    ok("Brier point estimates == analysis/brier_comparison", maxdiff(
        br.loc[old.index, ["brier", "mean_pred"]], old[["brier", "mean_pred"]]) <= 1e-9)
    cal = d["calibration_levels"]
    s2 = rd(X / "figS2_calibration_metrics.csv").replace({"method": {"full": "full_raw", "full_prob": "full"}})
    m = s2.merge(cal, on=["method", "metric"])
    ok("Fig S2 metrics == S5 calibration block (same draws)", len(m) == 8 and max(
        maxdiff(m.estimate_x, m.estimate_y), maxdiff(m.lo_x, m.lo_y), maxdiff(m.hi_x, m.hi_y)) <= tol)
    s2d = rd(X / "figS2_brier_difference.csv").iloc[0]
    c = d["brier_comparisons"].query("model == 'full' and baseline == 'full_raw'").iloc[0]
    ok("Fig S2 Brier difference == S5c", maxdiff([s2d["diff"], s2d.lo, s2d.hi, s2d.p],
                                                 [c["diff"], c.lo, c.hi, c.p]) <= tol)
    # authoritative primary values
    lv = d["f3_curves_test"].query("pct_selected == 10").set_index("method")
    for mth, lo, hi in (("full", 58.6, 74.4), ("md", 58.8, 73.7), ("drug_rate", 43.1, 59.6), ("disease", 37.2, 49.7)):
        r = lv.loc[mth]
        ok(f"authoritative top-10% CI {mth} {lo}-{hi}%", (round(r.lo * 100, 1), round(r.hi * 100, 1)) == (lo, hi))
    cp = d["f3_comp_test"].query("pct_selected == 10 and model == 'full' and baseline == 'drug_rate'").iloc[0]
    ok("authoritative full - drug rate 8.5-22.0 pp", (round(cp.pp_lo * 100, 1), round(cp.pp_hi * 100, 1)) == (8.5, 22.0))
    cm = d["f3_comp_mature"].query("pct_selected == 10 and model == 'full'").set_index("baseline")
    ok("authoritative mature p = 0.014 (drug) and 0.002 (disease)",
       np.isclose(cm.loc["drug_rate", "p"], 0.014) and np.isclose(cm.loc["disease", "p"], 0.002))
    dd = biv_rows(d, variant="dedup").query("scorer == 'full - combined' and metric == 'rate10'").iloc[0]
    ok("duplicate-pair sensitivity +6.3 pp [-1.7, 12.9]",
       (round(dd.estimate * 100, 1), round(dd.lo * 100, 1), round(dd.hi * 100, 1)) == (6.3, -1.7, 12.9))
    comp = rd(X / "tableS1_composition.csv").set_index("cohort")
    ok("cohorts 14,134 / 2,637 / 1,486 programs",
       tuple(comp.programs.iloc[[0, 3, 4]]) == (14134, 2637, 1486))
    ok("E2 Holm family has 7 comparators", int(e2d.holm_family.sum()) == 7)
    ok("E4 Holm family has 9 subgroups", int(d["e4_differences"].holm_family.sum()) == 9)
    return out


# --------------------------------------------------------------------------- tables
def tag(df, source, analysis):
    return df.assign(source=SRC.get(source, source), analysis=analysis)


def tables(d) -> dict[str, pd.DataFrame]:
    T = {}
    # ---- S2 dataset
    a = rd(X / "tableS1_attrition.csv")
    T["tableS2a_attrition"] = tag(a[["stage", "remaining", "removed", "unit", "recomputed"]], "t1", A_COUNT)
    c = rd(X / "tableS1_composition.csv")
    c = c[~c.cohort.str.contains("early-stopping")]
    T["tableS2b_composition"] = tag(c[["cohort", "programs", "drugs", "indication_strings", "icd10_code_sets",
                                       "approved", "failed", "approval_rate"]], "t1", A_COUNT)
    mc = rd(X / "tableS1_mapping_coverage.csv")
    T["tableS2c_mapping_coverage"] = tag(mc[mc.annotation.str.contains("SMILES|-> ICD-10")], "t1", A_COUNT)

    # ---- S3 discrimination (test cohort)
    e2l = d["e2_levels"]
    rows = []
    # molecule-only and disease-only XGBoost (E2 comparators) are the released molecule / disease ablation models
    # (identical scores), so they appear once, under feature configurations
    for m in ["full", "md", "combined", "drug_rate", "disease", "logreg"]:
        prim = m in ("full", "md", "combined", "drug_rate", "disease")
        rows.append(("Models and baselines", m, LABEL[m], e2l.query("cohort == 'test' and method == @m"),
                     "biv" if prim else "e2", A_PRIMARY if prim else A_RECOMP))
    ab = d["abl_levels"]
    for m in ab.method.unique():
        ext = m.startswith(("HINT", "ChemAP"))
        rows.append(("External methods" if ext else "Feature configurations (released ablation models)", m,
                     m if ext else m.replace("_", " + "), ab[ab.method == m], "abl", A_RECOMP))
    out = []
    for group, m, lab, sub, src, an in rows:
        s = sub.set_index("metric")
        out.append({"group": group, "method": m, "label": lab,
                    "roc_auc": s.loc["auroc", "estimate"], "roc_lo": s.loc["auroc", "lo"],
                    "roc_hi": s.loc["auroc", "hi"], "ap": s.loc["pr_auc", "estimate"], "ap_lo": s.loc["pr_auc", "lo"],
                    "ap_hi": s.loc["pr_auc", "hi"], "n_programs": 2637, "n_drugs": 1137, "n_approved": 624,
                    "source": SRC[src], "analysis": an})
    T["tableS3a_discrimination"] = pd.DataFrame(out)

    # ---- S4 prioritization
    f3m = ["full", "md", "combined", "drug_rate", "disease", "random"]
    out = []
    for coh in ("test", "mature"):
        cur = d[f"f3_curves_{coh}"]
        for m in f3m + ["logreg", "molecule", "disease_xgb"]:
            for b in BUDGETS:
                if m in f3m:
                    r = cur[(cur.method == m) & (cur.pct_selected == b)].iloc[0]
                    v, src, an = (r.approval_rate, r.lo, r.hi), "f3", A_PRIMARY
                else:
                    met = f"top{b}"
                    r = e2l.query("cohort == @coh and method == @m and metric == @met").iloc[0]
                    v, src, an = (r.estimate, r.lo, r.hi), "e2", A_RECOMP
                out.append({"cohort": COH[coh], "method": m, "label": LABEL[m], "budget_pct": b,
                            "approval_rate": v[0], "lo": v[1], "hi": v[2], "source": SRC[src], "analysis": an})
    T["tableS4a_selection_budgets"] = pd.DataFrame(out)
    e2d = d["e2_differences"]
    k = e2d[(e2d.a == "full") & (e2d.metric == "top10") & e2d.b.isin(COMPARATORS)].copy()
    k["order"] = k.b.map(COMPARATORS.index)
    k = k.sort_values(["cohort", "order"], key=lambda s: s.map({"test": 0, "mature": 1}) if s.name == "cohort" else s)
    T["tableS4b_full_vs_comparators_top10"] = pd.DataFrame({
        "cohort": k.cohort.map(COH), "model": "full", "comparator": k.b, "comparator_label": k.b.map(LABEL),
        "diff_pp": k["diff"] * 100, "lo_pp": k.lo * 100, "hi_pp": k.hi * 100, "p": k.p,
        "p_holm": k.p_holm, "holm_family": np.where(k.holm_family, "full - 7 comparators, top 10%, test", ""),
        "source": np.where(k.b.isin(["combined", "drug_rate", "disease"]), SRC["f3"], SRC["e2"]),
        "analysis": np.where(k.b.isin(["combined", "drug_rate", "disease"]), A_PRIMARY, A_RECOMP)})
    out = []
    for coh in ("test", "mature"):
        f = d[f"f3_comp_{coh}"]
        f = f[(f.baseline == "combined") & f.pct_selected.isin(BUDGETS)]
        for r in f.itertuples():
            out.append({"cohort": COH[coh], "model": r.model, "model_label": LABEL[r.model], "baseline": "combined",
                        "budget_pct": r.pct_selected, "model_rate": r.model_rate, "baseline_rate": r.baseline_rate,
                        "diff_pp": r.pp_gap * 100, "lo_pp": r.pp_lo * 100, "hi_pp": r.pp_hi * 100,
                        "rel_improvement": r.rel_improvement, "rel_lo": r.rel_lo, "rel_hi": r.rel_hi, "p": r.p,
                        "source": SRC["f3"], "analysis": A_PRIMARY})
    T["tableS4c_vs_combined_by_budget"] = pd.DataFrame(out)

    # ---- S5 probability estimation (mature cohort)
    blab = {"full": "Full model (Platt-calibrated)", "md": "Molecule + disease (Platt-calibrated)",
            "drug_rate": "Historical drug rate (Platt-calibrated)",
            "disease": "Historical disease rate (Platt-calibrated)",
            "combined": "Historical combined rate (Platt-calibrated)", "full_raw": "Full model (raw score)",
            "md_raw": "Molecule + disease (raw score)", "constant": "Constant (training approval rate)"}
    bl = d["brier_levels"]
    T["tableS5a_brier"] = tag(bl.assign(cohort=COH["mature"], label=bl.method.map(blab))[
        ["cohort", "method", "label", "brier", "lo", "hi", "mean_pred", "observed_rate", "n_programs", "n_drugs",
         "n_approved"]], "brier", A_RECOMP)
    bc = d["brier_comparisons"].assign(cohort=COH["mature"])
    cols = ["cohort", "model", "baseline", "model_brier", "baseline_brier", "diff", "lo", "hi", "skill_pct", "p"]
    T["tableS5b_calibrated_vs_historical"] = tag(
        bc[bc.holm_family][cols + ["p_holm"]].assign(holm_family="full and md - 3 historical rates"),
        "brier", A_RECOMP)
    T["tableS5c_calibrated_vs_raw"] = tag(bc[bc.baseline.isin(["full_raw", "md_raw"])][cols], "brier", A_RECOMP)

    # ---- S6 training-outcome timing (test cohort)
    att = rd(E1_RES / "attrition.csv").set_index("set")
    band = rd(E1_RES / "subsample_band.csv").query("cohort == 'test' and metric == 'top10'").set_index(["T", "model"])
    e1l, e1d = d["e1_levels"], d["e1_differences"]
    comb_full = d["f3_curves_test"].query("method == 'combined' and pct_selected == 10").iloc[0]
    out = []
    for mod in ("full", "md"):
        p = d["f3_curves_test"].query("method == @mod and pct_selected == 10").iloc[0]
        out.append({"condition": "Unrestricted", "T_years": 0, "model": mod, "model_label": LABEL[mod],
                    "train_programs": att.loc["full", "n"], "train_approved": att.loc["full", "n_approved"],
                    "top10_rate": p.approval_rate, "top10_lo": p.lo, "top10_hi": p.hi,
                    "refit_combined_top10": comb_full.approval_rate, "refit_combined_lo": comb_full.lo,
                    "refit_combined_hi": comb_full.hi, "control_mean": np.nan, "control_p2_5": np.nan,
                    "control_p97_5": np.nan, "source": f"{SRC['f3']}; validation/e1/results/attrition.csv",
                    "analysis": A_PRIMARY})
        for T_ in (2, 3, 5):
            rn, cn = f"{mod}_R{T_}", f"combined_R{T_}"
            r = e1l.query("method == @rn and metric == 'top10'").iloc[0]
            cb = e1l.query("method == @cn and metric == 'top10'").iloc[0]
            bd = band.loc[(T_, mod)]
            assert np.isclose(bd.restricted, r.estimate)
            out.append({"condition": f"{T_}-year outcome buffer", "T_years": T_, "model": mod,
                        "model_label": LABEL[mod], "train_programs": att.loc[f"R{T_}", "n"],
                        "train_approved": att.loc[f"R{T_}", "n_approved"], "top10_rate": r.estimate,
                        "top10_lo": r.lo, "top10_hi": r.hi, "refit_combined_top10": cb.estimate,
                        "refit_combined_lo": cb.lo, "refit_combined_hi": cb.hi, "control_mean": bd.sub_mean,
                        "control_p2_5": bd.sub_lo, "control_p97_5": bd.sub_hi,
                        "source": f"{SRC['e1']}; {SRC['e1band']}", "analysis": A_RECOMP})
    T["tableS6a_training_conditions"] = pd.DataFrame(out).assign(cohort=COH["test"])
    k = e1d[e1d.holm_family]
    T["tableS6b_restricted_vs_refit_combined"] = tag(pd.DataFrame({
        "cohort": COH["test"], "T_years": k["T"], "model": k.model, "comparison": k.a + " - " + k.b,
        "diff_pp": k["diff"] * 100, "lo_pp": k.lo * 100, "hi_pp": k.hi * 100, "p": k.p, "p_holm": k.p_holm,
        "holm_family": "per model, R_T - refit combined, top 10%, T = 2, 3, 5"}), "e1", A_RECOMP)

    # ---- S7 unresolved programs
    e3c = d["e3_cohorts"]
    T["tableS7a_cohorts"] = tag(e3c, "e3", A_COUNT)
    keep = ["full", "md", "combined"]
    lv = d["e3_levels"].query("method in @keep and metric in ['top10', 'auroc']")
    T["tableS7b_levels"] = tag(lv[["cohort", "method", "metric", "estimate", "lo", "hi", "n_programs", "n_drugs",
                                   "n_approved"]].assign(label=lv.method.map(LABEL)), "e3", A_RECOMP)
    df = d["e3_differences"]
    df = df[df.metric.isin(["top10", "auroc"]) & ((df.a + "-" + df.b).isin(["full-combined", "md-combined",
                                                                           "full-md"]))]
    T["tableS7c_comparisons"] = tag(df[["cohort", "metric", "a", "b", "diff", "lo", "hi", "p", "p_holm"]].assign(
        unit=df.metric.map(UNIT),
        holm_family=np.where(df.holm_family, "expanded, top 10%: full - combined, full - md", "")), "e3", A_RECOMP)

    # ---- S8 generalization
    T["tableS8a_subgroups"] = tag(d["e4_subgroups"], "e4", A_COUNT)
    lv = d["e4_levels"].query("method in @keep and metric in ['top10', 'auroc']")
    T["tableS8b_levels"] = tag(lv[["subgroup", "dimension", "level", "method", "metric", "estimate", "lo", "hi"]]
                               .assign(label=lv.method.map(LABEL)), "e4", A_RECOMP)
    df = d["e4_differences"].query("a == 'full' and b == 'combined' and metric in ['top10', 'auroc']")
    T["tableS8c_full_vs_combined"] = tag(df[["subgroup", "dimension", "level", "metric", "diff", "lo", "hi", "p",
                                             "p_holm"]].assign(unit=df.metric.map(UNIT), holm_family=np.where(
                                                 df.holm_family, "full - combined, top 10%, 9 subgroups", "")),
                                         "e4", A_RECOMP)
    return T


# --------------------------------------------------------------------------- prose numbers
def text_numbers(d) -> pd.DataFrame:
    R = []

    def add(section, quantity, estimate=np.nan, lo=np.nan, hi=np.nan, p=np.nan, p_holm=np.nan, method="",
            comparison="", metric="", k="", n=np.nan, unit="", source="", analysis=A_COUNT):
        R.append(dict(section=section, quantity=quantity, method=method, comparison=comparison, metric=metric,
                      k_or_budget=k, estimate=estimate, lo=lo, hi=hi, p=p, p_holm=p_holm, n=n, unit=unit,
                      source=SRC.get(source, source), analysis=analysis))

    s = "01 Feature dimensionality and encoders"
    for r in rd(X / "features_dimensionality.csv").itertuples():
        add(s, "raw dimension", r.raw_dim, method=r.group, unit="features", source="feat")
        if r.group != "total":
            add(s, f"components ({r.reducer}, fit on {r.fit_on})", r.components, method=r.group, source="feat")
            add(s, "training variance explained", r.variance_explained, method=r.group, unit="fraction",
                source="feat")
        else:
            add(s, "model input dimension", r.components, method="total", source="feat")
    for r in rd(X / "features_encoders.csv").itertuples():
        name = f"{r.encoder}" + (f" [{r.column}]" if isinstance(r.column, str) else "")
        add(s, "encoded dimension", r.dim, method=f"{r.group}: {name}", source="feat")
        if not pd.isna(r.vocab_size):
            add(s, "vocabulary size", r.vocab_size, method=f"{r.group}: {name}", source="feat")
            add(s, "vocabulary cap (top-k)", r.top_k, method=f"{r.group}: {name}", source="feat")

    s = "02 Feature missingness"
    for r in rd(X / "features_missingness_by_group.csv").itertuples():
        q = "programs missing annotation" if r.group in ("target", "pathway") else "programs missing (completeness)"
        add(s, f"{q}: {r.split}", r.pct_missing, method=r.group, n=r.n_programs, unit="%",
            metric=r.missing_rule, source="feat")

    s = "03 Disease-prioritization cohort"
    for r in rd(X / "disease_cohort_attrition.csv").itertuples():
        add(s, f"{r.stage}: pairs" if r.Index else f"{r.stage}: programs", r.pairs, n=r.drugs, unit="pairs (n = drugs)"
            if r.Index else "programs", source="dis")
        if not pd.isna(r.approved_pairs):
            add(s, f"{r.stage}: approved", r.approved_pairs, source="dis")
    for r in rd(X / "disease_cohort_mapping.csv").itertuples():
        if r.scope.startswith("Fig 4"):
            add(s, f"TxGNN mapping tier, evaluation cohort: {r.map_tier}", r.pairs, n=r.drugs,
                unit="pairs (n = drugs)", metric=r.note, source="dis")
        elif r.map_tier.startswith("conflicting"):
            add(s, "conflicting duplicate labels: all pairs", r.pairs, unit="pairs", metric=r.note, source="dis")
            add(s, "conflicting duplicate labels: TxGNN-covered pairs", r.covered, unit="pairs", source="dis")
        else:
            add(s, f"TxGNN mapping tier, all pairs: {r.map_tier}", r.pairs, unit="pairs", metric=r.note,
                source="dis")
            if r.map_tier != "not mapped":
                add(s, f"TxGNN mapping tier, all pairs: {r.map_tier} (TxGNN-covered)", r.covered, unit="pairs",
                    source="dis")
    ll = rd(X / "disease_cohort_list_lengths.csv").set_index("quantity")["value"]
    for q in ("candidates per drug, median", "candidates per drug, min", "candidates per drug, max",
              "pair approval rate"):
        add(s, q, float(ll[q]), source="dis")

    s = "04 Disease top-k approval rate"
    res = rd(F4 / "results.csv")
    for r in res[res.k.isin([1, 2, 3, 4, 5, 10])].itertuples():
        add(s, "approval rate among top-k candidates", r.estimate, r.lo, r.hi, method=r.selector, k=r.k,
            n=r.drugs_with_k_candidates, unit="rate (n = drugs)", source="f4", analysis=A_DISEASE)
    s = "05 Disease top-k comparisons"
    cmp_ = rd(F4 / "comparisons.csv")
    tx = ["full model - TxGNN (weak mask)", "full model vs TxGNN (weak mask)",
          "molecule + disease - TxGNN (weak mask)", "molecule + disease vs TxGNN (weak mask)"]
    br = ["full model - base rate (M=1)", "full model vs base rate (M=1)"]
    sel = cmp_[(cmp_.selector.isin(tx) & cmp_.k.isin([1, 2, 3, 4, 5, 10]))
               | (cmp_.selector.isin(br) & cmp_.k.isin([1, 2, 3, 5]))]
    for r in sel.itertuples():
        add(s, "difference in top-k approval rate" if r.kind == "diff" else "relative improvement", r.estimate,
            r.lo, r.hi, r.p, comparison=r.selector, k=r.k, unit="rate difference" if r.kind == "diff" else "ratio - 1",
            metric="Fig 4a bracket" if r.selector in br else "", source="f4", analysis=A_DISEASE)
    s = "06 Disease within-drug ranking"
    names = {"auc": "ROC-AUC", "ap": "MAP", "rr": "MRR"}
    for r in rd(F4 / "ranking_metrics.csv").itertuples():
        add(s, "within-drug ranking", r.estimate, r.lo, r.hi, method=r.method, metric=names[r.metric],
            source="f4", analysis=A_DISEASE)
    for r in rd(F4 / "ranking_comparisons.csv").itertuples():
        add(s, "paired difference", r.difference, r.lo, r.hi, r.p, comparison=r.comparison,
            metric=names[r.metric], source="f4", analysis=A_DISEASE)

    s = "07 Temporal discrimination comparisons"
    e2d = d["e2_differences"]
    for coh in ("test", "mature"):
        for a_, b_ in (("full", "md"), ("full", "combined"), ("md", "combined")):
            for met, mname in (("auroc", "ROC-AUC"), ("pr_auc", "AP")):
                r = e2d.query("cohort == @coh and a == @a_ and b == @b_ and metric == @met").iloc[0]
                add(s, f"{COH[coh]}: paired difference", r["diff"], r.lo, r.hi, r.p, comparison=f"{a_} - {b_}",
                    metric=mname, n=r.n_programs, source="biv" if coh == "test" else "e2",
                    analysis=(A_PRIMARY + "; p from the identical-draw recomputation") if coh == "test" else A_RECOMP)

    s8 = biv_rows(d, variant="dedup").query("scorer == 'full - combined' and metric == 'rate10'").iloc[0]
    add("08 Duplicate-pair sensitivity", "duplicates removed: full - combined, top 10% (p not stored by the source)",
        s8.estimate, s8.lo, s8.hi, comparison="full - combined", metric="top-10% approval rate", k=10,
        n=s8.n_rows, unit="rate difference", source="biv", analysis=A_PRIMARY)
    s9 = biv_rows(d, variant="drug_available").query("scorer == 'full - combined' and metric == 'rate10'").iloc[0]
    e4 = d["e4_differences"].query("subgroup == 'seen_drug' and a == 'full' and b == 'combined' and metric == 'top10'")
    add("09 Historical-record sensitivity", "drugs with prior training records: full - combined, top 10%",
        s9.estimate, s9.lo, s9.hi, e4.p.iloc[0], comparison="full - combined", metric="top-10% approval rate", k=10,
        n=s9.n_rows, unit="rate difference", source="biv",
        analysis=A_PRIMARY + "; p from Table S8c (seen drug ID), identical draws and values")
    for M in (0, 1, 5, 10):
        r = biv_rows(d, M=M).query("scorer == 'combined' and metric == 'rate10' and kind == 'level'").iloc[0]
        add("10 Historical-rate smoothing", f"combined rate, smoothing M = {M}", r.estimate, r.lo, r.hi,
            method="combined", metric="top-10% approval rate", k=10, n=r.n_rows, source="biv", analysis=A_PRIMARY)

    s = "11 Fig S2 calibration (mature cohort)"
    cal = d["calibration_levels"]
    for m, lab in (("full_raw", "raw score"), ("full", "Platt-calibrated")):
        for met in ("brier", "ece", "slope", "mean_pred"):
            r = cal.query("method == @m and metric == @met").iloc[0]
            v = (r.estimate, r.lo, r.hi)
            if met == "brier":  # the exact Table S5a values (same draws; avoids 1e-17 summation differences)
                v = tuple(d["brier_levels"].query("method == @m")[["brier", "lo", "hi"]].iloc[0])
            add(s, f"full model, {lab}", *v, method=m, metric=met, n=r.n_programs, source="brier",
                analysis=A_RECOMP)
    c = d["brier_comparisons"].query("model == 'full' and baseline == 'full_raw'").iloc[0]
    add(s, "Brier difference, calibrated - raw", c["diff"], c.lo, c.hi, c.p, comparison="full - full_raw",
        metric="brier", n=c.n_programs, source="brier", analysis=A_RECOMP)

    s = "12 Fig S3 score distributions"
    for r in rd(X / "figS3_score_distributions_counts.csv").itertuples():
        for q in ("n_programs", "n_drugs", "n_approved", "n_unapproved", "median_score_approved",
                  "median_score_unapproved"):
            add(s, q, getattr(r, q), method=r.title, metric="raw full-model score" if "median" in q else "",
                source="s3")
    return pd.DataFrame(R)


# --------------------------------------------------------------------------- main
def git_commit(rel: str) -> str:
    out = subprocess.run(["git", "log", "-1", "--format=%h", "--", rel], cwd=REPO, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=REPO, capture_output=True, text=True)
    c = out.stdout.strip() or "untracked"
    return c + (" (+uncommitted changes)" if dirty.stdout.strip() and c != "untracked" else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regenerate", action="store_true", help="rerun the fig3/fig4 generators first")
    ap.add_argument("--skip-extract", action="store_true", help="reuse _work/ and figures/ as they are")
    args = ap.parse_args()
    py = [sys.executable]
    if args.regenerate:
        print("== regenerate upstream (fig3 selection, fig4 top-k and ranking)")
        for s in REGENERATE:
            run(py + [s])
    if not args.skip_extract:
        print("== extractors")
        for s in EXTRACTORS:
            run(py + [str(HERE / "extract" / s), str(HERE)])
    d = load()
    print("== identity checks")
    res = checks(d)
    print("\n".join("   " + r for r in res))
    if any(r.startswith("FAIL") for r in res):
        sys.exit("identity checks failed; nothing written")

    print("== write")
    T = tables(d)
    tn = text_numbers(d)
    for sub in ("tables", "text_numbers"):
        (HERE / sub).mkdir(exist_ok=True)
        for p in (HERE / sub).glob("*.csv"):
            p.unlink()
    for name, df in T.items():
        assert len(df) and df.drop(columns=["p_holm"], errors="ignore").select_dtypes("number").notna().any().all(), name
        df.to_csv(HERE / "tables" / f"{name}.csv", index=False)
    tn.to_csv(HERE / "text_numbers" / "supplementary_text_numbers.csv", index=False)

    rows = []
    for p in sorted((HERE / "figures").glob("*")) + sorted((HERE / "tables").glob("*.csv")) + \
            [HERE / "text_numbers" / "supplementary_text_numbers.csv"]:
        rel = str(p.relative_to(HERE))
        if p.suffix == ".csv":
            df = rd(p)
            srcs, ans = "; ".join(sorted(df.source.dropna().unique())), "; ".join(sorted(df.analysis.dropna().unique()))
        else:
            gen = {"figS1": "figS1_brier.py", "figS2": "figS2_calibration.py",
                   "figS3": "figS3_score_distributions.py"}[p.name[:5]]
            srcs, ans = f"extract/{gen}", (A_RECOMP if p.name[:5] != "figS3" else "raw scores (no bootstrap)")
        rows.append({"output": rel, "rows": len(df) if p.suffix == ".csv" else "", "sources": srcs, "analysis": ans,
                     "model_version": "repro (released models)",
                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    commits = {k: git_commit(v) for k, v in {"validation": "validation", "analysis": "analysis",
                                             "fig3": "paper_figures/fig3_program_prioritization",
                                             "fig4": "paper_figures/fig4_topk_approval_rate",
                                             "extract": "paper_figures/supplementary/extract"}.items()}
    man = pd.DataFrame(rows)
    man["source_git_commits"] = "; ".join(f"{k} {v}" for k, v in commits.items())
    man.to_csv(HERE / "MANIFEST.csv", index=False)
    print(f"   {len(T)} sub-tables, {len(tn)} prose numbers, {len(man)} outputs -> MANIFEST.csv")


if __name__ == "__main__":
    main()
