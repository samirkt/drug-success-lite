#!/usr/bin/env python3
"""Assemble the supplementary data folder from existing results. Released (repro) models only; nothing is retrained.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/build.py               # collect (~1 min)
    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/build.py --regenerate  # rerun generators first

Steps:
1. `--regenerate` only: rerun the cheap upstream generators (fig3 selection + plots, fig4 top-k + ranking).
   The E1-E4 validation runs (E1 retrains 126 models) are never rerun here; their committed results are read.
2. Run the extractors in `extract/` (Figs S2-S3, Table S1, feature and disease-cohort numbers).
3. Copy the source CSVs into `tables/` and `text_numbers/`, adding `source` and `analysis` columns. Values are never
   renamed, rounded or recomputed; some files are filtered to the rows a table needs (the filter is in MANIFEST.csv).
4. Copy Fig S1.
5. Write MANIFEST.csv (output, source, filter, analysis/bootstrap, git commit, sha256).
6. Consistency checks across sources; any failure stops the build with a non-zero exit.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
F3 = "paper_figures/fig3_program_prioritization"
F4 = "paper_figures/fig4_topk_approval_rate"
BRIER = "analysis/brier_comparison"
E = "validation/e{}/results"

# analysis labels used in the `analysis` column and the manifest
MAIN3 = "primary, Fig 3 selection (drug-cluster bootstrap B = 1,000, seed 0; two-sided p, unadjusted)"
MAINB = "primary, Brier comparison (drug-cluster bootstrap B = 100,000, seed 0; p unadjusted, p_holm in file)"
MAIN4 = "primary, Fig 4 (drug-level bootstrap B = 1,000; two-sided p, unadjusted)"
REPRO = "repro release, feature ablation (point estimates)"
CLUSTER = "analysis/cluster_ci (drug-cluster bootstrap B = 1,000, seed 0; released models)"
BIV = "analysis/baseline_incremental_value (drug-cluster bootstrap B = 1,000, seed 0)"
VAL = ("robustness analysis, validation E{} (drug-cluster bootstrap B = 2,000, seed 0; two-sided p; Holm within "
       "the prespecified family, same run)")
DBR = "analysis/disease_base_rate_selection (drug-cluster bootstrap B = 1,000; seeds 0-9 refits)"
FBA = "analysis/failures_before_approval (drug-cluster bootstrap B = 1,000; p unadjusted)"
EXTRACT = "extract/ (this folder; counts and fitted-model attributes only)"

pct = lambda col, vals: (lambda d: d[d[col].isin(vals)])  # noqa: E731
metric_in = lambda *m: (lambda d: d[d["metric"].isin(m)])  # noqa: E731
TOPK = ("top5", "top10", "top20", "top50")

# (output, [(source, cohort tag or None)], row filter or None, filter description, analysis)
COPIES = [
    # ---- Table S2: feature ablations and discrimination
    ("tables/tableS2_ablations__repro.csv", [("repro/results/ablation_summary.csv", None)], None, "", REPRO),
    ("tables/tableS2_ablation_cis__cluster_ci.csv", [("analysis/cluster_ci/results.csv", None)], None, "", CLUSTER),
    ("tables/tableS2_discrimination__primary.csv", [("analysis/baseline_incremental_value/results_temporal.csv", None)],
     lambda d: d[(d["variant"] == "all") & (d["M"] == 1) & d["metric"].isin(["roc", "pr"])],
     "variant == all, M == 1, metric in {roc, pr}", BIV),
    ("tables/tableS2_discrimination_all_variants__primary.csv",
     [("analysis/baseline_incremental_value/results_temporal.csv", None)], None, "", BIV),
    ("tables/tableS2_discrimination__robustness_e2_B2000.csv", [(f"{E.format(2)}/levels.csv", None)],
     metric_in("auroc", "pr_auc"), "metric in {auroc, pr_auc}", VAL.format(2)),
    ("tables/tableS2_discrimination_differences__robustness_e2_B2000.csv", [(f"{E.format(2)}/differences.csv", None)],
     metric_in("auroc", "pr_auc"), "metric in {auroc, pr_auc}", VAL.format(2)),
    # ---- Table S3: program prioritization
    ("tables/tableS3_prioritization__primary.csv",
     [(f"{F3}/data/curves.csv", "test (start >= 2020)"), (f"{F3}/data/curves_2020_2021.csv", "mature (start 2020-21)")],
     pct("pct_selected", [5, 10, 20, 50]), "pct_selected in {5, 10, 20, 50}", MAIN3),
    ("tables/tableS3_prioritization_comparisons__primary.csv",
     [(f"{F3}/data/comparisons.csv", "test (start >= 2020)"),
      (f"{F3}/data/comparisons_2020_2021.csv", "mature (start 2020-21)")], None, "", MAIN3),
    ("tables/tableS3_improvement_at_10__primary.csv",
     [(f"{F3}/data/improvement_at_10.csv", "test (start >= 2020)"),
      (f"{F3}/data/improvement_at_10_2020_2021.csv", "mature (start 2020-21)")], None, "", MAIN3),
    ("tables/tableS3_selection_curves__primary.csv",
     [(f"{F3}/data/curves.csv", "test (start >= 2020)"), (f"{F3}/data/curves_2020_2021.csv", "mature (start 2020-21)")],
     None, "", MAIN3),
    ("tables/tableS3_prioritization__robustness_e2_B2000.csv", [(f"{E.format(2)}/levels.csv", None)],
     metric_in("top5", "top10", "top20", "top50"), "metric in {top5, top10, top20, top50}", VAL.format(2)),
    ("tables/tableS3_prioritization_differences__robustness_e2_B2000.csv", [(f"{E.format(2)}/differences.csv", None)],
     lambda d: d[d["metric"].isin(TOPK)].drop(columns=["holm_family", "p_holm"]),
     "metric in {top5, top10, top20, top50}; holm_family/p_holm dropped (see tableS3_multiplicity)", VAL.format(2)),
    ("tables/tableS3_multiplicity__robustness_e2_B2000.csv", [(f"{E.format(2)}/differences.csv", None)],
     lambda d: d[d["holm_family"].astype(bool)],
     "holm_family == True (prespecified family: full - each method, top 10%, test set)", VAL.format(2)),
    ("tables/tableS3_selection_curves__robustness_e2_B2000.csv", [(f"{E.format(2)}/curves.csv", None)], None, "",
     VAL.format(2)),
    # ---- Table S4: probability estimation and calibration
    ("tables/tableS4_brier__primary.csv", [(f"{BRIER}/results.csv", None)], None, "", MAINB),
    ("tables/tableS4_brier_comparisons__primary.csv", [(f"{BRIER}/comparisons.csv", None)], None, "", MAINB),
    ("tables/tableS4_brier_raw_vs_platt__primary.csv", [(f"{BRIER}/sensitivity.csv", None)], None, "", MAINB),
    ("tables/tableS4_calibration__robustness_e2_B2000.csv", [(f"{E.format(2)}/calibration.csv", None)], None, "",
     VAL.format(2)),
    ("tables/tableS4_calibration_differences__robustness_e2_B2000.csv",
     [(f"{E.format(2)}/calibration_differences.csv", None)], None, "", VAL.format(2)),
    ("tables/tableS4_reliability__robustness_e2_B2000.csv", [(f"{E.format(2)}/reliability.csv", None)], None, "",
     VAL.format(2)),
    ("tables/tableS4_logreg_cv__robustness_e2_B2000.csv", [(f"{E.format(2)}/logreg_cv.csv", None)], None, "",
     VAL.format(2)),
    # ---- Tables S5-S7: validation E1, E3, E4 (copied whole)
    *[(f"tables/tableS5_{n}__validation_e1.csv", [(f"{E.format(1)}/{n}.csv", None)], None, "", VAL.format(1))
      for n in ("attrition", "levels", "differences", "subsample_band")],
    *[(f"tables/tableS6_{n}__validation_e3.csv", [(f"{E.format(3)}/{n}.csv", None)], None, "", VAL.format(3))
      for n in ("cohorts", "levels", "differences", "top10_composition", "curves")],
    *[(f"tables/tableS7_{n}__validation_e4.csv", [(f"{E.format(4)}/{n}.csv", None)], None, "", VAL.format(4))
      for n in ("subgroups", "levels", "differences", "did", "composition", "program_strata")],
    # ---- supplementary-text numbers
    ("text_numbers/disease_topk_results.csv", [(f"{F4}/results.csv", None)], None, "", MAIN4),
    ("text_numbers/disease_topk_comparisons.csv", [(f"{F4}/comparisons.csv", None)], None, "", MAIN4),
    ("text_numbers/disease_within_drug_ranking_metrics.csv", [(f"{F4}/ranking_metrics.csv", None)], None, "", MAIN4),
    ("text_numbers/disease_within_drug_ranking_comparisons.csv", [(f"{F4}/ranking_comparisons.csv", None)], None, "",
     MAIN4),
    ("text_numbers/disease_sensitivity_dedup_seeds.csv",
     [("analysis/disease_base_rate_selection/repro_claim_all.csv", None)], None, "", DBR),
    ("text_numbers/disease_sensitivity_dedup_seeds_summary.csv",
     [("analysis/disease_base_rate_selection/repro_claim_summary.csv", None)], None, "", DBR),
    ("text_numbers/disease_sensitivity_seen_unseen_drugs.csv",
     [("analysis/disease_base_rate_selection/results_unseen.csv", None)], None, "", DBR),
    ("text_numbers/disease_sensitivity_failures_before_approval.csv",
     [("analysis/failures_before_approval/results.csv", None)], None, "", FBA),
]
FIG_COPIES = [(f"figures/figS1_brier.{ext}", f"{F3}/old_fig3b.{ext}") for ext in ("svg", "png")]
EXTRACTORS = ["extract/figS2_calibration.py", "extract/figS3_score_distributions.py", "extract/table1_cohort.py",
              "extract/features.py", "extract/disease_cohort.py"]
REGENERATE = [f"{F3}/run_selection.py", f"{F4}/run.py", f"{F4}/run_ranking.py"]
SOURCES_OF_EXTRACTED = {  # extractor outputs -> their inputs, for the manifest
    "figS2": "validation/e2/predictions/scores_test.parquet",
    "tableS1": "repro/data/*.parquet",
    "features": "repro/models/full.pkl; repro/data/*.parquet",
    "disease_cohort": "analysis/txgnn_cv/{cache/pairs.parquet,oof_full.parquet}; fig4 run.load()",
    "figS3": "validation/e2/predictions/scores_test.parquet; validation/e4/results/program_strata.csv",
}


def run(cmd: list[str], env: dict | None = None) -> None:
    print("  $", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, cwd=REPO, check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **(env or {})})


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_commit(path: str) -> str:
    out = subprocess.run(["git", "log", "-1", "--format=%h", "--", path], cwd=REPO, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", path], cwd=REPO, capture_output=True, text=True)
    c = out.stdout.strip() or "untracked"
    return c + (" (+uncommitted changes)" if dirty.stdout.strip() and c != "untracked" else "")


def collect() -> list[dict]:
    manifest = []
    for out, sources, filt, desc, analysis in COPIES:
        frames = []
        for src, tag in sources:
            p = REPO / src
            if not p.exists():
                sys.exit(f"missing source: {src}")
            d = pd.read_csv(p)
            if filt is not None:
                d = filt(d)
                assert len(d), f"filter left no rows: {src} ({desc})"
            if tag is not None:
                d.insert(0, "cohort", tag)
            frames.append(d.assign(source=src, analysis=analysis))
        dest = HERE / out
        dest.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(frames, ignore_index=True).to_csv(dest, index=False)
        for src, _ in sources:
            manifest.append({"output": out, "source": src, "filter": desc, "analysis": analysis})
    for out, src in FIG_COPIES:
        if not (REPO / src).exists():
            sys.exit(f"missing source: {src}")
        shutil.copyfile(REPO / src, HERE / out)
        manifest.append({"output": out, "source": src, "filter": "", "analysis": MAINB + "; figure copied unchanged"})
    return manifest


def extracted_manifest() -> list[dict]:
    rows = []
    for p in sorted((HERE / "figures").glob("*")) + sorted((HERE / "tables").glob("*")) + \
            sorted((HERE / "text_numbers").glob("*")):
        key = next((k for k in SOURCES_OF_EXTRACTED if p.name.startswith(k)), None)
        if key is None:
            continue
        gen = {"figS2": "extract/figS2_calibration.py", "tableS1": "extract/table1_cohort.py",
               "features": "extract/features.py", "disease_cohort": "extract/disease_cohort.py",
               "figS3": "extract/figS3_score_distributions.py"}[key]
        rows.append({"output": str(p.relative_to(HERE)), "source": SOURCES_OF_EXTRACTED[key], "filter": "",
                     "analysis": EXTRACT if key != "figS2" else VAL.format(2) + " (harness reused, no refit)",
                     "generator": gen})
    return rows


# --------------------------------------------------------------------------- checks
def checks() -> list[str]:
    t, x = HERE / "tables", HERE / "text_numbers"
    rd = lambda p: pd.read_csv(p)  # noqa: E731
    out = []

    def ok(name, cond, detail=""):
        out.append(f"{'PASS' if cond else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")

    comp = rd(t / "tableS1_composition.csv").set_index("cohort")
    ok("cohort sizes: all 14,134 / 2,469", tuple(comp.loc["All programs", ["programs", "approved"]]) == (14134, 2469))
    ok("cohort sizes: test 2,637 / 624 / 1,137 drugs",
       tuple(comp.loc["Test set (start >= 2020)", ["programs", "approved", "drugs"]]) == (2637, 624, 1137))
    ok("cohort sizes: mature 1,486 / 210 / 798 drugs",
       tuple(comp.loc["Mature test cohort (start 2020-2021)", ["programs", "approved", "drugs"]]) == (1486, 210, 798))
    e2 = rd(t / "tableS2_discrimination__robustness_e2_B2000.csv")
    ok("E2 cohorts match Table S1", {(r.cohort, r.n_programs, r.n_approved) for r in e2.itertuples()} ==
       {("test", 2637, 624), ("mature", 1486, 210)})
    s3 = rd(t / "figS3_score_distributions_counts.csv").set_index("panel")
    ok("Fig S3 panels 2,637 / 2,270 / 367", tuple(s3["n_programs"]) == (2637, 2270, 367))
    e4 = rd(t / "tableS7_subgroups__validation_e4.csv").set_index("subgroup")
    ok("seen/unseen drug ID (Fig S3 = E4) 2,270 / 367",
       (e4.loc["seen_drug", "n"], e4.loc["unseen_drug", "n"]) == (s3.loc["seen", "n_programs"],
                                                                  s3.loc["unseen", "n_programs"]))
    lc = rd(x / "disease_cohort_list_lengths.csv")
    att = rd(x / "disease_cohort_attrition.csv")
    fig4row = att[att["stage"].str.contains("Fig 4 cohort")].iloc[0]
    ok("disease cohort 512 drugs / 5,013 pairs", (fig4row["drugs"], fig4row["pairs"]) == (512, 5013))
    ok("disease cohort median 6 candidates/drug",
       float(lc.set_index("quantity").loc["candidates per drug, median", "value"]) == 6.0)

    # full-model ROC-AUC / PR-AUC in three sources
    ab = rd(t / "tableS2_ablations__repro.csv").query("model == 'full' and stratum == 'all'").iloc[0]
    biv = rd(t / "tableS2_discrimination__primary.csv").query("kind == 'level' and scorer == 'full'").set_index("metric")
    e2f = e2.query("method == 'full' and cohort == 'test'").set_index("metric")
    roc = [ab["roc_auc"], biv.loc["roc", "estimate"], e2f.loc["auroc", "estimate"]]
    pr = [ab["pr_auc"], biv.loc["pr", "estimate"], e2f.loc["pr_auc", "estimate"]]
    ok("full ROC-AUC equal in repro / baseline_incremental_value / E2", np.allclose(roc, roc[0]) and
       round(roc[0], 3) == 0.771, f"{roc[0]:.4f}")
    ok("full PR-AUC equal in repro / baseline_incremental_value / E2", np.allclose(pr, pr[0]) and
       round(pr[0], 3) == 0.559, f"{pr[0]:.4f}")
    # Brier, full model, 2020-21
    bm = rd(t / "tableS4_brier__primary.csv").query("method == 'full' and cohort == 'all' and window == '2020-2021'")
    bv = rd(t / "tableS4_calibration__robustness_e2_B2000.csv").query("method == 'full' and metric == 'brier'")
    bs = rd(t / "figS2_calibration_metrics.csv").query("method == 'full_prob' and metric == 'brier'")
    b = [bm["brier"].iloc[0], bv["estimate"].iloc[0], bs["estimate"].iloc[0]]
    ok("full Brier (2020-21) equal in brier_comparison / E2 / Fig S2", np.allclose(b, b[0]) and round(b[0], 3) == 0.101,
       f"{b[0]:.4f}")
    # top-10% rate
    m3 = rd(t / "tableS3_prioritization__primary.csv").query(
        "method == 'full' and pct_selected == 10 and cohort == 'test (start >= 2020)'")["approval_rate"].iloc[0]
    v3 = rd(t / "tableS3_prioritization__robustness_e2_B2000.csv").query(
        "method == 'full' and metric == 'top10' and cohort == 'test'")["estimate"].iloc[0]
    ok("full top-10% rate equal in Fig 3 / E2", np.isclose(m3, v3) and round(m3, 3) == 0.670, f"{m3:.4f}")
    # headline validation numbers quoted in validation/REPORT.md
    d2 = rd(t / "tableS3_multiplicity__robustness_e2_B2000.csv").query("b == 'combined'").iloc[0]
    ok("E2 robustness Holm family: full - combined top 10% +7.6 pp, p 0.026, Holm p 0.052 (one B = 2,000 run)",
       round(d2["diff"] * 100, 1) == 7.6 and round(d2["p"], 3) == 0.026 and round(d2["p_holm"], 3) == 0.052)
    # authoritative primary values (B = 1,000), read from the primary tables
    lv = rd(t / "tableS3_prioritization__primary.csv").query("pct_selected == 10")
    for m, lo, hi in (("full", 58.6, 74.4), ("md", 58.8, 73.7), ("drug_rate", 43.1, 59.6), ("disease", 37.2, 49.7)):
        r = lv[(lv["method"] == m) & (lv["cohort"] == "test (start >= 2020)")].iloc[0]
        ok(f"primary top-10% CI {m} {lo}-{hi}%", (round(r["lo"] * 100, 1), round(r["hi"] * 100, 1)) == (lo, hi),
           f"{r['lo'] * 100:.1f}-{r['hi'] * 100:.1f}")
    cp = rd(t / "tableS3_prioritization_comparisons__primary.csv").query("pct_selected == 10 and model == 'full'")
    g = cp[(cp["baseline"] == "drug_rate") & (cp["cohort"] == "test (start >= 2020)")].iloc[0]
    ok("primary full - drug rate gap CI 8.5-22.0 pp", (round(g["pp_lo"] * 100, 1), round(g["pp_hi"] * 100, 1)) ==
       (8.5, 22.0), f"{g['pp_lo'] * 100:.1f}-{g['pp_hi'] * 100:.1f}")
    for b, pv in (("drug_rate", 0.014), ("disease", 0.002)):
        r = cp[(cp["baseline"] == b) & (cp["cohort"] == "mature (start 2020-21)")].iloc[0]
        ok(f"primary mature top 10% full vs {b} p = {pv}", np.isclose(r["p"], pv), f"{r['p']}")
    holm_in_primary = [p.name for p in t.glob("*__primary.csv") if "p_holm" in pd.read_csv(p, nrows=0).columns
                       and not p.name.startswith("tableS4_brier")]
    ok("no Holm p in primary tables except the Brier run's own", not holm_in_primary, ", ".join(holm_in_primary))
    k1 = rd(x / "disease_topk_comparisons.csv")
    ok("Fig 4 k = 1 rows present", (k1["k"] == 1).any())
    feat = rd(x / "features_dimensionality.csv").set_index("group")
    ok("feature input 250 dims (5 x 50)", feat.loc["total", "components"] == 250)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regenerate", action="store_true", help="rerun the fig3/fig4 generators first")
    ap.add_argument("--skip-extract", action="store_true",
                    help="do not rerun extract/ (figures S2-S3 and extracted tables are kept as they are)")
    args = ap.parse_args()
    py = [sys.executable]
    if args.regenerate:
        print("== regenerate upstream (fig3 selection, fig4 top-k and ranking)")
        for s in REGENERATE:
            run(py + [s])
    for d in ("figures", "tables", "text_numbers"):
        (HERE / d).mkdir(exist_ok=True)
    if not args.skip_extract:
        print("== extractors")
        for s in EXTRACTORS:
            run(py + [str(HERE / s), str(HERE)])
    print("== remove stale copied tables")
    keep = {o for o, *_ in COPIES}
    for p in (HERE / "tables").glob("table*.csv"):
        if p.name.startswith("tableS1_"):
            continue  # written by extract/table1_cohort.py
        if f"tables/{p.name}" not in keep:
            print(f"   removed {p.name}")
            p.unlink()
    print("== collect")
    manifest = collect()
    for m in manifest:
        m["generator"] = ""
    manifest += extracted_manifest()
    man = pd.DataFrame(manifest)
    man["source_git_commit"] = [git_commit(s) if "*" not in s and ";" not in s and "{" not in s and
                                (REPO / s.split(" ")[0]).exists() else "" for s in man["source"]]
    man["model_version"] = "repro (released models)"
    man["sha256"] = [sha(HERE / o) for o in man["output"]]
    man = man[["output", "source", "filter", "generator", "analysis", "model_version", "source_git_commit", "sha256"]]
    man.sort_values(["output", "source"]).to_csv(HERE / "MANIFEST.csv", index=False)
    print(f"   {man['output'].nunique()} outputs from {man['source'].nunique()} sources -> MANIFEST.csv")
    print("== checks")
    res = checks()
    print("\n".join("   " + r for r in res))
    if any(r.startswith("FAIL") for r in res):
        sys.exit("consistency checks failed")


if __name__ == "__main__":
    main()
