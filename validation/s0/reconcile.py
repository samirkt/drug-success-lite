#!/usr/bin/env python3
"""S0: check every number in the manuscript against the reproduced outputs.

Reads the reproduced result files (repro/, paper_figures/, analysis/) and compares each to the value reported in
the manuscript (LOA_Prediction_Manuscript_Clinical_Translation_Revised.docx, sha256 in ../archive/manuscript_v1).
A number matches when the reproduced value, rounded to the manuscript's precision, equals the reported value.
Numbers no script in this repo produces are listed as 'untraced'.

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/s0/reconcile.py      # writes manuscript_numbers.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
F3 = REPO / "paper_figures" / "fig3_program_prioritization" / "data"
F4 = REPO / "paper_figures" / "fig4_topk_approval_rate"
BR = REPO / "analysis" / "brier_comparison"
LABEL_AUDIT = REPO.parent / "drug-success-report" / "outputs" / "label_eval_v2" / "label_eval_review.csv"


def load():
    d = REPO / "repro" / "data"
    tr = pd.concat([pd.read_parquet(d / f, columns=["candidate_id", "label", "earliest_start_date", "icd_codes", "indication"])
                    for f in ("train.parquet", "validation.parquet")])
    te = pd.read_parquet(d / "test.parquet", columns=["candidate_id", "label", "earliest_start_date", "icd_codes", "indication"])
    return tr, te


def main() -> None:
    tr, te = load()
    allp = pd.concat([tr, te])
    drug = allp.candidate_id.str.split("__").str[0]
    disease = allp.indication  # "diseases" = distinct normalized indication strings (1,967 distinct ICD-10 code sets)
    te_year = pd.to_datetime(te.earliest_start_date).dt.year
    mature = te[te_year <= 2021]

    curves = {s: pd.read_csv(F3 / f"curves{s}.csv") for s in ("", "_2020_2021")}
    comps = {s: pd.read_csv(F3 / f"comparisons{s}.csv") for s in ("", "_2020_2021")}

    def cur(method, pct, col="approval_rate", s=""):
        c = curves[s]
        return float(c[(c.method == method) & (c.pct_selected == pct)][col].iloc[0])

    def comp(baseline, pct, col, s="", model="full"):
        c = comps[s]
        return float(c[(c.model == model) & (c.baseline == baseline) & (c.pct_selected == pct)][col].iloc[0])

    preds = {m: pd.read_parquet(REPO / "repro" / "results" / f"{m}_predictions.parquet")
             for m in ("full", "molecule_disease")}
    auc = {m: roc_auc_score(p.label, p.y_proba) for m, p in preds.items()}
    ap = {m: average_precision_score(p.label, p.y_proba) for m, p in preds.items()}

    br = pd.read_csv(BR / "results.csv")
    br = br[(br.cohort == "all") & (br.window == "2020-2021")].set_index("method")
    brc = pd.read_csv(BR / "comparisons.csv")
    brc = brc[(brc.cohort == "all") & (brc.window == "2020-2021")]

    def brp(model, base, col="p"):
        return float(brc[(brc.model == model) & (brc.baseline == base)][col].iloc[0])

    f4 = pd.read_csv(F4 / "results.csv")
    f4c = pd.read_csv(F4 / "comparisons.csv")

    def r4(sel, k=1, col="estimate"):
        return float(f4[(f4.selector == sel) & (f4.k == k)][col].iloc[0])

    def c4(sel, k=1, col="estimate"):
        return float(f4c[(f4c.kind == "diff") & (f4c.selector == sel) & (f4c.k == k)][col].iloc[0])

    # (claim_id, location, quantity, reported, decimals, reproduced, source)
    # decimals: rounding applied to the reproduced value; pct quantities are scaled x100 first.
    P = lambda v: 100 * v  # noqa: E731
    rows = [
        # --- cohort ---
        ("cohort_n", "Abstract; Results 2.1; Methods", "resolved programs", 14134, 0, len(allp), "repro/data"),
        ("cohort_pos", "Results 2.1; Methods", "approved programs", 2469, 0, int(allp.label.sum()), "repro/data"),
        ("cohort_neg", "Results 2.1; Methods", "unapproved programs", 11665, 0, int((allp.label == 0).sum()), "repro/data"),
        ("cohort_drugs", "Results 2.1", "drugs", 3238, 0, drug.nunique(), "repro/data (candidate_id drug prefix)"),
        ("cohort_diseases", "Results 2.1", "diseases", 4190, 0, disease.nunique(), "repro/data (distinct indication strings; only 1,967 distinct ICD-10 sets)"),
        ("cohort_dis_per_drug", "Results 2.1", "diseases per drug", 4.37, 2, len(allp) / drug.nunique(), "repro/data"),
        ("train_n", "Results 2.2; Methods", "programs <=2019", 11497, 0, len(tr), "repro/data"),
        ("test_n", "Results 2.2; Methods", "programs >=2020", 2637, 0, len(te), "repro/data"),
        ("test_pos", "Results 2.2", "approved test programs", 624, 0, int(te.label.sum()), "repro/data"),
        ("test_prev", "Results 2.2; Fig 3 caption", "test approval rate %", 23.7, 1, P(te.label.mean()), "repro/data"),
        ("mature_n", "Results 2.2; Methods", "2020-21 programs", 1486, 0, len(mature), "repro/data"),
        ("mature_pos", "Results 2.2", "2020-21 approved", 210, 0, int(mature.label.sum()), "repro/data"),
        ("mature_prev", "Results 2.2", "2020-21 approval rate %", 14.1, 1, P(mature.label.mean()), "repro/data"),
        # --- program prioritization, full holdout (Fig 3) ---
        ("top10_full", "Abstract; Results 2.2", "top10% full %", 67.0, 1, P(cur("full", 10)), "fig3 curves.csv"),
        ("top10_full_lo", "Results 2.2", "top10% full CI lo %", 58.6, 1, P(cur("full", 10, "lo")), "fig3 curves.csv"),
        ("top10_full_hi", "Results 2.2", "top10% full CI hi %", 74.4, 1, P(cur("full", 10, "hi")), "fig3 curves.csv"),
        ("top10_drug", "Abstract; Results 2.2", "top10% drug rate %", 51.2, 1, P(cur("drug_rate", 10)), "fig3 curves.csv"),
        ("top10_drug_lo", "Results 2.2", "top10% drug rate CI lo %", 43.1, 1, P(cur("drug_rate", 10, "lo")), "fig3 curves.csv"),
        ("top10_drug_hi", "Results 2.2", "top10% drug rate CI hi %", 59.6, 1, P(cur("drug_rate", 10, "hi")), "fig3 curves.csv"),
        ("top10_dis", "Results 2.2", "top10% disease rate %", 43.4, 1, P(cur("disease", 10)), "fig3 curves.csv"),
        ("top10_dis_lo", "Results 2.2", "top10% disease rate CI lo %", 37.2, 1, P(cur("disease", 10, "lo")), "fig3 curves.csv"),
        ("top10_dis_hi", "Results 2.2", "top10% disease rate CI hi %", 49.7, 1, P(cur("disease", 10, "hi")), "fig3 curves.csv"),
        ("top10_gap", "Abstract; Results 2.2; Fig 1", "full - drug rate pp", 15.8, 1, P(comp("drug_rate", 10, "pp_gap")), "fig3 comparisons.csv"),
        ("top10_gap_lo", "Results 2.2", "gap CI lo pp", 8.5, 1, P(comp("drug_rate", 10, "pp_lo")), "fig3 comparisons.csv"),
        ("top10_gap_hi", "Results 2.2", "gap CI hi pp", 22.0, 1, P(comp("drug_rate", 10, "pp_hi")), "fig3 comparisons.csv"),
        ("top10_gap_p_lt_0.01", "Results 2.2", "gap p < 0.01 (1=true)", 1, 0, float(comp("drug_rate", 10, "p") < 0.01), "fig3 comparisons.csv"),
        ("top10_md", "Results 2.2", "top10% md %", 65.9, 1, P(cur("md", 10)), "fig3 curves.csv"),
        ("top10_md_lo", "Results 2.2", "top10% md CI lo %", 58.8, 1, P(cur("md", 10, "lo")), "fig3 curves.csv"),
        ("top10_md_hi", "Results 2.2", "top10% md CI hi %", 73.7, 1, P(cur("md", 10, "hi")), "fig3 curves.csv"),
        ("top5_full", "Results 2.2", "top5% full %", 80.3, 1, P(cur("full", 5)), "fig3 curves.csv"),
        ("top5_drug", "Results 2.2", "top5% drug rate %", 57.8, 1, P(cur("drug_rate", 5)), "fig3 curves.csv"),
        ("top5_dis", "Results 2.2", "top5% disease rate %", 45.8, 1, P(cur("disease", 5)), "fig3 curves.csv"),
    ]
    for pct in (5, 10, 20):
        for b in ("drug_rate", "disease"):
            rows.append((f"sig_top{pct}_{b}", "Results 2.2; Fig 3", f"top{pct}% full vs {b} p<0.05 (1=true)", 1, 0,
                         float(comp(b, pct, "p") < 0.05), "fig3 comparisons.csv"))
    rows += [
        ("sig_top50_disease", "Results 2.2; Fig 3", "top50% full vs disease p<0.05 (1=true)", 1, 0,
         float(comp("disease", 50, "p") < 0.05), "fig3 comparisons.csv"),
        ("sig_top50_drug", "Results 2.2; Fig 3", "top50% full vs drug p<0.05 (0=not sig)", 0, 0,
         float(comp("drug_rate", 50, "p") < 0.05), "fig3 comparisons.csv"),
        # --- discrimination ---
        ("roc_full", "Results 2.2", "ROC-AUC full", 0.771, 3, auc["full"], "repro/results"),
        ("pr_full", "Results 2.2", "PR-AUC full", 0.559, 3, ap["full"], "repro/results"),
        ("roc_md", "Results 2.2", "ROC-AUC md", 0.773, 3, auc["molecule_disease"], "repro/results"),
        ("pr_md", "Results 2.2", "PR-AUC md", 0.550, 3, ap["molecule_disease"], "repro/results"),
        # --- 2020-21 maturity ---
        ("m_top10_full", "Results 2.2", "2020-21 top10% full %", 49.1, 1, P(cur("full", 10, s="_2020_2021")), "fig3 curves_2020_2021.csv"),
        ("m_top10_drug", "Results 2.2", "2020-21 top10% drug rate %", 35.3, 1, P(cur("drug_rate", 10, s="_2020_2021")), "fig3 curves_2020_2021.csv"),
        ("m_top10_drug_p", "Results 2.2", "2020-21 full vs drug p", 0.014, 3, comp("drug_rate", 10, "p", s="_2020_2021"), "fig3 comparisons_2020_2021.csv"),
        ("m_top10_dis", "Results 2.2", "2020-21 top10% disease rate %", 31.6, 1, P(cur("disease", 10, s="_2020_2021")), "fig3 curves_2020_2021.csv"),
        ("m_top10_dis_p", "Results 2.2", "2020-21 full vs disease p", 0.002, 3, comp("disease", 10, "p", s="_2020_2021"), "fig3 comparisons_2020_2021.csv"),
        # --- Brier, 2020-21 ---
        ("brier_full", "Results 2.2", "Brier full", 0.1013, 4, br.loc["full", "brier"], "brier_comparison results.csv"),
        ("brier_full_lo", "Results 2.2", "Brier full CI lo", 0.0886, 4, br.loc["full", "lo"], "brier_comparison results.csv"),
        ("brier_full_hi", "Results 2.2", "Brier full CI hi", 0.1147, 4, br.loc["full", "hi"], "brier_comparison results.csv"),
        ("brier_drug", "Results 2.2", "Brier drug rate", 0.1175, 4, br.loc["drug_rate", "brier"], "brier_comparison results.csv"),
        ("brier_drug_lo", "Results 2.2", "Brier drug CI lo", 0.1042, 4, br.loc["drug_rate", "lo"], "brier_comparison results.csv"),
        ("brier_drug_hi", "Results 2.2", "Brier drug CI hi", 0.1313, 4, br.loc["drug_rate", "hi"], "brier_comparison results.csv"),
        ("brier_dis", "Results 2.2", "Brier disease rate", 0.1171, 4, br.loc["disease", "brier"], "brier_comparison results.csv"),
        ("brier_dis_lo", "Results 2.2", "Brier disease CI lo", 0.1031, 4, br.loc["disease", "lo"], "brier_comparison results.csv"),
        ("brier_dis_hi", "Results 2.2", "Brier disease CI hi", 0.1318, 4, br.loc["disease", "hi"], "brier_comparison results.csv"),
        ("brier_p_drug", "Results 2.2", "full vs drug p<0.001 (1=true)", 1, 0, float(brp("full", "drug_rate") < 0.001), "brier_comparison comparisons.csv"),
        ("brier_p_dis", "Results 2.2", "full vs disease p<0.001 (1=true)", 1, 0, float(brp("full", "disease") < 0.001), "brier_comparison comparisons.csv"),
        ("brier_holm_sig", "Methods", "full vs both rates Holm-significant (1=true)", 1, 0,
         float(max(brp("full", "drug_rate", "p_holm"), brp("full", "disease", "p_holm")) < 0.05), "brier_comparison comparisons.csv"),
        ("brier_md", "Results 2.2", "Brier md", 0.0992, 4, br.loc["md", "brier"], "brier_comparison results.csv"),
        ("brier_md_lo", "Results 2.2", "Brier md CI lo", 0.0873, 4, br.loc["md", "lo"], "brier_comparison results.csv"),
        ("brier_md_hi", "Results 2.2", "Brier md CI hi", 0.1118, 4, br.loc["md", "hi"], "brier_comparison results.csv"),
        # --- disease prioritization (Fig 4) ---
        ("f4_picks_1", "Fig 4 caption", "pairs selected k=1", 512, 0, r4("full model", 1, "picks"), "fig4 results.csv"),
        ("f4_picks_2", "Fig 4 caption", "pairs selected k=2", 1024, 0, r4("full model", 2, "picks"), "fig4 results.csv"),
        ("f4_picks_3", "Fig 4 caption", "pairs selected k=3", 1490, 0, r4("full model", 3, "picks"), "fig4 results.csv"),
        ("f4_picks_5", "Fig 4 caption", "pairs selected k=5", 2236, 0, r4("full model", 5, "picks"), "fig4 results.csv"),
        ("top1_full", "Abstract; Results 2.3", "top-1 full %", 50.9, 1, P(r4("full model")), "fig4 results.csv"),
        ("top1_full_lo", "Results 2.3", "top-1 full CI lo %", 47.4, 1, P(r4("full model", col="lo")), "fig4 results.csv"),
        ("top1_full_hi", "Results 2.3", "top-1 full CI hi %", 54.6, 1, P(r4("full model", col="hi")), "fig4 results.csv"),
        ("top1_txgnn", "Abstract; Results 2.3", "top-1 TxGNN %", 45.0, 1, P(r4("TxGNN (weak mask)")), "fig4 results.csv"),
        ("top1_txgnn_lo", "Results 2.3", "top-1 TxGNN CI lo %", 40.6, 1, P(r4("TxGNN (weak mask)", col="lo")), "fig4 results.csv"),
        ("top1_txgnn_hi", "Results 2.3", "top-1 TxGNN CI hi %", 49.6, 1, P(r4("TxGNN (weak mask)", col="hi")), "fig4 results.csv"),
        ("top1_gap", "Abstract; Results 2.3", "full - TxGNN pp", 5.9, 1, P(c4("full model - TxGNN (weak mask)")), "fig4 comparisons.csv"),
        ("top1_gap_lo", "Results 2.3", "gap CI lo pp", 1.1, 1, P(c4("full model - TxGNN (weak mask)", col="lo")), "fig4 comparisons.csv"),
        ("top1_gap_hi", "Results 2.3", "gap CI hi pp", 10.4, 1, P(c4("full model - TxGNN (weak mask)", col="hi")), "fig4 comparisons.csv"),
        ("top1_gap_p", "Results 2.3", "full vs TxGNN p", 0.022, 3, c4("full model - TxGNN (weak mask)", col="p"), "fig4 comparisons.csv"),
        ("top1_base", "Results 2.3", "top-1 disease rate %", 46.6, 1, P(r4("base rate (M=1)")), "fig4 results.csv"),
        ("top1_base_lo", "Results 2.3", "top-1 disease rate CI lo %", 42.6, 1, P(r4("base rate (M=1)", col="lo")), "fig4 results.csv"),
        ("top1_base_hi", "Results 2.3", "top-1 disease rate CI hi %", 50.3, 1, P(r4("base rate (M=1)", col="hi")), "fig4 results.csv"),
        ("top1_base_p", "Results 2.3", "full vs disease rate p", 0.032, 3, c4("full model - base rate (M=1)", col="p"), "fig4 comparisons.csv"),
        ("top1_random", "Results 2.3", "top-1 random %", 31.8, 1, P(r4("random")), "fig4 results.csv"),
        ("top1_md", "Results 2.3", "top-1 md %", 50.9, 1, P(r4("molecule + disease")), "fig4 results.csv"),
    ]
    for k in (2, 3):
        for b in ("TxGNN (weak mask)", "base rate (M=1)"):
            rows.append((f"f4_k{k}_above_{b[:5]}", "Results 2.3", f"k={k} full > {b} (1=true)", 1, 0,
                         float(r4("full model", k) > r4(b, k)), "fig4 results.csv"))
    for b in ("TxGNN (weak mask)", "base rate (M=1)"):
        rows.append((f"f4_k5_ns_{b[:5]}", "Results 2.3", f"k=5 full vs {b} p>=0.05 (1=true)", 1, 0,
                     float(c4(f"full model - {b}", 5, "p") >= 0.05), "fig4 comparisons.csv"))

    # --- label audit (sibling repo; manual review of 50 approved + 50 unapproved) ---
    if LABEL_AUDIT.exists():
        a = pd.read_csv(LABEL_AUDIT)
        v = a.manual_verdict.astype(str).str.lower()
        pos = a.outcome.isin(["Approved", "Commercialized"])
        ok = v.str.startswith("correct") | v.isin(["yes", "y", "true", "1", "agree"])
        rows += [
            ("audit_pos_ok", "Results 2.1", "approved calls confirmed /50", 48, 0, int((ok & pos).sum()), str(LABEL_AUDIT.relative_to(REPO.parent))),
            ("audit_neg_ok", "Results 2.1", "unapproved calls confirmed /50", 46, 0, int((ok & ~pos).sum()), str(LABEL_AUDIT.relative_to(REPO.parent))),
        ]

    # --- disease-prioritization cohort (fig4 run.py load(), one CV repeat) ---
    import importlib.util
    spec = importlib.util.spec_from_file_location("fig4run", F4 / "run.py")
    f4m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f4m)
    oof = f4m.load()
    r0 = oof[oof.repeat == oof.repeat.min()]
    rows += [
        ("f4_cohort_drugs", "Results 2.3; Methods", "disease cohort drugs", 512, 0, r0.drug.nunique(), "fig4 run.py load()"),
        ("f4_cohort_pairs", "Results 2.3; Methods", "disease cohort pairs", 5013, 0, len(r0), "fig4 run.py load()"),
        ("f4_cohort_pos", "Methods", "disease cohort approved pairs", 1209, 0, int(r0.label.sum()), "fig4 run.py load()"),
    ]

    untraced = [
        ("intro_86_90", "Introduction", "86-90% of programs fail (literature)", "cited refs 2,3"),
        ("intro_10_15", "Abstract", "10-15% approval (literature)", "cited"),
        ("intro_one_third", "Introduction", "one-third of approved drugs failed elsewhere (Siah et al. Table 2)", "external calculation"),
        ("repurposedrugs_1744", "Results 2.1", "RepurposeDrugs cohort 1,744 (656/1,088)", "cited ref 17"),
        ("eight_times", "Abstract; Results 2.1", "~8x previous dataset", "14,134 / 1,744 = 8.1"),
    ]

    out = pd.DataFrame(rows, columns=["claim_id", "location", "quantity", "reported", "decimals", "reproduced_raw", "source"])
    out["reproduced"] = [round(float(r), int(d)) for r, d in zip(out.reproduced_raw, out.decimals)]
    out["match"] = np.isclose(out.reproduced, out.reported.astype(float), atol=1e-12)
    out["status"] = np.where(out.match, "matched", "mismatch")
    un = pd.DataFrame(untraced, columns=["claim_id", "location", "quantity", "source"]).assign(status="untraced")
    out = pd.concat([out, un], ignore_index=True)
    out.to_csv(HERE / "manuscript_numbers.csv", index=False)
    print(out.status.value_counts().to_string())
    print(out[out.status == "mismatch"][["claim_id", "reported", "reproduced", "source"]].to_string(index=False))


if __name__ == "__main__":
    main()
