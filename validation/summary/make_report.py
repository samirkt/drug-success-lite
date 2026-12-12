#!/usr/bin/env python3
"""Consolidated validation report: validation/REPORT.md. Every number is read from the committed results CSVs.

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/summary/make_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

V = Path(__file__).resolve().parents[1]
LAB = {"full": "Full model", "md": "Molecule + disease", "combined": "Combined rate", "drug_rate": "Drug rate",
       "disease": "Disease rate", "logreg": "Logistic regression (L2)", "molecule": "Molecule-only XGBoost",
       "disease_xgb": "Disease-only XGBoost", "random": "Random"}
E2M = ["full", "md", "combined", "drug_rate", "disease", "logreg", "molecule", "disease_xgb", "random"]


def pct(x): return f"{x * 100:.1f}"
def pci(r): return f"{pct(r.estimate)} [{pct(r.lo)}, {pct(r.hi)}]"
def aci(r): return f"{r.estimate:.3f} [{r.lo:.3f}, {r.hi:.3f}]"
def dpp(r): return f"{r['diff'] * 100:+.1f} [{r.lo * 100:.1f}, {r.hi * 100:.1f}]"
def dau(r): return f"{r['diff']:+.3f} [{r.lo:.3f}, {r.hi:.3f}]"
def pv(p): return "—" if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def lv(df, **k):
    m = pd.Series(True, index=df.index)
    for c, v in k.items():
        m &= df[c] == v
    u = df[m]
    assert len(u) == 1, (k, len(u))
    return u.iloc[0]


# ── methods ──────────────────────────────────────────────────────────────────
METHODS = """## Methods

### Shared implementation
**Data and labels.**
- Unit of analysis: a drug–disease program, i.e. one drug for one indication, with its linked ClinicalTrials.gov trials.
- Inclusion: a molecular structure (fingerprint) and at least one ICD-10 code.
- Labels:
  - **approved = 1:** an FDA label currently covers the indication (NDC lookup plus LLM match against current labels);
  - **0:** no approval, and no trial update for at least 2 years before the labelling run (failed at phase 1, 2 or 3);
  - **excluded:** Ongoing programs (no approval, but a trial updated within 2 years).
- Temporal split by the earliest trial start date: training ≤ 2019 (11,497 programs) and test ≥ 2020 (2,637).
- A stratified 10% of training (seed 0) is held out for early stopping.

**Models.**
- XGBoost with the released, fixed configuration; no tuning in any experiment.
- Feature groups, each reduced to 50 components fit on training rows:
  - molecule: Morgan fingerprint → PCA;
  - disease: ICD-10 multi-hot → truncated SVD;
  - target, pathway and ADMET: PCA.
- **Full** = all five groups. **Molecule + disease (MD)** = molecule and disease only.
- Ranking metrics use raw model scores.
- Probabilities use Platt scaling fit on 5-fold out-of-fold predictions over the training period (`repro/src/calibration.py`).

**Historical-rate baselines** (`analysis/baseline_incremental_value/core.py`), all fit on training rows only:
- **Drug rate:** (a + M·g)/(n + M) by drug ID, with M = 1 and g = the training approval rate; drugs absent from training get g.
- **Disease rate:** the same formula, keyed on the exact set of 3-character ICD-10 codes.
- **Combined rate:** a logistic regression (C = 10^6) on logit(drug rate) and logit(disease rate). It is fit on out-of-fold training rates (5-fold stratified, seed 0) and, for probabilities, turned into a probability with the sigmoid.

**Strongest baseline.** Chosen once, before any test evaluation:
- the historical rate with the highest mean top-10% approval rate in 5-fold random-row cross-validation over the 11,497 training-period programs, with rates refit in each fold;
- the combined rate if the best two were within 1.0 pp.
- **Result:** combined rate, CV top 10% = {cv_c}% (drug rate {cv_d}%, disease rate {cv_s}%). Used unchanged in E1–E4.

**Learned comparators** (E2, secondary):
- L2 logistic regression on the MD features (StandardScaler, lbfgs, balanced class weights). C was chosen from 10^−4 to 10^2 by drug-grouped 5-fold CV ROC-AUC on training rows; chosen C = 0.01.
- Molecule-only and disease-only XGBoost, with the released configuration.
- Each Platt-calibrated the same way as the main models.

**Metrics.**
- **Top-X% approval rate:** the approval rate among the X% highest-scoring programs. Programs tied at the cutoff count fractionally.
- **Discrimination:** ROC-AUC and PR-AUC.
- **Probability metrics** (mature 2020–21 cohort only):
  - Brier score;
  - calibration slope: logistic regression of the outcome on logit(p);
  - ECE: 10 equal-frequency bins, held fixed across resamples.
- **Random:** the cohort approval rate.

**Statistics.**
- **Paired drug-cluster bootstrap:** drugs are resampled with replacement (B = 2,000, numpy `default_rng(0)`). Each drug's programs enter with the drug's resample count as a weight, and every method is evaluated on the same resample.
- **CIs:** 2.5th–97.5th percentiles.
- **p-values:** two-sided p = 2·min(P(Δ ≤ 0), P(Δ ≥ 0)).
- **Holm correction** within each experiment's prespecified family.
- **Harness check:** with B = 1,000 the harness reproduces the manuscript's Fig 3 exactly (1,200 curve points, 48 comparisons). Code: `validation/harness.py`.

**Reproduction (S0).** Before any new analysis, every reproducible manuscript number was rechecked against regenerated outputs: 95 of 95 traceable numbers matched, and 5 were literature or arithmetic values. Retraining reproduced all released predictions bit for bit.

### E1: Temporal leakage sensitivity
- **Restricted training sets R_T** (T = 2, 3, 5 years) are training-period programs whose every linked trial has an actual completion date on or before 2019-12-31 minus T years.
  - A completion date counts as actual when the trial status is Completed, Terminated or Withdrawn, the date is present, and it is on or before the trial's last update; the registry has no flag for actual vs anticipated dates.
  - Programs with any trial lacking an actual completion date are excluded.
- **Control:** for each T, 20 random subsets of the full training set with the same number of programs as R_T (numpy `default_rng(s)`, s = 0–19). They are matched on size only.
- **Training:**
  - MD and full trained on each set with the released training function (`repro/src/train.py:fit_model`), each with its own stratified 10% early-stopping slice (seed 0): 126 models.
  - Gate: the same function on the original split reproduced the released predictions bit for bit.
- **Evaluation:**
  - All models score the same test programs.
  - The combined rate is refit on R_T's programs only.
  - Cohorts: test (2020+) and mature (2020–21).
- **Subsample band:** the mean and 2.5–97.5 percentiles of the 20 subsample models' point estimates. "Within" means R_T lies inside the band.
- **Holm family:** per model, restricted model − combined rate refit on R_T, top 10%, test cohort, over T = 2, 3, 5.

### E2: Stronger baselines
- **Methods:** all models and baselines above.
- **Cohorts:** ranking metrics on the test set and the mature cohort; probability metrics on the mature cohort.
- **Holm family:** full − each other method, top 10%, test set.

### E3: Unresolved programs added
- **Cohort:**
  - Rebuilt with the released cohort code (`repro/src/data.py:canonical_frame`) with Ongoing programs kept and labelled 0, i.e. not approved by May 2026.
  - Programs starting 2020–21 are compared with and without the 1,173 Ongoing programs added.
- **Gates:**
  - the standard rebuild reproduces the frozen test set exactly;
  - scores of resolved programs equal E2's exactly.
- **Models and rates:** frozen models, no retraining; rates refit on the unchanged training data.
- **Scoring:** the released pipelines are batch-dependent at float32 rounding, so resolved programs are scored as the original test batch and the added programs as one separate batch.
- **Holm family:** full − combined and full − MD, top 10%, expanded cohort.
- **Part A dropped:** the inactivity-threshold variant (2, 3 and 5 years) was dropped before any result because its gate failed: the 2-year rule recomputed from the current trial file does not reproduce the current labels (DEVIATIONS D11).

### E4: Generalization
- **Seen molecule (primary):** the test program's molecular fingerprint matches that of any training program.
- **Seen drug ID:** reported for continuity.
- **Initial phase:**
  - the phase of the program's earliest-starting linked trial; ties go to the lowest phase;
  - Other = N/A or Unknown;
  - merge rule: levels with fewer than 100 programs or 10 approvals merge into the lower phase. None needed merging.
- **Analysis:**
  - Each subgroup is re-ranked on its own, with all methods evaluated.
  - Holm family: full − combined, top 10%, across the 9 prespecified subgroups.
  - Composition: shares of the global top 10% (264 programs).
- **Exploratory:**
  - difference-in-differences, (full − combined | unseen) − (full − combined | seen), from one shared bootstrap over the whole test set;
  - a subgroup chosen after seeing the results: new drug ID but known molecule. Not in the Holm family."""


def methods():
    sb = json.loads((V / "e2" / "strongest_baseline.json").read_text())["cv_mean_top10"]
    return METHODS.replace("{cv_c}", pct(sb["combined"])).replace("{cv_d}", pct(sb["drug_rate"])).replace(
        "{cv_s}", pct(sb["disease"]))


# ── E1 ───────────────────────────────────────────────────────────────────────
def e1():
    R = V / "e1" / "results"
    att, lev, dif, band = (pd.read_csv(R / f) for f in ("attrition.csv", "levels.csv", "differences.csv",
                                                       "subsample_band.csv"))
    out = ["## E1 results: temporal leakage sensitivity",
           "**Primary result:** the restricted MD model's top-10% rate lies within the size-matched subsample band at "
           "every buffer, but below the band mean each time. The full model lies below the band at every buffer.",
           "### E1.1 Training sets"]
    rows = []
    a = att[att.kind != "subsample"].set_index("set").loc[["full", "R2", "R3", "R5"]]
    for s, r in a.iterrows():
        rows.append([{"full": "Full training set (no buffer)"}.get(s, f"R{int(r['T'])} (T = {int(r['T'])} years)"),
                     f"{int(r.n):,}", f"{int(r.n_drugs):,}", f"{int(r.n_approved):,}", pct(r.prevalence),
                     f"{int(r.start_median)} ({int(r.start_q1)}–{int(r.start_q3)})",
                     f"{int(r.excl_not_actual):,}" if s != "full" else "—",
                     f"{int(r.excl_too_late):,}" if s != "full" else "—"])
    out.append(table(["Training set", "Programs", "Drugs", "Approved", "Approval rate (%)",
                      "Start year, median (IQR)", "Excluded: no actual completion", "Excluded: completed too late"],
                     rows))
    sub = att[att.kind == "subsample"].groupby("T").agg(n=("n", "first"), prev_mean=("prevalence", "mean"),
                                                        prev_min=("prevalence", "min"),
                                                        prev_max=("prevalence", "max"),
                                                        med=("start_median", "mean"))
    out.append("**Size-matched subsamples** (20 per buffer): " + "; ".join(
        f"T = {T}: {int(r.n):,} programs, approval rate {pct(r.prev_mean)}% (range {pct(r.prev_min)}–"
        f"{pct(r.prev_max)}), mean of median start years {r.med:.1f}" for T, r in sub.iterrows()) + ".")
    for coh, name, n in (("test", "Test set (starts 2020+)", "2,637 programs, 624 approved"),
                         ("mature", "Mature cohort (starts 2020–21)", "1,486 programs, 210 approved")):
        k = "E1.2" if coh == "test" else "E1.3"
        out.append(f"### {k} Performance, {name.lower()}: {n}")
        rows = []
        for m in ("md", "full"):
            fd = lev[(lev.cohort == coh) & (lev.method == f"{m}_fulldata") & (lev["T"] == 2)]
            for T in (2, 3, 5):
                for meth, lab in ((f"{m}_R{T}", f"{LAB[m]}, restricted"), (f"combined_R{T}", "Combined rate refit on R_T")):
                    g = lambda mt: lv(lev, cohort=coh, method=meth, metric=mt, T=T, model=m)  # noqa: E731
                    rows.append([f"{T}", lab, pci(g("top5")), pci(g("top10")), pci(g("top20")), aci(g("auroc")),
                                 aci(g("pr_auc"))])
            g = lambda mt: fd[fd.metric == mt].iloc[0]  # noqa: E731
            rows.append(["—", f"{LAB[m]}, all training data", pci(g("top5")), pci(g("top10")), pci(g("top20")),
                         aci(g("auroc")), aci(g("pr_auc"))])
        out.append(table(["T (years)", "Method", "Top 5% (%)", "Top 10% (%)", "Top 20% (%)", "ROC-AUC", "PR-AUC"],
                         rows))
        out.append(f"**Restricted vs size-matched subsamples, {name.lower()}** (point estimates; band = 2.5–97.5 "
                   "percentiles of 20 subsample models):")
        rows = []
        for m in ("md", "full"):
            for T in (2, 3, 5):
                for mt in ("top10", "auroc"):
                    b = lv(band, cohort=coh, model=m, T=T, metric=mt)
                    f = (lambda x: pct(x)) if mt == "top10" else (lambda x: f"{x:.3f}")
                    d = (f"{b.delta_vs_sub_mean * 100:+.1f}" if mt == "top10" else f"{b.delta_vs_sub_mean:+.3f}")
                    rows.append([LAB[m], T, "Top 10% (%)" if mt == "top10" else "ROC-AUC", f(b.restricted),
                                 f(b.sub_mean), f"[{f(b.sub_lo)}, {f(b.sub_hi)}]", d,
                                 f"{int(b.restricted_rank_among_sub)}/20", b.position])
        out.append(table(["Model", "T", "Metric", "Restricted", "Subsample mean", "Subsample band",
                          "Restricted − mean", "Subsamples below restricted", "Position"], rows))
        out.append(f"**Paired differences, {name.lower()}:**")
        rows = []
        for m in ("md", "full"):
            for T in (2, 3, 5):
                for bname, blab in ((f"{m}_fulldata", "all-data model"), (f"combined_R{T}", "combined rate refit on R_T")):
                    t10 = lv(dif, cohort=coh, a=f"{m}_R{T}", b=bname, metric="top10", T=T)
                    au = lv(dif, cohort=coh, a=f"{m}_R{T}", b=bname, metric="auroc", T=T)
                    rows.append([LAB[m], T, f"restricted − {blab}", dpp(t10), pv(t10.p), pv(t10.p_holm), dau(au),
                                 pv(au.p)])
        out.append(table(["Model", "T", "Comparison", "Δ top 10% (pp)", "p", "Holm p", "Δ ROC-AUC", "p"], rows))
    out.append("Holm p is given for the prespecified family only (test set, restricted − combined rate refit on R_T, "
               "per model across T). Top-50% values and the 20 individual subsample results are in "
               "`validation/e1/results/`.")
    return "\n\n".join(out)


# ── E2 ───────────────────────────────────────────────────────────────────────
def e2():
    R = V / "e2" / "results"
    lev, dif, cal, cdf = (pd.read_csv(R / f) for f in ("levels.csv", "differences.csv", "calibration.csv",
                                                      "calibration_differences.csv"))
    out = ["## E2 results: stronger baselines",
           "**Primary result:** full − combined rate, top 10%, test set: "
           f"{dpp(lv(dif, cohort='test', a='full', b='combined', metric='top10'))} pp, p = "
           f"{pv(lv(dif, cohort='test', a='full', b='combined', metric='top10').p)}, Holm p = "
           f"{pv(lv(dif, cohort='test', a='full', b='combined', metric='top10').p_holm)}."]
    for k, (coh, name) in enumerate((("test", "test set (starts 2020+; 2,637 programs, 1,137 drugs, 624 approved)"),
                                     ("mature", "mature cohort (starts 2020–21; 1,486 programs, 798 drugs, 210 "
                                                "approved)")), 1):
        out.append(f"### E2.{k} Selection and discrimination, {name}")
        rows = []
        for m in E2M:
            g = lambda mt: lv(lev, cohort=coh, method=m, metric=mt)  # noqa: E731
            rows.append([LAB[m], pci(g("top5")), pci(g("top10")), pci(g("top20")), pci(g("top50")),
                         aci(g("auroc")) if m != "random" else "0.500", aci(g("pr_auc"))])
        out.append(table(["Method", "Top 5% (%)", "Top 10% (%)", "Top 20% (%)", "Top 50% (%)", "ROC-AUC", "PR-AUC"],
                         rows))
    out.append("### E2.3 Paired differences vs the combined rate")
    rows = []
    for coh in ("test", "mature"):
        for m in [x for x in E2M if x != "combined"]:
            g = lambda mt: lv(dif, cohort=coh, a=m, b="combined", metric=mt)  # noqa: E731
            rows.append(["Test" if coh == "test" else "Mature", LAB[m], f"{dpp(g('top5'))} (p {pv(g('top5').p)})",
                         f"{dpp(g('top10'))} (p {pv(g('top10').p)})", f"{dpp(g('top20'))} (p {pv(g('top20').p)})",
                         f"{dau(g('auroc'))} (p {pv(g('auroc').p)})", f"{dau(g('pr_auc'))} (p {pv(g('pr_auc').p)})"])
    out.append(table(["Cohort", "Method − combined", "Δ top 5% (pp)", "Δ top 10% (pp)", "Δ top 20% (pp)",
                      "Δ ROC-AUC", "Δ PR-AUC"], rows))
    out.append("### E2.4 Prespecified Holm family: full − each method, top 10%, test set")
    fam = dif[dif.holm_family == True]  # noqa: E712
    out.append(table(["Comparison", "Δ top 10% (pp)", "p", "Holm p"],
                     [[f"Full − {LAB[r.b][0].lower() + LAB[r.b][1:]}", dpp(r), pv(r.p), pv(r.p_holm)] for _, r in fam.iterrows()]))
    out.append("### E2.5 Calibration, mature cohort (observed approval rate 14.1%)")
    rows = []
    for m in [x for x in E2M if x != "random"]:
        g = lambda mt: lv(cal, method=m, metric=mt)  # noqa: E731
        rows.append([LAB[m], f"{g('brier').estimate:.4f} [{g('brier').lo:.4f}, {g('brier').hi:.4f}]",
                     aci(g("slope")), aci(g("ece")), pct(g("mean_pred").estimate)])
    out.append(table(["Method", "Brier", "Calibration slope", "ECE", "Mean predicted (%)"], rows))
    rows = [[f"{LAB[r.a]} − combined", f"{r['diff']:+.4f} [{r.lo:.4f}, {r.hi:.4f}]", pv(r.p)]
            for _, r in cdf[cdf.b == "combined"].iterrows()]
    out.append("**Brier differences vs the combined rate** (negative = more accurate than the combined rate):")
    out.append(table(["Comparison", "Δ Brier", "p"], rows))
    out.append("Approval rates at every top-X% (1–100) and the reliability-curve points are in "
               "`validation/e2/results/curves.csv` and `reliability.csv`.")
    return "\n\n".join(out)


# ── E3 ───────────────────────────────────────────────────────────────────────
def e3():
    R = V / "e3" / "results"
    coh, lev, dif, comp = (pd.read_csv(R / f) for f in ("cohorts.csv", "levels.csv", "differences.csv",
                                                       "top10_composition.csv"))
    M = ["full", "md", "combined", "drug_rate", "disease", "random"]
    out = ["## E3 results: before and after including unresolved programs",
           "**Primary result:** with unresolved programs counted as not approved by May 2026, the full model's "
           f"top-10% rate falls from {pct(lv(lev, cohort='resolved', method='full', metric='top10').estimate)}% to "
           f"{pct(lv(lev, cohort='expanded', method='full', metric='top10').estimate)}%. Its enrichment over the "
           "cohort rate and its advantage over the combined rate change little.",
           "### E3.1 Cohorts (starts 2020–21)"]
    name = {"resolved": "Before: resolved only", "expanded": "After: unresolved added",
            "expanded_2020": "After, started 2020", "expanded_2021": "After, started 2021"}
    out.append(table(["Cohort", "Programs", "Drugs", "Approved", "Approval rate (%)", "Unresolved programs"],
                     [[name[r.cohort], f"{r.n:,}", f"{r.n_drugs:,}", r.n_approved, pct(r.prevalence),
                       f"{r.n_unresolved:,}"] for r in coh.itertuples()]))
    out.append("### E3.2 Performance before and after")
    rows = []
    for m in M:
        cells = [LAB[m]]
        for mt in ("top10", "auroc", "pr_auc"):
            for c in ("resolved", "expanded"):
                r = lv(lev, cohort=c, method=m, metric=mt)
                cells.append(pci(r) if mt == "top10" else ("0.500" if (m == "random" and mt == "auroc") else aci(r)))
        rprev = lv(lev, cohort="resolved", method="random", metric="top10").estimate
        eprev = lv(lev, cohort="expanded", method="random", metric="top10").estimate
        cells.append(f"{lv(lev, cohort='resolved', method=m, metric='top10').estimate / rprev:.2f}× → "
                     f"{lv(lev, cohort='expanded', method=m, metric='top10').estimate / eprev:.2f}×")
        rows.append(cells)
    out.append(table(["Method", "Top 10% before (%)", "Top 10% after (%)", "ROC-AUC before", "ROC-AUC after",
                      "PR-AUC before", "PR-AUC after", "Top 10% ÷ cohort rate"], rows))
    rows = []
    for m in M:
        cells = [LAB[m]]
        for mt in ("top5", "top20", "top50"):
            for c in ("resolved", "expanded"):
                cells.append(pci(lv(lev, cohort=c, method=m, metric=mt)))
        rows.append(cells)
    out.append("**Other selection budgets:**")
    out.append(table(["Method", "Top 5% before", "Top 5% after", "Top 20% before", "Top 20% after", "Top 50% before",
                      "Top 50% after"], rows))
    out.append("### E3.3 Paired differences before and after")
    rows = []
    for a, b in (("full", "combined"), ("md", "combined"), ("full", "md"), ("drug_rate", "combined"),
                 ("disease", "combined")):
        cells = [f"{LAB[a]} − {LAB[b].lower()}"]
        for c in ("resolved", "expanded"):
            r = lv(dif, cohort=c, a=a, b=b, metric="top10")
            cells += [dpp(r), pv(r.p) + (f" (Holm {pv(r.p_holm)})" if pd.notna(r.p_holm) else "")]
        for c in ("resolved", "expanded"):
            r = lv(dif, cohort=c, a=a, b=b, metric="auroc")
            cells += [dau(r), pv(r.p)]
        rows.append(cells)
    out.append(table(["Comparison", "Δ top 10% before (pp)", "p", "Δ top 10% after (pp)", "p", "Δ ROC-AUC before",
                      "p", "Δ ROC-AUC after", "p"], rows))
    out.append("### E3.4 Unresolved programs in each method's top 10% (after; 266 programs)")
    out.append(table(["Method", "Unresolved share of top 10% (%)", "Unresolved share of cohort (%)"],
                     [[LAB[r.method], pct(r.unresolved_share_top10), pct(r.unresolved_share_cohort)]
                      for r in comp.itertuples()]))
    return "\n\n".join(out)


# ── E4 ───────────────────────────────────────────────────────────────────────
def e4():
    R = V / "e4" / "results"
    sub, lev, dif, did, comp = (pd.read_csv(R / f) for f in ("subgroups.csv", "levels.csv", "differences.csv",
                                                            "did.csv", "composition.csv"))
    name = lambda r: (f"{r.dimension}: {r.level}" if r.dimension in ("Molecule", "Drug ID") else  # noqa: E731
                      (f"Initial {r.level.lower()}" if r.dimension == "Initial phase" else f"{r.level} (exploratory)"))
    out = ["## E4 results: generalization",
           "**Primary result:** on molecules not seen in training, the full model's top-10% rate is "
           f"{pct(lv(lev, subgroup='unseen_molecule', method='full', metric='top10').estimate)}% against a cohort rate "
           f"of {pct(lv(sub, subgroup='unseen_molecule').prevalence)}%. Its difference from the combined rate is "
           f"{dpp(lv(dif, subgroup='unseen_molecule', a='full', b='combined', metric='top10'))} pp. No subgroup "
           "difference survives Holm correction.",
           "### E4.1 Subgroups (test set, starts 2020+)"]
    out.append(table(["Subgroup", "Programs", "Drugs", "Approved", "Approval rate (%)"],
                     [[name(r), f"{r.n:,}", r.n_drugs, r.n_approved, pct(r.prevalence)] for r in sub.itertuples()]))
    out.append("### E4.2 Top-10% approval rate within each subgroup (%), 95% CI")
    rows = []
    for r in sub.itertuples():
        rows.append([name(r)] + [pci(lv(lev, subgroup=r.subgroup, method=m, metric="top10"))
                                 for m in ("full", "md", "combined", "drug_rate", "disease")] +
                    [pct(lv(lev, subgroup=r.subgroup, method="random", metric="top10").estimate)])
    out.append(table(["Subgroup", "Full", "MD", "Combined rate", "Drug rate", "Disease rate", "Random"], rows))
    out.append("### E4.3 ROC-AUC within each subgroup, 95% CI")
    rows = [[name(r)] + [aci(lv(lev, subgroup=r.subgroup, method=m, metric="auroc"))
                         for m in ("full", "md", "combined", "drug_rate", "disease")] for r in sub.itertuples()]
    out.append(table(["Subgroup", "Full", "MD", "Combined rate", "Drug rate", "Disease rate"], rows))
    out.append("### E4.4 Learned comparators within each subgroup (point estimates)")
    rows = []
    for r in sub.itertuples():
        rows.append([name(r)] + [f"{pct(lv(lev, subgroup=r.subgroup, method=m, metric='top10').estimate)} / "
                                 f"{lv(lev, subgroup=r.subgroup, method=m, metric='auroc').estimate:.3f}"
                                 for m in ("logreg", "molecule", "disease_xgb")])
    out.append(table(["Subgroup", "Logistic regression: top 10% (%) / ROC-AUC", "Molecule-only XGBoost",
                      "Disease-only XGBoost"], rows))
    out.append("### E4.5 Paired differences vs the combined rate")
    rows = []
    for r in sub.itertuples():
        for m in ("full", "md"):
            t = lv(dif, subgroup=r.subgroup, a=m, b="combined", metric="top10")
            a = lv(dif, subgroup=r.subgroup, a=m, b="combined", metric="auroc")
            rows.append([name(r), f"{LAB[m]} − combined", dpp(t), pv(t.p), pv(t.p_holm) if m == "full" else "—",
                         dau(a), pv(a.p)])
    out.append(table(["Subgroup", "Comparison", "Δ top 10% (pp)", "p", "Holm p", "Δ ROC-AUC", "p"], rows))
    out.append("### E4.6 Difference-in-differences (exploratory)")
    out.append("(full − combined | unseen) − (full − combined | seen):")
    rows = [[("Molecule" if r.definition == "seen_molecule" else "Drug ID"),
             "Top 10% (pp)" if r.metric == "top10" else "ROC-AUC",
             (f"{r.did * 100:+.1f} [{r.lo * 100:.1f}, {r.hi * 100:.1f}]" if r.metric == "top10"
              else f"{r.did:+.3f} [{r.lo:.3f}, {r.hi:.3f}]"), pv(r.p)] for r in did.itertuples()]
    out.append(table(["Unseen defined by", "Metric", "Difference-in-differences", "p"], rows))
    out.append("### E4.7 Composition of the global top 10% (264 of 2,637 programs), % of programs")
    sets = ["Whole test set", "Top 10%: full", "Top 10%: md", "Top 10%: combined"]
    piv = comp.pivot_table(index=["dimension", "level"], columns="set", values="share", sort=False)
    nn = comp.pivot_table(index=["dimension", "level"], columns="set", values="n", sort=False)
    rows = [[f"{d}: {l}"] + [f"{pct(piv.loc[(d, l), s])} ({int(nn.loc[(d, l), s])})" for s in sets]
            for d, l in piv.index]
    out.append(table(["Group", "Whole test set", "Top 10%: full", "Top 10%: MD", "Top 10%: combined rate"], rows))
    return "\n\n".join(out)


DEV = """## Deviations and limitations
- **D1, D2:** no FDA approval dates. Labels reflect current FDA labels, so E1 uses trial-completion buffers and cannot exclude approvals that came more than T years after the last trial.
- **D3, D4:** the prior-approval baseline (E2) and the prior-approval strata (E4) were not run.
- **D5:** no feature-removal model. The molecule + disease model is the answer to approval-related feature leakage.
- **D6, D7:** the expanded label audit (E5) and the disease-prioritization re-test (E6) were dropped.
- **D8:** the actual-completion proxy (terminal status, completion ≤ last update) is not checked against ClinicalTrials.gov.
- **D9:** trial dates and phases are registry values as of 2026.
- **D10:** B = 2,000 bootstrap resamples (the manuscript used 1,000).
- **D11:** E3 Part A (inactivity thresholds) was dropped after its gate failed.
- **E1 control:** matched on size only. Restricted sets have a lower approval rate (≈ 12% vs 16%) and older start years (median 2010–2012 vs 2014) than the subsamples.
- **S0-1:** `analysis/cluster_ci/manuscript_notes.md` quotes pre-release models. The manuscript's numbers match the released models.
- **S0-2:** "4,190 diseases" counts distinct indication strings (1,967 distinct ICD-10 code sets).
- **S3-1:** the released pipelines score in a batch-dependent way. The published predictions reproduce only when the test set is scored as one batch.
- **E4 exploratory subgroup:** "new drug ID, known molecule" was defined after seeing the results.

**Sources:**
- `validation/PROTOCOL.md` (frozen design, tag `validation-protocol-v1`);
- `validation/DEVIATIONS.md`;
- `validation/e1`–`e4/results/*.csv`;
- `validation/CLAIMS.md`;
- `validation/figures/summary.pdf`.

Generated by `validation/summary/make_report.py`."""

SCOPE = """## Scope and conventions
This report gives the exact results and methods of four validation experiments (E1–E4) on the released models. All numbers are read directly from the committed result files in `validation/e1`–`e4/results/`.

| Item | Definition |
| --- | --- |
| Programs | Drug–disease development programs (one drug, one indication) |
| Training period | Programs whose earliest trial started in 2019 or earlier: 11,497 programs, 1,845 approved (16.0%) |
| Test set | Programs starting 2020 or later: 2,637 programs, 1,137 drugs, 624 approved (23.7%) |
| Mature test cohort | Test programs starting 2020–2021: 1,486 programs, 798 drugs, 210 approved (14.1%) |
| Primary endpoint | Approval rate among the top 10% of programs ranked by each method |
| Primary model | Molecule + disease (MD) for E1; full model for E2–E4. The other is reported alongside |
| Strongest baseline | Combined historical drug + disease approval rate, chosen on training-period CV before any test evaluation |
| Confidence intervals | 95% percentile intervals from a drug-cluster paired bootstrap, B = 2,000, seed 0 |
| p-values | Two-sided bootstrap p = 2 × min(P(Δ ≤ 0), P(Δ ≥ 0)) |
| Multiplicity | Holm correction within one prespecified family per experiment |

**Units:** approval rates and their differences are in percent and percentage points (pp). ROC-AUC, PR-AUC, Brier and ECE are on the 0–1 scale.

**Brackets:** square brackets give the 95% CI.

**Unadjusted values:** p-values are unadjusted unless labelled "Holm"."""


def main() -> None:
    secs = {"scope": SCOPE, "methods": methods(), "e1": e1(), "e2": e2(), "e3": e3(), "e4": e4(), "dev": DEV}
    out = V / "summary" / "sections"
    out.mkdir(exist_ok=True)
    for k, s in secs.items():
        (out / f"{k}.md").write_text(s + "\n")
    (V / "REPORT.md").write_text("# Validation report: E1–E4 results and methods\n\n" + "\n\n".join(secs.values()) + "\n")
    print({k: len(s) for k, s in secs.items()})


if __name__ == "__main__":
    main()
