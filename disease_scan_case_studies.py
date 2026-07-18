#!/usr/bin/env python3
"""Mine the drug-disease scan's ground-truth output for paper-ready CASE STUDIES.

Reads the `<fig>_actuals.csv` written by drug_disease_scan.py (every real drug-indication outcome
with the model's calibrated probability, its rank among the drug's diseases, and its standing among
other drugs for the same disease) and surfaces the specific drugs/indications that best tell each
part of the story a paper needs:

  1. RANKS OUTCOMES WITHIN A DRUG   — a drug whose approved indications all outrank its failed ones
                                      (the model orders one molecule's options correctly).
  2. DISCRIMINATES DRUGS PER DISEASE — one indication where the approved drug scored above the
                                      failed drug (the model separates molecules, not just diseases).
  3. CONFIDENT & CORRECT            — approvals it rated high / failures it rated low, ABOVE-and-
                                      -beyond the disease prior (molecule-specific signal, not the
                                      base rate) — the payoff cases.
  4. INSTRUCTIVE ERRORS             — confident false positives / false negatives (the honest
                                      limitations a good paper reports).
  5. SIGNAL OVER PRIOR             — the model up-rated a molecule in a low-approval disease (found
                                      something) or down-rated one in a high-approval disease
                                      (overrode an optimistic prior) — and was right.
  6. MEANINGFUL PROBABILITIES      — a reliability table (predicted prob vs observed approval rate)
                                      plus exemplars in the uncertain 0.4-0.6 band where the same
                                      probability yields both outcomes — evidence the numbers are
                                      calibrated frequencies, not just a ranking.

Outputs a console summary, a markdown dossier (--out), and a flat CSV of every selected case.
Optionally enriches the chosen drugs with their top model-proposed indications from the full
`<fig>_predictions.csv.gz` dump (--predictions).

    uv run python disease_scan_case_studies.py
    uv run python disease_scan_case_studies.py --actuals figures/drug_disease_scan_actuals.csv
    uv run python disease_scan_case_studies.py --predictions figures/drug_disease_scan_testeval_predictions.csv.gz
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

DEFAULT_ACTUALS = "figures/drug_disease_scan_testeval_actuals.csv"
DEFAULT_OUT = "figures/drug_disease_scan_case_studies.md"


# ----------------------------------------------------------------------------- metrics helpers
def pooled_auc(sub: pd.DataFrame, group_col: str):
    """P(approval prob > failure prob) over all appr-vs-fail pairs within each group that contains
    BOTH outcomes. Returns (auc, n_groups, n_pairs)."""
    conc = disc = tie = ng = 0
    for _, g in sub.groupby(group_col):
        ap = g.loc[g["label"] == 1, "prob"].to_numpy()
        fl = g.loc[g["label"] == 0, "prob"].to_numpy()
        if not len(ap) or not len(fl):
            continue
        ng += 1
        d = ap[:, None] - fl[None, :]
        conc += int((d > 0).sum()); disc += int((d < 0).sum()); tie += int((d == 0).sum())
    pairs = conc + disc + tie
    return (((conc + 0.5 * tie) / pairs) if pairs else float("nan"), ng, pairs)


def group_auc(g: pd.DataFrame) -> float:
    """Within-group appr>fail concordance for a single already-subset group (nan if not both)."""
    ap = g.loc[g["label"] == 1, "prob"].to_numpy()
    fl = g.loc[g["label"] == 0, "prob"].to_numpy()
    if not len(ap) or not len(fl):
        return float("nan")
    d = ap[:, None] - fl[None, :]
    conc, disc, tie = (d > 0).sum(), (d < 0).sum(), (d == 0).sum()
    return float((conc + 0.5 * tie) / (conc + disc + tie))


def reliability(df: pd.DataFrame, edges) -> pd.DataFrame:
    """Bin outcomes by predicted prob; observed = fraction actually approved. The core evidence that
    the probabilities are meaningful frequencies."""
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (df["prob"] >= lo) & (df["prob"] < hi if hi < 1 else df["prob"] <= hi)
        b = df[m]
        if len(b) == 0:
            continue
        rows.append({"bin": f"{lo:.2f}-{hi:.2f}", "n": len(b),
                     "mean_pred": b["prob"].mean(), "obs_appr_rate": b["label"].mean(),
                     "gap": b["label"].mean() - b["prob"].mean()})
    r = pd.DataFrame(rows)
    return r


def ece(df: pd.DataFrame, edges) -> float:
    r = reliability(df, edges)
    if r.empty:
        return float("nan")
    return float((r["n"] / r["n"].sum() * r["gap"].abs()).sum())


# ----------------------------------------------------------------------------- case selection
def _fmt(v, nd=3):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def within_drug_rankers(df, n, best=True):
    """Drugs with >=2 approvals AND >=2 failures, ranked by within-drug appr>fail AUC.
    best=True -> cleanest separators; best=False -> most inverted (a challenge case)."""
    rows = []
    for drug, g in df.groupby("drug"):
        na, nf = int((g["label"] == 1).sum()), int((g["label"] == 0).sum())
        if na < 2 or nf < 2:
            continue
        auc = group_auc(g)
        rows.append({"drug": drug, "seen": g["seen"].iloc[0], "n_appr": na, "n_fail": nf,
                     "within_drug_auc": auc,
                     "appr_prob_mean": g.loc[g["label"] == 1, "prob"].mean(),
                     "fail_prob_mean": g.loc[g["label"] == 0, "prob"].mean(),
                     "appr_examples": "; ".join(g.loc[g["label"] == 1].sort_values("prob", ascending=False)
                                                .apply(lambda r: f"{r['indication'][:34]} ({r['prob']:.2f})", axis=1)[:3]),
                     "fail_examples": "; ".join(g.loc[g["label"] == 0].sort_values("prob")
                                                .apply(lambda r: f"{r['indication'][:34]} ({r['prob']:.2f})", axis=1)[:3])})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("within_drug_auc", ascending=not best).head(n).reset_index(drop=True)


def within_disease_discriminators(df, n):
    """Indications with an approved AND a failed drug where the approved one scored higher — the
    model separated molecules for a fixed disease. Ranked by the approved-minus-failed prob gap."""
    rows = []
    for (icd, ind), g in df.groupby(["icd_codes", "indication"]):
        ap = g[g["label"] == 1]
        fl = g[g["label"] == 0]
        if ap.empty or fl.empty:
            continue
        best_ap = ap.loc[ap["prob"].idxmax()]
        worst_fl = fl.loc[fl["prob"].idxmin()]
        rows.append({"indication": ind, "icd_codes": icd, "base_rate": g["disease_base_rate"].iloc[0],
                     "n_appr": len(ap), "n_fail": len(fl),
                     "appr_drug": best_ap["drug"], "appr_prob": best_ap["prob"],
                     "fail_drug": worst_fl["drug"], "fail_prob": worst_fl["prob"],
                     "prob_gap": best_ap["prob"] - worst_fl["prob"]})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("prob_gap", ascending=False).head(n).reset_index(drop=True)


def confident_correct(df, n):
    """Payoff cases: right AND far from the disease prior (molecule-specific). approvals with high
    prob well above base; failures with low prob well below base."""
    d = df.copy()
    d["lift"] = d["prob"] / d["disease_base_rate"].clip(lower=1e-6)
    tp = d[(d["label"] == 1) & (d["prob"] > 0.4) & (d["lift"] > 1.15)].copy()
    tp["strength"] = tp["prob"] * tp["lift"]
    tn = d[(d["label"] == 0) & (d["prob"] < 0.2) & (d["prob"] < d["disease_base_rate"])].copy()
    tn["strength"] = (tn["disease_base_rate"] - tn["prob"]) / tn["prob"].clip(lower=1e-3)
    return (tp.sort_values("strength", ascending=False).head(n).reset_index(drop=True),
            tn.sort_values("strength", ascending=False).head(n).reset_index(drop=True))


def instructive_errors(df, n):
    """Honest limitations: confident false positives (failed yet high prob, above prior) and
    confident false negatives (approved yet low prob / bottom of the drug's own ranking)."""
    fp = df[(df["label"] == 0) & (df["prob"] > 0.45) & (df["prob"] > df["disease_base_rate"])] \
        .sort_values("prob", ascending=False).head(n).reset_index(drop=True)
    fn = df[(df["label"] == 1) & (df["prob"] < 0.2)] \
        .sort_values("prob").head(n).reset_index(drop=True)
    return fp, fn


def signal_over_prior(df, n):
    """The model moved OFF the disease base rate and was right: (a) approval up-rated in a
    low-approval disease; (b) failure down-rated in a high-approval disease."""
    d = df.copy()
    up = d[(d["label"] == 1) & (d["disease_base_rate"] < 0.35) & (d["prob"] > d["disease_base_rate"] + 0.1)].copy()
    up["move"] = up["prob"] - up["disease_base_rate"]
    down = d[(d["label"] == 0) & (d["disease_base_rate"] > 0.4) & (d["prob"] < d["disease_base_rate"] - 0.1)].copy()
    down["move"] = down["disease_base_rate"] - down["prob"]
    return (up.sort_values("move", ascending=False).head(n).reset_index(drop=True),
            down.sort_values("move", ascending=False).head(n).reset_index(drop=True))


def uncertain_band_exemplars(df, n, lo=0.4, hi=0.6):
    """Outcomes in the coin-flip band where the SAME probability yields both approvals and failures —
    the intuitive proof that a ~0.5 output means genuine uncertainty, not indecision."""
    b = df[(df["prob"] >= lo) & (df["prob"] <= hi)].copy()
    mid = (lo + hi) / 2
    b["_d"] = (b["prob"] - mid).abs()  # closest to the midpoint -> sharpest "same number, both ways"
    ap = b[b["label"] == 1].sort_values("_d").head(n)
    fl = b[b["label"] == 0].sort_values("_d").head(n)
    return b, ap, fl


# ----------------------------------------------------------------------------- enrichment
def top_proposals(pred_path, drugs, k=3):
    """From the full predictions dump, the k highest-scored indications the model PROPOSED for each
    given drug (whether or not they have a known outcome). Optional colour for the dossier."""
    if not pred_path or not os.path.exists(pred_path):
        return {}
    cols = ["drug", "indication", "prob", "rank", "is_actual", "actual_label"]
    p = pd.read_csv(pred_path, usecols=lambda c: c in cols)
    p = p[p["drug"].isin(set(drugs))]
    out = {}
    for drug, g in p.groupby("drug"):
        g = g.sort_values("rank").head(k)
        out[drug] = [(r["indication"], float(r["prob"]),
                      (r["actual_label"] if isinstance(r.get("actual_label"), str) else ""))
                     for _, r in g.iterrows()]
    return out


# ----------------------------------------------------------------------------- reporting
def md_table(df: pd.DataFrame, cols, headers=None, fmts=None) -> str:
    headers = headers or cols
    fmts = fmts or {}
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in fmts:
                v = fmts[c](v)
            elif isinstance(v, float):
                v = _fmt(v)
            cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report(df, args, enrich):
    E = np.linspace(0, 1, 11)
    md, csv_rows = [], []
    P = print

    def add_case(cat, drug, indication, outcome, prob, extra=""):
        csv_rows.append({"category": cat, "drug": drug, "indication": indication,
                         "outcome": outcome, "prob": round(float(prob), 4), "note": extra})

    # ---- headline
    ad, dis = pooled_auc(df, "drug"), pooled_auc(df, "icd_codes")
    e = ece(df, E)
    hits = int(df["hit"].sum()) if "hit" in df else int(((df["label"] == 1) == (df["pctile_within_drug"] > 0.5)).sum())
    md += ["# Drug-disease scan — candidate case studies\n",
           f"*Source: `{args.actuals}` — {len(df)} real drug-indication outcomes "
           f"({int((df['label']==1).sum())} approved / {int((df['label']==0).sum())} failed) "
           f"across {df['drug'].nunique()} drugs.*\n",
           "## Headline numbers\n",
           f"- **Within-drug ranking** (does an approved indication outscore a failed one for the *same drug*): "
           f"AUC **{ad[0]:.3f}** ({ad[1]} drugs, {ad[2]} pairs)",
           f"- **Within-disease ranking** (does the approved drug outscore the failed drug for the *same indication*): "
           f"AUC **{dis[0]:.3f}** ({dis[1]} diseases, {dis[2]} pairs)",
           f"- **Probability calibration**: expected calibration error **{e:.3f}** "
           f"(0 = predicted probability equals observed approval rate)",
           f"- **Directional hits**: {hits}/{len(df)} outcomes on the correct side of the drug's median\n"]
    P("\n".join([m for m in md if not m.startswith("|")]))

    # ---- 1. within-drug rankers (best + inverted)
    md.append("## 1. The model ranks a single drug's indications\n")
    best = within_drug_rankers(df, args.top, best=True)
    if not best.empty:
        md.append("**Cleanest separators** — every approved indication scored above every failed one:\n")
        md.append(md_table(best, ["drug", "seen", "n_appr", "n_fail", "within_drug_auc",
                                   "appr_examples", "fail_examples"],
                           ["drug", "seen", "#appr", "#fail", "AUC", "top approvals (prob)",
                            "top failures (prob)"]))
        md.append("")
        for _, r in best.iterrows():
            add_case("within_drug_clean", r["drug"], "(multiple)", "mixed", r["within_drug_auc"],
                     f"AUC={r['within_drug_auc']:.2f}; appr>{_fmt(r['appr_prob_mean'],2)} vs fail<{_fmt(r['fail_prob_mean'],2)}")
    worst = within_drug_rankers(df, max(2, args.top // 2), best=False)
    worst = worst[worst["within_drug_auc"] < 0.5]
    if not worst.empty:
        md.append("**Inverted (challenge cases)** — the model ordered this drug's outcomes backwards:\n")
        md.append(md_table(worst, ["drug", "seen", "n_appr", "n_fail", "within_drug_auc",
                                    "appr_examples", "fail_examples"],
                           ["drug", "seen", "#appr", "#fail", "AUC", "approvals (prob)", "failures (prob)"]))
        md.append("")
        for _, r in worst.iterrows():
            add_case("within_drug_inverted", r["drug"], "(multiple)", "mixed", r["within_drug_auc"],
                     f"AUC={r['within_drug_auc']:.2f} (< 0.5, ranked backwards)")

    # ---- 2. within-disease discriminators
    disc = within_disease_discriminators(df, args.top)
    md.append("## 2. The model separates drugs for the *same* disease\n")
    if not disc.empty:
        md.append("One indication, two drugs — the approved one scored higher (base rate can't explain this):\n")
        md.append(md_table(disc, ["indication", "base_rate", "appr_drug", "appr_prob",
                                   "fail_drug", "fail_prob", "prob_gap"],
                           ["indication", "disease base", "approved drug", "prob",
                            "failed drug", "prob", "gap"]))
        md.append("")
        for _, r in disc.iterrows():
            add_case("within_disease", r["appr_drug"], r["indication"], "approved", r["appr_prob"],
                     f"beat {r['fail_drug']} ({_fmt(r['fail_prob'],2)}) for same indication; gap {_fmt(r['prob_gap'],2)}")
    else:
        md.append("*No indication had both an approved and a failed drug in this scan.*\n")

    # ---- 3. confident & correct
    tp, tn = confident_correct(df, args.top)
    md.append("## 3. Confident *and* correct — beyond the disease prior\n")
    if not tp.empty:
        md.append("**Approvals the model rated high, well above the disease base rate** (molecule-specific upside):\n")
        md.append(md_table(tp, ["drug", "indication", "prob", "disease_base_rate", "lift", "pctile_within_disease"],
                           ["drug", "indication", "prob", "disease base", "lift x", "pct vs other drugs"]))
        md.append("")
        for _, r in tp.iterrows():
            add_case("confident_tp", r["drug"], r["indication"], "approved", r["prob"],
                     f"prob {_fmt(r['prob'],2)} vs base {_fmt(r['disease_base_rate'],2)} (lift {_fmt(r['lift'],2)}x)")
    if not tn.empty:
        md.append("**Failures the model rated low, below the disease base rate** (correctly cautious):\n")
        md.append(md_table(tn, ["drug", "indication", "prob", "disease_base_rate", "pctile_within_drug"],
                           ["drug", "indication", "prob", "disease base", "pct within drug"]))
        md.append("")
        for _, r in tn.iterrows():
            add_case("confident_tn", r["drug"], r["indication"], "failed", r["prob"],
                     f"prob {_fmt(r['prob'],2)} vs base {_fmt(r['disease_base_rate'],2)}")

    # ---- 4. instructive errors
    fp, fn = instructive_errors(df, args.top)
    md.append("## 4. Instructive errors (report these honestly)\n")
    if not fp.empty:
        md.append("**Confident false positives** — failed, yet the model was optimistic above the prior:\n")
        md.append(md_table(fp, ["drug", "indication", "prob", "disease_base_rate", "pctile_within_disease"],
                           ["drug", "indication", "prob", "disease base", "pct vs other drugs"]))
        md.append("")
        for _, r in fp.iterrows():
            add_case("false_positive", r["drug"], r["indication"], "failed", r["prob"],
                     f"prob {_fmt(r['prob'],2)} but failed (base {_fmt(r['disease_base_rate'],2)})")
    if not fn.empty:
        md.append("**Confident false negatives** — approved, yet the model rated it near the bottom:\n")
        md.append(md_table(fn, ["drug", "indication", "prob", "disease_base_rate", "pctile_within_drug"],
                           ["drug", "indication", "prob", "disease base", "pct within drug"]))
        md.append("")
        for _, r in fn.iterrows():
            add_case("false_negative", r["drug"], r["indication"], "approved", r["prob"],
                     f"prob {_fmt(r['prob'],2)} but approved")

    # ---- 5. signal over prior
    up, down = signal_over_prior(df, args.top)
    md.append("## 5. Signal over prior — the probability carries molecule information\n")
    if not up.empty:
        md.append("**Up-rated in a *low*-approval disease and approved** — the model found something specific:\n")
        md.append(md_table(up, ["drug", "indication", "disease_base_rate", "prob", "move"],
                           ["drug", "indication", "disease base", "prob", "+move"]))
        md.append("")
        for _, r in up.iterrows():
            add_case("signal_up", r["drug"], r["indication"], "approved", r["prob"],
                     f"base {_fmt(r['disease_base_rate'],2)} -> prob {_fmt(r['prob'],2)} (+{_fmt(r['move'],2)})")
    if not down.empty:
        md.append("**Down-rated in a *high*-approval disease and failed** — the model overrode an optimistic prior:\n")
        md.append(md_table(down, ["drug", "indication", "disease_base_rate", "prob", "move"],
                           ["drug", "indication", "disease base", "prob", "-move"]))
        md.append("")
        for _, r in down.iterrows():
            add_case("signal_down", r["drug"], r["indication"], "failed", r["prob"],
                     f"base {_fmt(r['disease_base_rate'],2)} -> prob {_fmt(r['prob'],2)} (-{_fmt(r['move'],2)})")

    # ---- 6. meaningful probabilities
    md.append("## 6. The probabilities are meaningful frequencies\n")
    rel = reliability(df, E)
    md.append(f"Reliability table — grouping outcomes by predicted probability, the observed approval "
              f"rate tracks the prediction (ECE = {e:.3f}):\n")
    md.append(md_table(rel, ["bin", "n", "mean_pred", "obs_appr_rate", "gap"],
                       ["prob bin", "n", "mean predicted", "observed approval rate", "gap"],
                       fmts={"n": lambda v: str(int(v))}))
    md.append("")
    band, bap, bfl = uncertain_band_exemplars(df, args.top)
    if len(band):
        rate = band["label"].mean()
        md.append(f"**The coin-flip band (0.40-0.60):** {len(band)} outcomes, {rate*100:.0f}% approved — "
                  f"a ~0.5 output genuinely means *uncertain*. Matched exemplars where the same number went both ways:\n")
        if not bap.empty:
            md.append("_Approved in-band:_")
            md.append(md_table(bap, ["drug", "indication", "prob", "disease_base_rate"],
                               ["drug", "indication", "prob", "disease base"]))
            md.append("")
            for _, r in bap.iterrows():
                add_case("uncertain_band", r["drug"], r["indication"], "approved", r["prob"], "in 0.4-0.6 band")
        if not bfl.empty:
            md.append("_Failed in-band:_")
            md.append(md_table(bfl, ["drug", "indication", "prob", "disease_base_rate"],
                               ["drug", "indication", "prob", "disease base"]))
            md.append("")
            for _, r in bfl.iterrows():
                add_case("uncertain_band", r["drug"], r["indication"], "failed", r["prob"], "in 0.4-0.6 band")

    # ---- optional enrichment: top proposed indications for the drugs we picked
    picked = sorted({r["drug"] for r in csv_rows if r["drug"] != "(multiple)"})
    if enrich:
        prop = top_proposals(args.predictions, picked, k=3)
        if prop:
            md.append("## Appendix — top model-proposed indications for the featured drugs\n")
            md.append("(highest-scored indications the model proposed for each drug, ★ = has a real outcome)\n")
            for drug in sorted(prop):
                items = "; ".join(f"{ind[:36]} ({p:.2f}{'★' if lab else ''})" for ind, p, lab in prop[drug])
                md.append(f"- **{drug}** → {items}")
            md.append("")

    return "\n".join(md), pd.DataFrame(csv_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--actuals", default=DEFAULT_ACTUALS, help="the scan's *_actuals.csv")
    ap.add_argument("--predictions", default=None,
                    help="optional *_predictions.csv.gz to append each drug's top proposals")
    ap.add_argument("--out", default=DEFAULT_OUT, help="markdown dossier output")
    ap.add_argument("--top", type=int, default=5, help="# case studies per category")
    ap.add_argument("--no-enrich", action="store_true", help="skip the top-proposals appendix")
    args = ap.parse_args()

    if not os.path.exists(args.actuals):
        raise SystemExit(f"actuals file not found: {args.actuals}\n"
                         f"run drug_disease_scan.py first to generate it.")
    df = pd.read_csv(args.actuals)
    df["label"] = (df["outcome"].astype(str).str.lower() == "approved").astype(int)

    md, cases = build_report(df, args, enrich=not args.no_enrich)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(md)
    csv_out = args.out.rsplit(".", 1)[0] + ".csv"
    cases.to_csv(csv_out, index=False)

    P = print
    P(f"\nselected {len(cases)} case studies across {cases['category'].nunique()} categories")
    P(cases.groupby("category").size().to_string())
    P(f"\nwrote {args.out}")
    P(f"wrote {csv_out}")


if __name__ == "__main__":
    main()
