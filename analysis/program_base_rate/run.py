#!/usr/bin/env python3
"""Program-level ranking vs a historical approval-rate baseline on the repro temporal test set.

Every test program (drug-disease pair, starts >= 2020) is scored by the released repro models
(repro/results/<model>_predictions.parquet) and by a historical base rate: the approval rate of training
programs (repro train + validation, starts <= 2019) with the same sorted set of 3-character ICD codes,
smoothed toward the training mean g as (approved + M*g) / (n + M); sets with no training match get g.
No test label enters the baseline.

Metrics per stratum (all / drug unseen in training / start <= 2021, the repro maturity cut):
AUROC, PR-AUC, Brier, calibration slope and intercept (logistic recalibration on the logit), decile ECE and
mean prediction. CIs and paired model-minus-baseline deltas use a 1,000-replicate drug-cluster bootstrap
(common.bootstrap_draws_rows); comparisons.csv adds a two-sided bootstrap p-value for every paired difference
(every model vs base rate M=0 and M=1, and full / molecule+disease vs every other selector).

    uv run python analysis/program_base_rate/run.py      # ~1 min
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import bootstrap_draws_rows, ci_from_draws, p_from_draws  # noqa: E402

REPRO = HERE.parent.parent / "repro"
MODELS = {"full model": "full", "molecule + disease": "molecule_disease", "molecule only": "molecule",
          "disease only": "disease"}
M_LEVELS = [0, 1, 5, 10]
REF = ["full model", "molecule + disease"]
SIG_M = [0, 1]  # base rates every model is tested against (and shown in the figure)
MATURITY_CUT_YEAR = 2021  # repro/src/config.py


def br(m) -> str:
    return f"base rate (M={m})"


def flat(cell) -> list:
    out = []

    def rec(x):
        if isinstance(x, (list, tuple, np.ndarray)):
            for y in x:
                rec(y)
        elif x is not None and str(x).strip():
            out.append(str(x))
    rec(cell)
    return out


def cat_key(cell) -> str:
    return ";".join(sorted({c.strip().upper()[:3] for c in flat(cell)}))


def load() -> pd.DataFrame:
    cols = ["candidate_id", "label", "icd_codes"]
    train = pd.concat([pd.read_parquet(REPRO / "data" / f"{s}.parquet", columns=cols) for s in ("train", "validation")])
    test = pd.read_parquet(REPRO / "data" / "test.parquet", columns=cols + ["earliest_start_date"])
    train["k"], test["k"] = train["icd_codes"].map(cat_key), test["icd_codes"].map(cat_key)
    g = train["label"].mean()
    agg = train.groupby("k")["label"].agg(["sum", "count"])
    matched = test["k"].map(agg["count"])
    for m in M_LEVELS:
        test[br(m)] = ((test["k"].map(agg["sum"]) + m * g) / (matched + m)).fillna(g)
    v = test[[br(m) for m in M_LEVELS]].to_numpy()
    assert ((v >= 0) & (v <= 1)).all()
    for name, f in MODELS.items():
        p = pd.read_parquet(REPRO / "results" / f"{f}_predictions.parquet")
        assert (p["candidate_id"].to_numpy() == test["candidate_id"].to_numpy()).all()
        assert (p["label"].to_numpy() == test["label"].to_numpy()).all()
        test[name] = p["y_proba"].to_numpy()
    test["drug"] = test["candidate_id"].str.split("__").str[0]
    train_drugs = set(train["candidate_id"].str.split("__").str[0])
    test["drug_seen"] = test["drug"].isin(train_drugs)
    test["mature"] = pd.to_datetime(test["earliest_start_date"]).dt.year <= MATURITY_CUT_YEAR
    print(f"train {len(train)} programs, mean {g:.3f}; test {len(test)} programs, {test['drug'].nunique()} drugs, "
          f"{(~test['k'].isin(agg.index)).mean():.1%} with no 3-char training match")
    return test


def calibration(y, p) -> dict:
    q = np.clip(p, 1e-6, 1 - 1e-6)
    lr = LogisticRegression(C=1e9).fit(np.log(q / (1 - q))[:, None], y)
    d = pd.DataFrame({"p": p, "y": y, "b": pd.qcut(p, 10, duplicates="drop")})
    d = d.groupby("b", observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return {"brier": brier_score_loss(y, p), "cal_slope": lr.coef_[0][0], "cal_intercept": lr.intercept_[0],
            "ece": float((abs(d["p"] - d["y"]) * d["n"]).sum() / len(p)), "mean_pred": float(p.mean())}


def summarise(df: pd.DataFrame, stratum: str) -> list:
    sels = list(MODELS) + [br(m) for m in M_LEVELS]
    y = df["label"].to_numpy()

    def fn(s):
        yy = s["label"].to_numpy()
        if yy.min() == yy.max():
            return {}
        out = {}
        for c in sels:
            out[f"auc|{c}"] = roc_auc_score(yy, s[c])
            out[f"pr|{c}"] = average_precision_score(yy, s[c])
        for r, c in pairs:
            out[f"dauc|{r}|{c}"] = out[f"auc|{r}"] - out[f"auc|{c}"]
            out[f"dpr|{r}|{c}"] = out[f"pr|{r}"] - out[f"pr|{c}"]
        return out

    # every model vs each base rate shown in the figure (M=0, M=1), plus full/md vs every other selector
    pairs = [(m, br(b)) for m in MODELS for b in SIG_M]
    pairs += [(r, c) for r in REF for c in sels if c != r and (r, c) not in pairs]
    draws = bootstrap_draws_rows(df, fn)
    pt, ci, pv = fn(df), ci_from_draws(draws), p_from_draws(draws)
    rows = []
    for c in sels:
        row = {"stratum": stratum, "selector": c, "n_programs": len(df), "n_approved": int(y.sum()),
               "n_drugs": df["drug"].nunique(), "observed_rate": y.mean(),
               "auroc": pt[f"auc|{c}"], "auroc_lo": ci[f"auc|{c}"][0], "auroc_hi": ci[f"auc|{c}"][1],
               "pr_auc": pt[f"pr|{c}"], "pr_auc_lo": ci[f"pr|{c}"][0], "pr_auc_hi": ci[f"pr|{c}"][1],
               **calibration(y, df[c].to_numpy())}
        for r, tag in zip(REF, ("full", "md")):
            if c != r:
                for met in ("auc", "pr"):
                    k = f"d{met}|{r}|{c}"
                    row[f"d{met}_{tag}_minus"], row[f"d{met}_{tag}_lo"], row[f"d{met}_{tag}_hi"] = pt[k], *ci[k]
        rows.append(row)
    comps = [{"stratum": stratum, "metric": met, "model": r, "reference": c,
              "estimate": pt[f"d{met}|{r}|{c}"], "lo": ci[f"d{met}|{r}|{c}"][0], "hi": ci[f"d{met}|{r}|{c}"][1],
              "p": pv[f"d{met}|{r}|{c}"], "n_drugs": df["drug"].nunique()}
             for r, c in pairs for met in ("auc", "pr")]
    return rows, comps


def main() -> None:
    df = load()
    rows, comps = [], []
    for stratum, sub in (("all", df), ("drug unseen in training", df[~df["drug_seen"]]),
                         ("drug seen in training", df[df["drug_seen"]]),
                         (f"start <= {MATURITY_CUT_YEAR}", df[df["mature"]])):
        r, c = summarise(sub, stratum)
        rows, comps = rows + r, comps + c
    res = pd.DataFrame(rows)
    comp = pd.DataFrame(comps)
    comp["metric"] = comp["metric"].map({"auc": "auroc", "pr": "pr_auc"})
    comp.to_csv(HERE / "comparisons.csv", index=False)
    full_auc = res.query("stratum == 'all' and selector == 'full model'")["auroc"].iloc[0]
    assert abs(full_auc - 0.771426831365356) < 1e-9, "must reproduce repro/results/ablation_summary.csv"
    res.to_csv(HERE / "results.csv", index=False)

    pd.set_option("display.width", 250)
    cols = ["stratum", "selector", "n_programs", "n_approved", "auroc", "auroc_lo", "auroc_hi", "pr_auc",
            "dauc_full_minus", "dauc_full_lo", "dauc_full_hi", "brier", "cal_slope", "ece", "mean_pred",
            "observed_rate"]
    print(res[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    c = comp[comp["reference"].isin([br(b) for b in SIG_M]) & (comp["metric"] == "auroc")]
    print("\n" + c.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))


if __name__ == "__main__":
    main()
