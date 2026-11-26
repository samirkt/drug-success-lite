#!/usr/bin/env python3
"""Overall ROC-AUC / PR-AUC of the full model vs molecule+disease in cross-validation.

    uv run python analysis/cv_full_vs_md/run.py

Read-only over `analysis/unseen_drug_cv/oof_full.parquet`: out-of-fold scores for the repro training
recipe (`repro/src`, served XGBoost + PCA/SVD-50 per group) on all 14,134 rows, 10 repeats of 5-fold CV.
Nothing is trained here and nothing under repro/ is touched.

Designs (both in the OOF file; OOF column suffixes `_unseen` / `_seen` are legacy names):
  unseen_drug_grouped : drug-grouped folds, so every held-out row's drug is unseen in training.
  random_row          : ordinary random row-level folds. A natural mix: ~12% of held-out rows have a drug with no row
                        in training, the rest do. Includes the (drug, ICD set) twin-row leakage described in
                        analysis/architecture_gap/README.md, so read it as an upper bound.
Disease prior: smoothed training-fold approval rate of the identical ICD set (pseudocount 10, unseen_drug_cv's
prior_score). The OOF file carries it for the unseen-drug design only; add_seen_prior() refits it on the random-row
folds (labels only, no model training) after checking the same code reproduces the stored unseen-drug prior exactly.
Subsets: all rows, and mature rows (start year <= MATURITY_CUT_YEAR), where the base rate is not a
censoring artifact.

CIs: drug-cluster bootstrap (resample drugs with replacement), one resample serves every model so the
full - molecule+disease deltas are paired. ROC/PR are computed with integer row weights (the drug's
bootstrap count) over a single score sort, which matches sklearn exactly (asserted), including tied scores.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
OOF = HERE.parent / "unseen_drug_cv" / "oof_full.parquet"
sys.path.insert(0, str(HERE.parent))
from common import LEVEL, N_BOOT  # noqa: E402

MATURITY_CUT_YEAR = 2021
DESIGN_NAME = {"unseen": "unseen_drug_grouped", "seen": "random_row"}
MODELS = {"unseen": ["md_unseen", "full_unseen", "dis_unseen", "prior_unseen"],
          "seen": ["md_seen", "full_seen", "prior_seen"]}
PAIRS = [("full", "md"), ("full", "prior"), ("md", "prior")]   # paired comparisons tested in pooled()
BASE_PRIOR = 10   # pseudocount of unseen_drug_cv's disease prior (prior_score)
NAMES = {"md": "molecule+disease", "full": "full", "dis": "disease only", "prior": "disease prior"}


def prep(y: np.ndarray, s: np.ndarray):
    """Sort by descending score; return (order, sorted labels, start index of each tied-score group)."""
    order = np.argsort(-s, kind="stable")
    ss = s[order]
    starts = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])
    return order, y[order], starts


def roc_pr_weighted(ys: np.ndarray, starts: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Tie-aware ROC-AUC and average precision (sklearn definitions) with row weights `w`.
    `ys`/`w` are in descending-score order; tied scores form one threshold (ROC counts ties as 1/2)."""
    pos = np.add.reduceat(w * ys, starts)
    neg = np.add.reduceat(w * (1 - ys), starts)
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    P, N = tp[-1], fp[-1]
    roc = float((pos * (N - fp + 0.5 * neg)).sum() / (P * N))
    # groups with zero bootstrap weight have tp+fp = 0 but pos = 0, so they contribute nothing
    ap = float((pos * tp / np.maximum(tp + fp, 1e-12)).sum() / P)
    return roc, ap


def evaluate(df: pd.DataFrame, cols: list[str], rng: np.random.Generator) -> list[dict]:
    y = df["label"].to_numpy(dtype=float)
    drug_codes, drugs = pd.factorize(df["drug"])
    n_drugs = len(drugs)
    pre = {c: prep(y, df[c].to_numpy()) for c in cols}

    # point estimates, checked against sklearn
    pt = {}
    for c in cols:
        order, ys, starts = pre[c]
        pt[c] = roc_pr_weighted(ys, starts, np.ones(len(ys)))
        assert abs(pt[c][0] - roc_auc_score(y, df[c])) < 1e-9, "ROC mismatch vs sklearn"
        assert abs(pt[c][1] - average_precision_score(y, df[c])) < 1e-9, "AP mismatch vs sklearn"

    boot = {c: np.empty((N_BOOT, 2)) for c in cols}
    for b in range(N_BOOT):
        counts = np.bincount(rng.integers(0, n_drugs, n_drugs), minlength=n_drugs)
        w_rows = counts[drug_codes].astype(float)
        for c in cols:
            order, ys, starts = pre[c]
            boot[c][b] = roc_pr_weighted(ys, starts, w_rows[order])

    q = [(1 - LEVEL) / 2 * 100, (1 + LEVEL) / 2 * 100]
    rows = []
    for c in cols:
        for k, metric in enumerate(("roc_auc", "pr_auc")):
            lo, hi = np.percentile(boot[c][:, k], q)
            rows.append({"model": c, "metric": metric, "estimate": pt[c][k], "lo": lo, "hi": hi,
                         "delta_full_minus_md": np.nan, "delta_lo": np.nan, "delta_hi": np.nan})
    # paired deltas: full - molecule+disease
    suffix = cols[0].split("_")[1]
    full, md = f"full_{suffix}", f"md_{suffix}"
    for r in rows:
        if r["model"] == full:
            k = 0 if r["metric"] == "roc_auc" else 1
            d = boot[full][:, k] - boot[md][:, k]
            lo, hi = np.percentile(d, q)
            r["delta_full_minus_md"] = pt[full][k] - pt[md][k]
            r["delta_lo"], r["delta_hi"] = lo, hi
    return rows


def pooled(oof: pd.DataFrame, design: str, subset: str) -> list[dict]:
    """One estimate over all repeats: metric per repeat, averaged. One drug resample per bootstrap draw is
    shared by every model and every repeat, so the CI on full - molecule+disease is paired."""
    cols = MODELS[design]
    d = oof if subset == "all" else oof[oof.start_year <= MATURITY_CUT_YEAR]
    codes_all, drugs = pd.factorize(d["drug"])
    d = d.assign(code=codes_all)
    reps = []
    for r, g in d.groupby("repeat"):
        y = g["label"].to_numpy(dtype=float)
        reps.append((g["code"].to_numpy(), {c: prep(y, g[c].to_numpy()) for c in cols}))
    n_drugs = len(drugs)
    rng = np.random.default_rng(12345)

    def run(counts):
        out = {c: np.zeros(2) for c in cols}
        for code, pre in reps:
            w_rows = counts[code].astype(float)
            for c in cols:
                order, ys, starts = pre[c]
                out[c] += roc_pr_weighted(ys, starts, w_rows[order])
        return {c: v / len(reps) for c, v in out.items()}

    pt = run(np.ones(n_drugs))
    boot = {c: np.empty((N_BOOT, 2)) for c in cols}
    for b in range(N_BOOT):
        res = run(np.bincount(rng.integers(0, n_drugs, n_drugs), minlength=n_drugs))
        for c in cols:
            boot[c][b] = res[c]
    q = [(1 - LEVEL) / 2 * 100, (1 + LEVEL) / 2 * 100]
    suffix = cols[0].split("_")[1]
    md, full = f"md_{suffix}", f"full_{suffix}"
    rows = []
    for c in cols:
        for k, metric in enumerate(("roc_auc", "pr_auc")):
            lo, hi = np.percentile(boot[c][:, k], q)
            row = {"design": DESIGN_NAME[design], "subset": subset, "model": c, "metric": metric, "estimate": pt[c][k],
                   "lo": lo, "hi": hi, "n_rows_per_repeat": len(d) // len(reps), "n_repeats": len(reps)}
            if c == full:
                dl = boot[full][:, k] - boot[md][:, k]
                dlo, dhi = np.percentile(dl, q)
                row.update({"delta_full_minus_md": pt[full][k] - pt[md][k], "delta_lo": dlo, "delta_hi": dhi,
                            "delta_excludes_0": bool(dlo > 0 or dhi < 0),
                            "p_boot_two_sided": float(min(1.0, 2 * min((dl <= 0).mean(), (dl >= 0).mean())))})
            rows.append(row)
    comps = []
    for a, b in PAIRS:
        ca, cb = f"{a}_{suffix}", f"{b}_{suffix}"
        if ca not in cols or cb not in cols:
            continue
        for k, metric in enumerate(("roc_auc", "pr_auc")):
            dl = boot[ca][:, k] - boot[cb][:, k]
            dlo, dhi = np.percentile(dl, q)
            comps.append({"design": DESIGN_NAME[design], "subset": subset, "metric": metric, "model": a,
                          "reference": b, "estimate": pt[ca][k] - pt[cb][k], "lo": dlo, "hi": dhi,
                          "p_boot_two_sided": float(min(1.0, 2 * min((dl <= 0).mean(), (dl >= 0).mean())))})
    return rows, comps


def fold_prior(oof: pd.DataFrame, fold_col: str) -> pd.Series:
    """Disease prior refit per (repeat, fold): training rows = the repeat's other folds."""
    out = pd.Series(np.nan, index=oof.index)
    for (r, k), te in oof.groupby(["repeat", fold_col]):
        tr = oof[(oof["repeat"] == r) & (oof[fold_col] != k)]
        g = float(tr["label"].mean())
        agg = tr.groupby("key")["label"].agg(["sum", "count"])
        rate = (agg["sum"] + BASE_PRIOR * g) / (agg["count"] + BASE_PRIOR)
        out[te.index] = te["key"].map(rate).fillna(g).to_numpy()
    assert out.notna().all()
    return out


def add_seen_prior(oof: pd.DataFrame) -> pd.DataFrame:
    err = float((fold_prior(oof, "fold_unseen") - oof["prior_unseen"]).abs().max())
    assert err < 1e-12, f"prior recipe does not reproduce the stored unseen-drug prior ({err})"
    return oof.assign(prior_seen=fold_prior(oof, "fold_seen"))


def main() -> None:
    oof = add_seen_prior(pd.read_parquet(OOF))
    print(f"OOF rows {len(oof)}, repeats {oof.repeat.nunique()}, drugs {oof.drug.nunique()}")
    out = []
    for design, cols in MODELS.items():
        for subset in ("all", "mature"):
            for r in sorted(oof.repeat.unique()):
                d = oof[oof.repeat == r]
                if subset == "mature":
                    d = d[d.start_year <= MATURITY_CUT_YEAR]
                rng = np.random.default_rng(1000 * r + 7)
                for row in evaluate(d, cols, rng):
                    out.append({"design": DESIGN_NAME[design], "subset": subset, "repeat": r, "n": len(d),
                                "base_rate": d.label.mean(), **row})
            print(f"done {design}/{subset}", flush=True)
    res = pd.DataFrame(out)
    res["model_name"] = res.model.str.split("_").str[0].map(NAMES)
    res.to_csv(HERE / "results.csv", index=False)

    # summary across repeats: median estimate and range, and how often the paired-delta CI excludes 0
    rows = []
    for (design, subset, model, metric), g in res.groupby(["design", "subset", "model", "metric"]):
        row = {"design": design, "subset": subset, "model": model, "metric": metric,
               "median": g.estimate.median(), "min": g.estimate.min(), "max": g.estimate.max(),
               "median_ci_lo": g.lo.median(), "median_ci_hi": g.hi.median(), "n": int(g.n.iloc[0]),
               "base_rate": g.base_rate.iloc[0]}
        if g.delta_full_minus_md.notna().any():
            row.update({"delta_median": g.delta_full_minus_md.median(),
                        "delta_ci_lo_median": g.delta_lo.median(), "delta_ci_hi_median": g.delta_hi.median(),
                        "delta_pos_k": int((g.delta_lo > 0).sum()), "delta_neg_k": int((g.delta_hi < 0).sum()),
                        "n_repeats": len(g)})
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(HERE / "summary.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(summ.round(4).to_string(index=False))
    print(f"\nwrote {HERE/'results.csv'} and {HERE/'summary.csv'}")

    pr, cm = [], []
    for design in MODELS:
        for subset in ("all", "mature"):
            r, c = pooled(oof, design, subset)
            pr, cm = pr + r, cm + c
            print(f"pooled {design}/{subset} done", flush=True)
    pdf = pd.DataFrame(pr)
    pdf.to_csv(HERE / "pooled.csv", index=False)
    cdf = pd.DataFrame(cm)
    cdf.to_csv(HERE / "pooled_comparisons.csv", index=False)
    print(cdf.round(4).to_string(index=False))
    show = pdf[pdf.model.str.startswith(("md", "full"))][["design", "subset", "model", "metric", "estimate", "lo", "hi",
                                                          "delta_full_minus_md", "delta_lo", "delta_hi", "delta_excludes_0", "p_boot_two_sided"]]
    print(show.round(4).to_string(index=False))
    print(f"wrote {HERE/'pooled.csv'}")


if __name__ == "__main__":
    main()
