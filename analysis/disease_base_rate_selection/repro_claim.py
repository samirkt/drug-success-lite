#!/usr/bin/env python3
"""Claim check: do the repro models beat the historical 3-character-ICD-set approval rate at choosing an indication?

For the full and molecule+disease models (repro recipe, `repro/src`), on the temporal test (train+validation <= 2019 ->
2,637 test programs >= 2020) and in drug-grouped CV, report
  * top-1 hit rate and pooled within-drug AUROC (212 eligible temporal drugs; 711 in CV);
  * the paired improvement over the historical base rate (pseudocount M = 0, 1, 5, 10) with drug-cluster 95% CIs;
  * variability across TRAINING SEEDS: both models are refit in memory with seeds 0-9 (PCA/SVD and XGBoost seeds; the
    validation carve is the released one). Nothing is written to repro/; seed 0 reproduces the released models.
    In CV, variability across the 10 CV repeats (different fold assignments) is reported instead;
  * the same after removing DUPLICATE drug-ICD combinations: temporal test programs whose (drug, exact ICD set) also
    occurs in train+validation are dropped (models and base rate unchanged). Drug-grouped CV has none by construction (asserted);
  * previously SEEN vs UNSEEN drugs (drug ID in train+validation or not). Candidates are restricted to the group and drugs
    kept if still mixed-outcome. Purely-unseen-molecule results are in unseen.py / results_unseen.csv.

Base rate = smoothed approval rate of training programs with the same sorted set of 3-character ICD categories; no match
-> training mean. Ties: top-1 hit = mean label among tied top candidates; within-drug AUROC counts ties as 1/2.

    PYTHONDONTWRITEBYTECODE=1 uv run python analysis/disease_base_rate_selection/repro_claim.py     # a few minutes
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "repro" / "src"))
from common import cluster_bootstrap  # noqa: E402
import run as R  # noqa: E402  (base_rate, add_base_rates, cat_key; same directory)

M_LEVELS = [0, 1, 5, 10]
SEEDS = list(range(10))
MODELS = {"full": ("molecule", "disease", "target", "pathway", "admet"), "md": ("molecule", "disease")}
SEL = ["full", "md"] + [f"br_M{m}" for m in M_LEVELS]
OUT = HERE


def flat(cell) -> list:
    out = []

    def rec(x):
        if isinstance(x, (list, tuple, np.ndarray)):
            for y in x:
                rec(y)
        elif x is not None and str(x).strip():
            out.append(str(x).strip().upper())
    rec(cell)
    return out


def cat_key(cell) -> str:
    return ";".join(sorted({c[:3] for c in flat(cell)}))


def exact_key(cell) -> str:
    return ";".join(sorted(set(flat(cell))))


# ── per-drug statistics and bootstrap ────────────────────────────────────────
def drug_stats(df: pd.DataFrame, cols) -> pd.DataFrame:
    rows = []
    for drug, g in df.groupby("drug"):
        y = g["label"].to_numpy()
        pos = y == 1
        if pos.all() or not pos.any():
            continue
        row = {"drug": drug, "pairs": int(pos.sum() * (~pos).sum()), "random": float(y.mean())}
        for c in cols:
            s = g[c].to_numpy()
            d = s[pos][:, None] - s[~pos][None, :]
            row[f"hit:{c}"] = float(y[s == s.max()].mean())
            row[f"cc:{c}"] = float((d > 0).sum() + 0.5 * (d == 0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def stat_fn(st: pd.DataFrame) -> dict:
    out = {}
    pairs = st["pairs"].sum()
    for c in SEL:
        out[f"top1|{c}"] = float(st[f"hit:{c}"].mean())
        out[f"auc|{c}"] = float(st[f"cc:{c}"].sum() / pairs)
    out["top1|random"] = float(st["random"].mean())
    for ref in ("full", "md"):
        for b in [f"br_M{m}" for m in M_LEVELS] + (["md"] if ref == "full" else []):
            out[f"d_top1|{ref}|{b}"] = out[f"top1|{ref}"] - out[f"top1|{b}"]
            out[f"d_auc|{ref}|{b}"] = out[f"auc|{ref}"] - out[f"auc|{b}"]
    return out


def summarise(df: pd.DataFrame, **tags) -> list[dict]:
    st = drug_stats(df, SEL)
    pt, ci = stat_fn(st), cluster_bootstrap(st, stat_fn)
    rows = []
    for k, v in pt.items():
        metric, *rest = k.split("|")
        rows.append({**tags, "metric": metric, "selector": "|".join(rest), "estimate": v,
                     "lo": ci.get(k, (np.nan, np.nan))[0], "hi": ci.get(k, (np.nan, np.nan))[1],
                     "n_drugs": len(st), "n_rows": int(st.shape[0] and df[df.drug.isin(st.drug)].shape[0])})
    return rows


# ── temporal data and refits ─────────────────────────────────────────────────
def load_temporal() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = REPO / "repro" / "data"
    cols = ["candidate_id", "label", "icd_codes"]
    train = pd.concat([pd.read_parquet(d / f"{s}.parquet", columns=cols) for s in ("train", "validation")], ignore_index=True)
    test = pd.read_parquet(d / "test.parquet", columns=cols)
    for df in (train, test):
        df["drug"] = df["candidate_id"].str.split("__").str[0]
        df["cat"] = df["icd_codes"].map(cat_key)
        df["exact"] = df["icd_codes"].map(exact_key)
        df["label"] = df["label"].astype(int)
    return train, test


def refit_scores(seed: int) -> dict:
    from config import TEST_PATH, TRAIN_PATH, VALIDATION_PATH
    from data import load_split
    from train import fit_model
    tr, va, te = load_split(TRAIN_PATH), load_split(VALIDATION_PATH), load_split(TEST_PATH)
    out = {}
    for name, feats in MODELS.items():
        pipe, clf = fit_model(tr, va, feats, seed=seed)
        out[name] = clf.predict_proba(pipe.transform(te))[:, 1]
    return out


def temporal(rows: list, seed_scores: dict) -> pd.DataFrame:
    train, test = load_temporal()
    test = R.add_base_rates(test.assign(), train)           # br_M{m} columns
    seen_drug = test["drug"].isin(set(train["drug"]))
    dup = test.set_index(["drug", "exact"]).index.isin(set(zip(train["drug"], train["exact"])))
    print(f"temporal: {len(test)} test rows; {(~seen_drug).sum()} rows of unseen drugs ({test.drug[~seen_drug].nunique()} drugs); "
          f"{dup.sum()} rows duplicate a train (drug, exact ICD set) ({dup.mean():.1%})")
    variants = {"all": np.ones(len(test), bool), "dedup": ~dup, "drug_seen": seen_drug.to_numpy(),
                "drug_unseen": ~seen_drug.to_numpy(), "drug_seen_dedup": seen_drug.to_numpy() & ~dup}
    for seed, sc in seed_scores.items():
        t = test.assign(**sc)
        for name, mask in variants.items():
            rows += summarise(t[mask], setting="temporal", variant=name, seed=seed)
    return test


# ── cross-validation (drug-grouped, repro recipe; existing out-of-fold scores) ─
def cv(rows: list) -> None:
    oof = pd.read_parquet(R.OOF).rename(columns={"full_unseen": "full", "md_unseen": "md"})
    oof["label"] = oof["label"].astype(int)
    oof["cat"] = oof["key"].str.split(";").map(cat_key)
    oof["exact"] = oof["key"].str.split(";").map(lambda k: ";".join(sorted({c.strip().upper() for c in k})))
    per_repeat = []
    for r, d in oof.groupby("repeat"):
        parts = []
        for k, te in d.groupby("fold_unseen"):
            tr = d[d["fold_unseen"] != k]
            assert not set(tr["drug"]) & set(te["drug"]), "drug leaked across folds"
            # no (drug, exact ICD) duplicates across train/test either, since a drug's rows share a fold
            assert not (set(zip(tr["drug"], tr["exact"])) & set(zip(te["drug"], te["exact"])))
            parts.append(R.add_base_rates(te, tr))
        sc = pd.concat(parts)
        sc = sc[sc["mixed"] == 1]
        rows += summarise(sc, setting="cv", variant="all", seed=int(r))
        per_repeat.append(drug_stats(sc, SEL))
    avg = pd.concat(per_repeat).groupby("drug", as_index=False).mean()
    st = avg
    pt, ci = stat_fn(st), cluster_bootstrap(st, stat_fn)
    for k, v in pt.items():
        metric, *rest = k.split("|")
        rows.append({"setting": "cv", "variant": "all_repeats_averaged", "seed": -1, "metric": metric,
                     "selector": "|".join(rest), "estimate": v, "lo": ci.get(k, (np.nan, np.nan))[0],
                     "hi": ci.get(k, (np.nan, np.nan))[1], "n_drugs": len(st), "n_rows": np.nan})


def report(res: pd.DataFrame) -> pd.DataFrame:
    res.to_csv(OUT / "repro_claim_all.csv", index=False)
    agg = []
    s = res[(res.seed >= 0)]
    for (setting, variant, metric, selector), g in s.groupby(["setting", "variant", "metric", "selector"]):
        a = {"setting": setting, "variant": variant, "metric": metric, "selector": selector,
             "n_seeds": len(g), "mean": g.estimate.mean(), "sd": g.estimate.std(ddof=1), "min": g.estimate.min(),
             "max": g.estimate.max(), "n_drugs": int(g.n_drugs.median())}
        if metric.startswith("d_"):
            a["mean_ci_lo"], a["mean_ci_hi"] = g.lo.mean(), g.hi.mean()
            a["seeds_ci_gt0"], a["seeds_ci_lt0"] = int((g.lo > 0).sum()), int((g.hi < 0).sum())
        agg.append(a)
    agg = pd.DataFrame(agg)
    agg.to_csv(OUT / "repro_claim_summary.csv", index=False)
    return agg


def main() -> None:
    t0 = time.time()
    seed_scores = {}
    for sd in SEEDS:
        seed_scores[sd] = refit_scores(sd)
        print(f"seed {sd} refit ({time.time() - t0:.0f}s)", flush=True)
    # seed 0 must reproduce the released models
    for name, f in (("full", "full"), ("md", "molecule_disease")):
        rel = pd.read_parquet(REPO / "repro" / "results" / f"{f}_predictions.parquet")["y_proba"].to_numpy()
        print(f"seed-0 refit vs released {name}: max |diff| = {np.abs(seed_scores[0][name] - rel).max():.2e}")
    rows: list = []
    temporal(rows, seed_scores)
    cv(rows)
    res = pd.DataFrame(rows)
    agg = report(res)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 500)
    print(f"\nwrote repro_claim_all.csv and repro_claim_summary.csv ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
