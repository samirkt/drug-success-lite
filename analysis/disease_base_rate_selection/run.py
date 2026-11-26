#!/usr/bin/env python3
"""Top-1 disease selection: models vs a 3-character ICD-set historical base rate.

Base rate for a held-out row = approval rate of the TRAINING rows whose set of 3-character ICD categories is exactly
the same (sorted, deduplicated `code[:3]`), smoothed toward the training mean g with pseudocount M:

    rate = (approved + M * g) / (n + M)            # M = 0 -> raw rate; no training match -> g

Two settings:
  * temporal - train rows (starts <= 2019) -> 2,637 test rows (>= 2020); models = runs/abl_mdtpa, runs/abl_md.
  * cv       - analysis/unseen_drug_cv/oof_full.parquet (10 repeats x 5 drug-grouped folds); base rate refit on the
               other folds of the same repeat; models = full_unseen, md_unseen.
Eligible drugs have >=1 approved and >=1 failed candidate. Top-1 hit = mean label among the candidates tied at the
max score (base rates tie often). CV per-drug hits are averaged across repeats. CIs: drug-cluster bootstrap.

    uv run python analysis/disease_base_rate_selection/run.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import DATASET, cluster_bootstrap, eligible, load_preds  # noqa: E402

# ── config ───────────────────────────────────────────────────────────────────
M_LEVELS = [0, 1, 5, 10]                       # base-rate pseudocounts reported
MODELS = {"full model": "full", "molecule + disease": "md"}
TEMPORAL_RUNS = {"full": "abl_mdtpa", "md": "abl_md"}
CV_COLS = {"full": "full_unseen", "md": "md_unseen"}
OOF = HERE.parent / "unseen_drug_cv" / "oof_full.parquet"
SELSIM = HERE.parent / "selection_simulation" / "results.csv"


def br(m) -> str:
    return f"br_M{m:g}"


SELECTORS = {**MODELS, **{f"base rate (M={m:g})": br(m) for m in M_LEVELS}}
COLS = list(SELECTORS.values())


# ── base rate ────────────────────────────────────────────────────────────────
def cat_key(codes) -> str:
    return ";".join(sorted({str(c).strip().upper()[:3] for c in codes if str(c).strip()}))


def base_rate(train_keys: pd.Series, train_labels: pd.Series, test_keys: pd.Series, m: float):
    """Smoothed training approval rate per exact 3-char key; unseen key -> training mean. Returns (scores, n_match)."""
    g = float(train_labels.mean())
    agg = pd.DataFrame({"k": train_keys.to_numpy(), "y": train_labels.to_numpy()}).groupby("k")["y"].agg(["sum", "count"])
    n = agg["count"].reindex(test_keys).fillna(0).to_numpy()
    s = agg["sum"].reindex(test_keys).fillna(0).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = (s + m * g) / (n + m)
    rate = np.where(n > 0, rate, g)
    assert np.isfinite(rate).all() and (rate >= 0).all() and (rate <= 1).all()
    assert np.allclose(rate[n == 0], g)
    return rate, n.astype(int), g


def add_base_rates(df: pd.DataFrame, train: pd.DataFrame, levels=M_LEVELS) -> pd.DataFrame:
    out = df.copy()
    for m in levels:
        out[br(m)], out["n_match"], out["g"] = base_rate(train["cat"], train["label"], out["cat"], m)
    return out


# ── selection ────────────────────────────────────────────────────────────────
def per_drug_hits(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Tie-averaged top-1 hit per eligible drug + analytic random hit."""
    rows = []
    for drug, g in df.groupby("drug"):
        y = g["label"].to_numpy()
        if y.min() == y.max():
            continue
        row = {"drug": drug, "random": float(y.mean())}
        for c in cols:
            s = g[c].to_numpy()
            row[c] = float(y[s == s.max()].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(stats: pd.DataFrame, setting: str) -> pd.DataFrame:
    keys = COLS + ["random"]

    def stat_fn(s):
        r = {c: float(s[c].mean()) for c in keys}
        for ref in MODELS.values():
            for c in keys:
                if c != ref:
                    r[f"d:{ref}:{c}"] = r[ref] - r[c]
        return r

    pt, ci = stat_fn(stats), cluster_bootstrap(stats, stat_fn)
    labels = {**{v: k for k, v in SELECTORS.items()}, "random": "random"}
    rows = []
    for c in keys:
        row = {"setting": setting, "selector": labels[c], "col": c,
               "M": float(c[4:]) if c.startswith("br_M") else np.nan,
               "top1_hit_rate": pt[c], "lo": ci[c][0], "hi": ci[c][1], "n_drugs": len(stats)}
        for ref in MODELS.values():
            k = f"d:{ref}:{c}"
            row[f"delta_{ref}_minus"] = pt.get(k, np.nan)
            row[f"delta_{ref}_lo"] = ci.get(k, (np.nan, np.nan))[0]
            row[f"delta_{ref}_hi"] = ci.get(k, (np.nan, np.nan))[1]
        rows.append(row)
    return pd.DataFrame(rows)


def diagnostics(scored: pd.DataFrame, setting: str) -> dict:
    e = eligible(scored)
    matched = e["n_match"] > 0
    return {"setting": setting, "eligible_rows": len(e), "eligible_drugs": e["drug"].nunique(),
            "pct_rows_unseen_key": float((~matched).mean()),
            "median_train_matches_if_matched": float(e.loc[matched, "n_match"].median()),
            "global_rate_g": float(scored["g"].mean())}


# ── settings ─────────────────────────────────────────────────────────────────
def temporal() -> tuple[pd.DataFrame, pd.DataFrame]:
    preds = load_preds(TEMPORAL_RUNS.values()).rename(columns={v: k for k, v in TEMPORAL_RUNS.items()})
    ds = pd.read_parquet(DATASET, columns=["example_id", "split", "label", "icd_codes"])
    ds["cat"] = ds["icd_codes"].map(cat_key)
    test = ds[ds["split"] == "test"]
    if not (test["example_id"].astype(str).to_numpy() == preds["example_id"].to_numpy()).all():
        raise ValueError("dataset test rows are not aligned with the predictions frame")
    assert (test["label"].astype(int).to_numpy() == preds["label"].to_numpy()).all()
    train = ds[ds["split"] == "train"].assign(label=lambda d: d["label"].astype(int))
    preds["cat"] = test["cat"].to_numpy()
    scored = add_base_rates(preds, train, M_LEVELS + [1e9])
    assert np.allclose(scored[br(1e9)], scored["g"], atol=1e-6), "M->inf should give the training mean everywhere"
    const = per_drug_hits(scored.assign(const=0.5), ["const"])
    assert np.allclose(const["const"], const["random"]), "all-tied scores must equal random"
    stats = per_drug_hits(scored, COLS)
    assert len(stats) == 212, len(stats)
    ref = pd.read_csv(SELSIM).set_index("run").loc["abl_mdtpa", "top1_hit_rate"]
    gap = stats["full"].mean() - ref
    assert abs(gap) < 0.01, gap
    print(f"temporal: full model {stats['full'].mean():.4f} vs selection_simulation {ref:.4f} (tie-averaging gap {gap:+.4f})")
    spot_check(scored, stats)
    return stats, scored


def cv() -> tuple[pd.DataFrame, pd.DataFrame]:
    oof = pd.read_parquet(OOF).rename(columns={v: k for k, v in CV_COLS.items()})
    oof["label"] = oof["label"].astype(int)
    oof["cat"] = oof["key"].str.split(";").map(cat_key)
    per_repeat, scored_all = [], []
    for r, d in oof.groupby("repeat"):
        parts = []
        for k, te in d.groupby("fold_unseen"):
            tr = d[d["fold_unseen"] != k]
            assert not set(tr["drug"]) & set(te["drug"]), "drug leaked across folds"
            parts.append(add_base_rates(te, tr))
        scored = pd.concat(parts)
        st = per_drug_hits(scored[scored["mixed"] == 1], COLS)
        assert len(st) == 711, (r, len(st))
        per_repeat.append(st)
        scored_all.append(scored[scored["mixed"] == 1])
    stats = pd.concat(per_repeat).groupby("drug", as_index=False).mean()
    return stats, pd.concat(scored_all)


def spot_check(scored: pd.DataFrame, stats: pd.DataFrame, n: int = 2) -> None:
    for drug in stats["drug"].sample(n, random_state=0):
        g = scored[scored["drug"] == drug]
        cols = ["example_id", "label", "cat", "n_match", "full", "md"] + [br(m) for m in M_LEVELS]
        print(f"\nspot check {drug}:\n" + g[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        for c in COLS:
            s = g[c].to_numpy()
            top = g.loc[s == s.max(), "example_id"].str.split("__").str[1].tolist()
            print(f"  {c:>7} picks {top}  hit={stats.set_index('drug').loc[drug, c]:.2f}")


def main() -> None:
    t_stats, t_scored = temporal()
    c_stats, c_scored = cv()
    res = pd.concat([summarise(t_stats, "temporal test"), summarise(c_stats, "cross-validation")])
    diag = pd.DataFrame([diagnostics(t_scored, "temporal test"), diagnostics(c_scored, "cross-validation")])
    res.to_csv(HERE / "results.csv", index=False)
    diag.to_csv(HERE / "diagnostics.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n" + diag.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    cols = ["setting", "selector", "n_drugs", "top1_hit_rate", "lo", "hi",
            "delta_full_minus", "delta_full_lo", "delta_full_hi", "delta_md_minus", "delta_md_lo", "delta_md_hi"]
    print("\n" + res[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
