#!/usr/bin/env python3
"""Our models vs TxGNN: how many failed programs come before a drug's first approval, in score order?

Within-drug selection measures over each drug's candidate indications (eligible = >=1 approved and >=1 failed):
  * F         failed indications ranked above the first approved one. Ties are resolved by the exact expectation over
              tie orders: walk score groups from the top, add every failure of an all-failed group, and in the first
              group with a approved / f failed add f / (a + 1). Random order: E[F] = n_failed / (n_approved + 1).
  * avoided   share of random-order failures avoided, 1 - sum F / sum E_random[F] (pooled over drugs).
  * top-1     approved share among the top-scored ties (= P(F = 0)); random = approved share.
  * bottom-1  failed share among the bottom-scored ties; random = failed share.
Primary comparison: our models minus TxGNN (weak mask: the pair's own KG edges removed). A historical base rate (training
approval rate of the same 3-character ICD set, M=1) and random order are shown for reference. Every evaluated drug is a
node in TxGNN's KG (TxGNN cannot score drugs outside it); most are also in our training data. Strata by
candidate-list length: 2 / 3-4 / 5+.

Settings:
  * temporal test             TxGNN-covered test pairs (146 drugs; txgnn_comparison basis via txgnn_by_frequency/run.py):
                              released repro full and molecule+disease models vs TxGNN
  * duplicates removed        pairs whose drug and exact ICD set occur in repro training are dropped
  * start <= 2021             pairs whose earliest repro test program starts <= 2021 (repro MATURITY_CUT_YEAR)
  * CV, drug held out         txgnn_cv folds, design "drug" (10 folds x 5 repeats, 512 TxGNN-covered drugs). The drug is
                              unseen by our models (all its programs held out; training = every other repro program) but
                              is a node in TxGNN's KG, with only the held-out pairs' own edges masked - an asymmetry
                              that favours TxGNN. Molecule+disease and disease-prior scores: txgnn_cv/oof_full.parquet;
                              full model: cv_full.py (same folds and recipe). Per-drug values averaged over repeats.
CIs: 1,000-replicate drug-cluster bootstrap (common.bootstrap_draws); deltas paired, each with a two-sided bootstrap p (column p, NaN for non-differences); one resample serves all strata,
so the 5+ minus 2 interaction is paired too.

    uv run python analysis/failures_before_approval/run.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
from common import bootstrap_draws, ci_from_draws, p_from_draws  # noqa: E402

REPRO = ROOT / "repro"
MATURITY_CUT_YEAR = 2021
STRATA = {"all": (2, np.inf), "2 candidates": (2, 2), "3-4 candidates": (3, 4), "5+ candidates": (5, np.inf)}
METRICS = ["F", "avoided", "top1", "bottom1"]
TX = "TxGNN (weak mask)"
FULL, MD, BR, PRIOR = "full model", "molecule + disease", "base rate (M=1)", "disease prior (CV)"
TXCV = HERE.parent / "txgnn_cv"
CV_SETTING = "CV, drug held out"
EXPECT = {"drugs": 146, "txgnn_auc": 0.6872611464968152}


# ── per-drug measures ────────────────────────────────────────────────────────
def failures_before_first(score: np.ndarray, y: np.ndarray) -> float:
    """Expected failures ranked above the first approval, ties broken uniformly at random."""
    F = 0.0
    for s in np.unique(score)[::-1]:
        grp = y[score == s]
        a, f = int(grp.sum()), int((grp == 0).sum())
        if a:
            return F + f / (a + 1)
        F += f
    raise ValueError("no approved candidate")


def per_drug(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for drug, g in df.groupby("drug"):
        y = g["label"].to_numpy().astype(int)
        na, n = int(y.sum()), len(y)
        if na == 0 or na == n:
            continue
        row = {"drug": drug, "n_cand": n, "pairs": na * (n - na), "F|random": (n - na) / (na + 1),
               "top1|random": na / n, "bottom1|random": (n - na) / n}
        for c in cols:
            s = g[c].to_numpy()
            d = s[y == 1][:, None] - s[y == 0][None, :]
            row[f"conc|{c}"] = float((d > 0).sum() + 0.5 * (d == 0).sum())
            row[f"F|{c}"] = failures_before_first(s, y)
            row[f"top1|{c}"] = float(y[s == s.max()].mean())
            row[f"bottom1|{c}"] = float(1 - y[s == s.min()].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def check_metric() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(2, 12))
        na = int(rng.integers(1, n))
        y = rng.permutation(np.r_[np.ones(na), np.zeros(n - na)]).astype(int)
        nf = n - na
        assert np.isclose(failures_before_first(np.zeros(n), y), nf / (na + 1)), "all-tied must equal random"
        assert failures_before_first(y.astype(float), y) == 0, "perfect ranking must give 0"
        assert failures_before_first(-y.astype(float), y) == nf, "worst ranking must give all failures"
        assert 0 <= failures_before_first(rng.random(n), y) <= nf


# ── aggregation ──────────────────────────────────────────────────────────────
def stat_fn_for(cols: list[str], models: list[str], refs: list[str]):
    sels = cols + ["random"]
    pairs = [(m, TX) for m in models] + [(m, r) for m in models for r in refs] + [(TX, r) for r in refs]
    if FULL in models and MD in models:
        pairs.append((FULL, MD))

    def fn(st: pd.DataFrame) -> dict:
        out = {}
        for name, (lo, hi) in STRATA.items():
            s = st[st["n_cand"].between(lo, hi)]
            if not len(s):
                continue
            denom = s["F|random"].sum()
            vals = {}
            for c in sels:
                vals[("F", c)] = s[f"F|{c}"].mean()
                vals[("avoided", c)] = 1 - s[f"F|{c}"].sum() / denom
                vals[("top1", c)] = s[f"top1|{c}"].mean()
                vals[("bottom1", c)] = s[f"bottom1|{c}"].mean()
                vals[("auroc", c)] = s[f"conc|{c}"].sum() / s["pairs"].sum() if c != "random" else 0.5
            for (met, c), v in vals.items():
                out[f"{name}|{met}|{c}"] = v
            for a, b in pairs:
                for met in METRICS + ["auroc"]:
                    out[f"{name}|{met}|{a} - {b}"] = vals[(met, a)] - vals[(met, b)]
        for a, b in pairs:  # 5+ minus 2 interaction
            for met in METRICS + ["auroc"]:
                k5, k2 = f"5+ candidates|{met}|{a} - {b}", f"2 candidates|{met}|{a} - {b}"
                if k5 in out and k2 in out:
                    out[f"interaction|{met}|{a} - {b}"] = out[k5] - out[k2]
        return out
    return fn


def summarise(st: pd.DataFrame, models: list[str], refs: list[str], setting: str) -> list[dict]:
    cols = models + [TX] + refs
    fn = stat_fn_for(cols, models, refs)
    draws = bootstrap_draws(st, fn)
    pt, ci, pv = fn(st), ci_from_draws(draws), p_from_draws(draws)
    counts = {name: int(st["n_cand"].between(lo, hi).sum()) for name, (lo, hi) in STRATA.items()}
    rows = []
    for k, v in pt.items():
        stratum, met, sel = k.split("|")
        rows.append({"setting": setting, "stratum": stratum, "metric": met, "selector": sel, "estimate": v,
                     "lo": ci[k][0], "hi": ci[k][1], "p": pv[k] if " - " in sel else np.nan,
                     "n_drugs": counts.get(stratum, np.nan)})
    return rows


# ── settings ─────────────────────────────────────────────────────────────────
def temporal() -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location("tbf", HERE.parent / "txgnn_by_frequency" / "run.py")
    tbf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tbf)
    df = tbf.load()
    cov = df[df["covered"].astype(bool)].rename(columns={"full": FULL, "md": MD, "txgnn": TX, "br": BR}).copy()
    assert cov[TX].notna().all()

    cols = ["candidate_id", "icd_codes"]
    train = pd.concat([pd.read_parquet(REPRO / "data" / f"{s}.parquet", columns=cols) for s in ("train", "validation")])
    test = pd.read_parquet(REPRO / "data" / "test.parquet", columns=cols + ["earliest_start_date"])
    for d in (train, test):
        d["d"] = d["candidate_id"].str.split("__").str[0]
        d["icd_key"] = d["icd_codes"].map(lambda c: ";".join(sorted(set(tbf.flat(c)))))
    cov["duplicate"] = (cov["d"] + "|" + cov["icd_key"]).isin(set(train["d"] + "|" + train["icd_key"]))
    start = test.assign(y=pd.to_datetime(test["earliest_start_date"]).dt.year).groupby(["d", "icd_key"])["y"].min()
    cov["start_year"] = [start[(d, k)] for d, k in zip(cov["d"], cov["icd_key"])]
    return cov


def cv_base_rate(oof: pd.DataFrame) -> pd.Series:
    """Same base rate as the temporal settings (3-character ICD-set approval rate, M=1) fit on each CV fold's training
    rows only (all repro pool rows outside the held-out drug fold), so the baseline means one thing in every setting."""
    bic = importlib.util.module_from_spec(spec := importlib.util.spec_from_file_location(
        "biv_core", HERE.parent / "baseline_incremental_value" / "core.py"))
    spec.loader.exec_module(bic)
    pool = pd.read_parquet(TXCV / "cache" / "pool.parquet", columns=["key", "label"] + [f"fold_drug_r{r}" for r in range(5)])
    pool["cat"] = pool["key"].map(lambda k: bic.cat_key([c.strip().upper() for c in k.split(";") if c.strip()]))
    oof = oof.assign(cat=oof["key"].map(lambda k: bic.cat_key([c.strip().upper() for c in k.split(";") if c.strip()])))
    out = pd.Series(np.nan, index=oof.index)
    for r in sorted(oof["repeat"].unique()):
        col = f"fold_drug_r{int(r)}"
        for k in sorted(pool[col].unique()):
            tr = pool[pool[col] != k]
            m = ((oof["repeat"] == r) & (oof[col] == k)).to_numpy()
            out[m] = bic.smooth_rate(tr["cat"], tr["label"], oof.loc[m, "cat"], 1.0)[0]
    assert out.notna().all()
    return out


def cv_held_out() -> pd.DataFrame:
    oof = pd.read_parquet(TXCV / "oof_full.parquet")
    oof = oof[(oof["design"] == "drug") & oof["covered"].astype(bool) & oof["txgnn_weak"].notna()]
    pairs = pd.read_parquet(TXCV / "cache" / "pairs.parquet",
                            columns=["drugbank_id", "key", "conflict"] + [f"fold_drug_r{r}" for r in range(5)])
    oof = oof.merge(pairs, on=["drugbank_id", "key"], how="left", validate="many_to_one")
    oof = oof[~oof["conflict"].astype(bool)].reset_index(drop=True)
    oof[BR] = cv_base_rate(oof)
    full = pd.read_parquet(HERE / "cv_full_scores.parquet")
    oof = oof.merge(full, on=["drugbank_id", "key", "repeat"], how="left", validate="one_to_one")
    assert oof["full"].notna().all(), "run cv_full.py first"
    oof = oof.rename(columns={"drugbank_id": "drug", "full": FULL, "ours": MD, "txgnn_weak": TX, "prior": PRIOR})
    per = [per_drug(g, [FULL, MD, TX, PRIOR, BR]).assign(repeat=r) for r, g in oof.groupby("repeat")]
    p = pd.concat(per)
    n = p.groupby("repeat").size()
    assert (n == 512).all(), f"txgnn_cv drug design has 512 eligible covered drugs per repeat, got {n.to_dict()}"
    return p.drop(columns="repeat").groupby("drug", as_index=False).mean()


def main() -> None:
    check_metric()
    cov = temporal()
    rows = []
    for setting, sub in (("temporal test", cov),
                         ("temporal, duplicates removed", cov[~cov["duplicate"]]),
                         (f"temporal, start <= {MATURITY_CUT_YEAR}", cov[cov["start_year"] <= MATURITY_CUT_YEAR])):
        st = per_drug(sub, [FULL, MD, TX, BR])
        if setting == "temporal test":
            assert len(st) == EXPECT["drugs"], len(st)
            assert abs(st[f"conc|{TX}"].sum() / st["pairs"].sum() - EXPECT["txgnn_auc"]) < 1e-9, \
                "TxGNN within-drug AUROC must reproduce txgnn_comparison"
        print(f"{setting}: {len(st)} drugs, {len(sub)} pairs")
        rows += summarise(st, [FULL, MD], [BR], setting)
    c = cv_held_out()
    rows += summarise(c, [FULL, MD], [BR, PRIOR], CV_SETTING)
    print(f"{CV_SETTING}: {len(c)} drugs")

    res = pd.DataFrame(rows)
    inter = res[res["stratum"] == "interaction"].drop(columns="n_drugs")
    res = res[res["stratum"] != "interaction"]
    res.to_csv(HERE / "results.csv", index=False)
    inter.to_csv(HERE / "interaction.csv", index=False)

    pd.set_option("display.width", 250)
    for setting in res["setting"].unique():
        r = res[(res["setting"] == setting) & ~res["selector"].str.contains(" - ")]
        w = r.pivot_table(index=["stratum", "selector"], columns="metric", values="estimate", sort=False)
        n = r.groupby("stratum", sort=False)["n_drugs"].first().astype(int).to_dict()
        print(f"\n== {setting} (drugs: {n})\n" + w[METRICS + ["auroc"]].to_string(float_format=lambda x: f"{x:.3f}"))
    d = res[res["selector"].isin([f"{FULL} - {TX}", f"{MD} - {TX}"])]
    print("\n" + d[["setting", "stratum", "metric", "selector", "estimate", "lo", "hi"]]
          .to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    i = inter[inter["selector"].isin([f"{FULL} - {TX}", f"{MD} - {TX}"])]
    print("\n5+ minus 2 candidates:\n" + i[["setting", "metric", "selector", "estimate", "lo", "hi"]]
          .to_string(index=False, float_format=lambda x: f"{x:+.3f}"))


if __name__ == "__main__":
    main()
