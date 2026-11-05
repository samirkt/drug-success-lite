#!/usr/bin/env python3
"""Within-drug disease selection on UNSEEN drugs: drug-grouped cross-validation of the served model recipe.

    uv run python analysis/unseen_drug_cv/run.py            # full: 10 repeats x 5 folds (~10 min; both models)
    uv run python analysis/unseen_drug_cv/run.py --smoke    # 1 repeat

Why: in the temporal test set only 7 drugs that never appear in training have both an approved and a failed
indication (13 comparisons), so the headline within-drug AUROC (0.713, 208 drugs) is in effect a seen-drug number.

Design:
* Pool: all 14,134 rows (repro/data train + validation + test). Drug = candidate_id prefix (`db:DB…`, `name:…`, `mesh:…`).
* Models: the served molecule+disease recipe and the full model (molecule, disease, target, pathway, admet), both via
  `repro/src/train.fit_model` (PCA-50, XGBoost hyper-parameters, seed). Fitting each on repro train/validation
  reproduces molecule_disease.pkl / full.pkl exactly (asserted).
  Raw scores; Platt calibration is monotone and cannot change a within-drug ranking.
* UNSEEN (primary): StratifiedGroupKFold(5) by drug, so every row of a drug is in the same fold; folds stratified
  on the drug's mixed-outcome flag. Inside each training fold the validation slice for early stopping is carved
  exactly as in production (`data.carve_validation`, stratified 10% of rows).
* SEEN control: the same recipe, with StratifiedKFold(5) over rows. A drug's other indications are usually in
  training, as in the temporal test set. Same rows and same eligible drugs as UNSEEN, so the contrast is paired.
* Baselines, refit per training fold: disease-only model (`fit_model` on ('disease',)), and the disease prior
  (smoothed approval rate of the ICD set, pseudocount 10, as in build_pairs.py). Molecule-only is 0.5 by
  construction (one score per drug).
* Metric: pooled within-drug AUROC over drugs with >= 1 approved and >= 1 failed row, with a paired drug-cluster
  bootstrap (analysis/common.py, n_boot=1000, seed=0). Reported per repeat, then summarized across repeats.
  Subset `mature`: rows with start year <= 2021 (repro config.MATURITY_CUT_YEAR), eligibility re-applied.

Two comparison bases (see evaluate()): `all` = every within-drug comparison, unseen models + prior; `paired` = only
comparisons whose two rows fall in the same SEEN fold, so every model scores each comparison with a single fit and
md_seen vs md_unseen is paired on identical comparisons. Both pair-weighted (pooled) and drug-macro AUROC are
reported; 10 drugs carry about a third of all comparisons, so the macro view guards against them dominating.
Caveat: CV mixes time periods (a held-out drug can be scored by a model trained on later programs).
Outputs: oof_<tag>.parquet, results_<tag>.csv (per repeat x subset x metric), summary_<tag>.csv.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(REPO / "repro" / "src"))
from common import cluster_bootstrap, per_drug_stats, pooled_auc  # noqa: E402
from config import ALL_FEATURES, MATURITY_CUT_YEAR, SEED, TEST_PATH, TRAIN_PATH, VALIDATION_PATH  # noqa: E402
from data import carve_validation, load_split  # noqa: E402
from train import fit_model, load_artifact, score  # noqa: E402

MD, DIS = ("molecule", "disease"), ("disease",)
FULL = ALL_FEATURES                                   # molecule, disease, target, pathway, admet
N_FOLDS, BASE_PRIOR = 5, 10
UNSEEN = ["md_unseen", "full_unseen", "dis_unseen", "prior_unseen"]
MODELS = UNSEEN + ["md_seen", "full_seen"]
DELTAS = [("md_unseen", "dis_unseen"), ("md_unseen", "prior_unseen"), ("md_seen", "md_unseen"),
          ("full_unseen", "dis_unseen"), ("full_unseen", "prior_unseen"), ("full_seen", "full_unseen"),
          ("full_unseen", "md_unseen"), ("full_seen", "md_seen")]


def icd_key(cell) -> str:
    return ";".join(sorted({str(c).strip().upper() for c in cell if str(c).strip()}))


def fit_score(train_df, test_df, features):
    inner, val = carve_validation(train_df, seed=SEED)
    pipe, clf = fit_model(train_df.iloc[inner].reset_index(drop=True),
                          train_df.iloc[val].reset_index(drop=True), features, seed=SEED)
    return clf.predict_proba(pipe.transform(test_df))[:, 1]


def prior_score(train_df, test_df):
    g = float(train_df.label.mean())
    agg = train_df.groupby("key").label.agg(["sum", "count"])
    rate = ((agg["sum"] + BASE_PRIOR * g) / (agg["count"] + BASE_PRIOR)).to_dict()
    return test_df.key.map(rate).fillna(g).to_numpy()


def check_reproduction(tr, va, te) -> None:
    for feats, name in ((MD, "molecule_disease"), (FULL, "full")):
        pipe, clf = fit_model(tr, va, feats, seed=SEED)
        ref = score(load_artifact(REPO / "repro" / "models" / f"{name}.pkl"), te, raw=True)
        err = np.abs(clf.predict_proba(pipe.transform(te))[:, 1] - ref).max()
        assert err < 1e-9, f"fit_model does not reproduce {name}.pkl ({err})"
        print(f"recipe check: reproduces repro/models/{name}.pkl (max abs diff {err:.1e})", flush=True)


def run_repeat(df, r) -> pd.DataFrame:
    out = df[["candidate_id", "drug", "label", "key", "start_year", "mixed"]].copy()
    out["repeat"] = r
    for col in (*MODELS, "fold_unseen", "fold_seen"):
        out[col] = np.nan
    grouped = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=r).split(df, df.mixed, df.drug)
    for k, (tr, te) in enumerate(grouped):
        a, b = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
        assert not set(a.drug) & set(b.drug), "drug leaked across folds"
        out.loc[te, "md_unseen"] = fit_score(a, b, MD)
        out.loc[te, "full_unseen"] = fit_score(a, b, FULL)
        out.loc[te, "dis_unseen"] = fit_score(a, b, DIS)
        out.loc[te, "prior_unseen"] = prior_score(a, b)
        out.loc[te, "fold_unseen"] = k
    for k, (tr, te) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=r).split(df, df.label)):
        a, b = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
        out.loc[te, "md_seen"] = fit_score(a, b, MD)
        out.loc[te, "full_seen"] = fit_score(a, b, FULL)
        out.loc[te, "fold_seen"] = k
    assert out[MODELS].notna().all().all()
    out["drug_seenfold"] = out.drug + "#" + out.fold_seen.astype(int).astype(str)
    return out


def drug_stats(oof: pd.DataFrame, models, group: str) -> pd.DataFrame:
    """Per-drug concordance counts. Comparisons are formed within `group` (drug, or drug x seen-fold), then summed
    to one row per drug, so the bootstrap always resamples drugs."""
    st = per_drug_stats(oof.assign(drug=oof[group]), models)
    if st.empty:
        return st
    if group != "drug":
        st["drug"] = st.drug.map(dict(zip(oof[group], oof["drug"])))
    cols = ["pairs"] + [f"{c}:{m}" for m in models for c in ("conc", "tie")]
    return st.groupby("drug", as_index=False)[cols].sum()


def evaluate(oof: pd.DataFrame, r: int, subset: str) -> list:
    """basis `all`: every within-drug comparison, unseen models only (md_seen is not comparable here: one drug's rows
    come from different seen-fold models). basis `paired`: only comparisons whose two rows were held out in the same
    seen fold, so each model scores each comparison with ONE fitted model; md_seen vs md_unseen on identical pairs."""
    out = []
    for basis, models, group in (("all", UNSEEN, "drug"), ("paired", MODELS, "drug_seenfold")):
        stats = drug_stats(oof, models, group)

        def fn(s, models=models):
            a = {m: pooled_auc(s, m) for m in models}
            macro = {f"macro:{m}": float(((s[f"conc:{m}"] + 0.5 * s[f"tie:{m}"]) / s.pairs).mean()) for m in models}
            d = {f"{x}-{y}": a[x] - a[y] for x, y in DELTAS if x in a and y in a}
            dm = {f"macro:{x}-{y}": macro[f"macro:{x}"] - macro[f"macro:{y}"]
                  for x, y in DELTAS if x in a and y in a}
            return {**a, **d, **macro, **dm}

        pt, ci = fn(stats), cluster_bootstrap(stats, fn)
        out += [{"repeat": r, "subset": subset, "basis": basis, "metric": k, "auc": v, "ci_lo": ci[k][0],
                 "ci_hi": ci[k][1], "n_drugs": len(stats), "n_pairs": int(stats.pairs.sum())} for k, v in pt.items()]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--repeats", type=int, default=10)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    repeats, tag = (1, "smoke") if args.smoke else (args.repeats, "full")

    tr, va, te = (load_split(p) for p in (TRAIN_PATH, VALIDATION_PATH, TEST_PATH))
    check_reproduction(tr, va, te)
    df = pd.concat([tr, va, te], ignore_index=True)
    assert df.candidate_id.is_unique
    df["drug"] = df.candidate_id.astype(str).str.split("__").str[0]
    df["key"] = df.icd_codes.map(icd_key)
    df["start_year"] = df.earliest_start_date.map(lambda d: d.year)
    g = df.groupby("drug").label
    df["mixed"] = (g.transform("min").eq(0) & g.transform("max").eq(1)).astype(int)
    print(f"pool: {len(df)} rows, {df.drug.nunique()} drugs, {df.loc[df.mixed == 1, 'drug'].nunique()} with mixed "
          f"outcomes ({int(df.mixed.sum())} rows)", flush=True)

    rows, oofs = [], []
    for r in range(repeats):
        t0 = time.time()
        oof = run_repeat(df, r)
        oofs.append(oof)
        rows += evaluate(oof, r, "all")
        rows += evaluate(oof[oof.start_year <= MATURITY_CUT_YEAR], r, "mature")
        for basis, ms in (("all", ["md_unseen", "full_unseen", "prior_unseen", "full_unseen-prior_unseen"]),
                          ("paired", ["md_seen", "md_unseen", "full_seen", "full_unseen", "full_seen-full_unseen"])):
            res = {x["metric"]: x for x in rows if x["repeat"] == r and x["subset"] == "all" and x["basis"] == basis}
            print(f"repeat {r} [{basis}]: " + "  ".join(
                f"{m} {res[m]['auc']:.3f} [{res[m]['ci_lo']:.3f}, {res[m]['ci_hi']:.3f}]" for m in ms)
                + f"  ({res['md_unseen']['n_drugs']} drugs, {res['md_unseen']['n_pairs']} pairs)", flush=True)
        print(f"  ({time.time() - t0:.0f}s)", flush=True)

    pd.concat(oofs, ignore_index=True).to_parquet(HERE / f"oof_{tag}.parquet", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(HERE / f"results_{tag}.csv", index=False)
    summ = (res.groupby(["subset", "basis", "metric"], sort=False)
            .agg(median=("auc", "median"), min=("auc", "min"), max=("auc", "max"),
                 median_ci_lo=("ci_lo", "median"), median_ci_hi=("ci_hi", "median"),
                 ci_excludes_0_pos=("ci_lo", lambda s: int((s > 0).sum())),
                 ci_excludes_0_neg=("ci_hi", lambda s: int((s < 0).sum())),
                 n_drugs=("n_drugs", "first"), n_pairs=("n_pairs", "first"), repeats=("repeat", "nunique"))
            .reset_index())
    is_delta = summ.metric.str.contains("-")  # note: model names contain "_" only
    summ.loc[~is_delta, ["ci_excludes_0_pos", "ci_excludes_0_neg"]] = np.nan
    summ.to_csv(HERE / f"summary_{tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + summ.round(3).to_string(index=False))
    print(f"\nwrote oof_{tag}.parquet, results_{tag}.csv, summary_{tag}.csv")


if __name__ == "__main__":
    main()
