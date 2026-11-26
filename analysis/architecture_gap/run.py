#!/usr/bin/env python3
"""Is the seen-vs-unseen within-drug selection gap specific to XGBoost? Same folds, features and comparisons as
analysis/unseen_drug_cv, three registered architectures.

    uv run python analysis/architecture_gap/run.py            # 10 repeats x 5 folds
    uv run python analysis/architecture_gap/run.py --smoke    # 1 repeat

Design (see README.md):
* Pool, folds, prior and eligibility are exactly those of analysis/unseen_drug_cv/run.py (same split calls, same
  seeds). The xgb columns must reproduce its oof_full.parquet (asserted per repeat).
* Architectures: xgb (repro/src/model.py, the served recipe), rf and logreg (dsm/model.py registered wrappers,
  defaults as-is, no tuning). All three get the same FeaturePipeline output (fit on the inner training rows), the
  same scale_pos_weight and the same training rows; only xgb uses the validation slice (early stopping).
* Feature sets: md (molecule, disease) and full (ALL_FEATURES); per-architecture disease-only control; disease prior.
* Designs: unseen (drug-grouped folds), seen (row folds, as in unseen_drug_cv), seenp (seen folds, with every
  training row that shares (drug, ICD set) with a held-out row removed: a held-out pair's twin under another
  disease name never trains the model). seenp is the primary seen condition; seen is kept for reproduction.
* History: n_hist = rows of the drug in the seenp training fold (constant within drug x seen fold).
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
UCV = HERE.parent / "unseen_drug_cv"

# unseen_drug_cv/run.py puts analysis/ and repro/src on sys.path and imports the repro modules.
_spec = importlib.util.spec_from_file_location("unseen_cv", UCV / "run.py")
ucv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ucv)
sys.path.append(str(REPO))  # for the dsm package; repro/src stays first for config/data/features/model

from common import cluster_bootstrap, cluster_bootstrap_rows  # noqa: E402
from config import ALL_FEATURES, MATURITY_CUT_YEAR, PCA_COMPONENTS, SEED  # noqa: E402
from data import carve_validation  # noqa: E402
from features import FeaturePipeline  # noqa: E402
from model import build_model as repro_build  # noqa: E402
from dsm.model import build_model as dsm_build  # noqa: E402

ARCHS = ("xgb", "rf", "logreg")
FEATS = {"md": ("molecule", "disease"), "full": tuple(ALL_FEATURES)}
DIS = ("disease",)
N_FOLDS = ucv.N_FOLDS
UNSEEN = [f"{a}_{f}_unseen" for a in ARCHS for f in FEATS] + [f"{a}_dis_unseen" for a in ARCHS] + ["prior_unseen"]
SEEN = [f"{a}_{f}_{d}" for a in ARCHS for f in FEATS for d in ("seenp", "seen")]
MODELS = UNSEEN + SEEN
REPRO_COLS = {"md_unseen": "xgb_md_unseen", "full_unseen": "xgb_full_unseen", "dis_unseen": "xgb_dis_unseen",
              "prior_unseen": "prior_unseen", "md_seen": "xgb_md_seen", "full_seen": "xgb_full_seen",
              "fold_unseen": "fold_unseen", "fold_seen": "fold_seen"}
# Planned edges were 0 | 1-2 | 3-4 | 5-9 | 10-19 | 20+, merging any bin with < 30 drugs into its neighbour. In the
# smoke repeat the n_hist = 0 bin had 21 drugs, so it is merged into 1-2; edges are fixed across repeats.
BIN_EDGES = [(0, 2), (3, 4), (5, 9), (10, 19), (20, 10**6)]


def bin_label(lo, hi):
    return f"{lo}" if lo == hi else (f"{lo}+" if hi >= 10**6 else f"{lo}-{hi}")


DELTAS_ALL = ([(f"{a}_{f}_unseen", "prior_unseen") for a in ARCHS for f in FEATS]
              + [(f"{a}_{f}_unseen", f"{a}_dis_unseen") for a in ARCHS for f in FEATS]
              + [(f"{a}_dis_unseen", "prior_unseen") for a in ARCHS]
              + [(f"{a}_full_unseen", f"{a}_md_unseen") for a in ARCHS]
              + [(f"{a}_{f}_unseen", f"xgb_{f}_unseen") for a in ("rf", "logreg") for f in FEATS])
DELTAS_PAIRED = ([(f"{a}_{f}_seenp", f"{a}_{f}_unseen") for a in ARCHS for f in FEATS]
                 + [(f"{a}_{f}_seen", f"{a}_{f}_unseen") for a in ARCHS for f in FEATS]
                 + [(f"{a}_{f}_seen", f"{a}_{f}_seenp") for a in ARCHS for f in FEATS]
                 + [(f"{a}_{f}_seenp", "prior_unseen") for a in ARCHS for f in FEATS])


def load_pool() -> pd.DataFrame:
    """Same pool construction as unseen_drug_cv/run.py main()."""
    from config import TEST_PATH, TRAIN_PATH, VALIDATION_PATH
    from data import load_split

    df = pd.concat([load_split(p) for p in (TRAIN_PATH, VALIDATION_PATH, TEST_PATH)], ignore_index=True)
    assert df.candidate_id.is_unique
    df["drug"] = df.candidate_id.astype(str).str.split("__").str[0]
    df["key"] = df.icd_codes.map(ucv.icd_key)
    df["start_year"] = df.earliest_start_date.map(lambda d: d.year)
    g = df.groupby("drug").label
    df["mixed"] = (g.transform("min").eq(0) & g.transform("max").eq(1)).astype(int)
    df["pair"] = df.drug + "|" + df.key
    return df


def fit_score_all(train_df, test_df, features, archs) -> dict:
    """One FeaturePipeline per (training fold, feature set), shared by every architecture. xgb replicates
    repro/src/train.fit_model exactly (asserted against oof_full.parquet)."""
    inner, val = carve_validation(train_df, seed=SEED)
    a, v = train_df.iloc[inner].reset_index(drop=True), train_df.iloc[val].reset_index(drop=True)
    pipe = FeaturePipeline.fit(a, features, seed=SEED, n_components=PCA_COMPONENTS)
    Xa, Xv, Xt = pipe.transform(a), pipe.transform(v), pipe.transform(test_df)
    ya, yv = a.label.to_numpy(dtype=int), v.label.to_numpy(dtype=int)
    n_pos = int(ya.sum())
    spw = (len(ya) - n_pos) / n_pos if n_pos else 1.0
    out = {}
    for arch in archs:
        t0 = time.time()
        if arch == "xgb":
            clf = repro_build("xgb", scale_pos_weight=spw, random_state=SEED)
            clf.fit(Xa, ya, X_val=Xv, y_val=yv)
        else:
            clf = dsm_build(arch, scale_pos_weight=spw, random_state=SEED)
            clf.fit(Xa, ya)
        out[arch] = clf.predict_proba(Xt)[:, 1]
        logging.info("%s %s fit %.1fs", arch, features, time.time() - t0)
    return out


def run_repeat(df, r) -> pd.DataFrame:
    out = df[["candidate_id", "drug", "label", "key", "pair", "start_year", "mixed"]].copy()
    out["repeat"] = r
    for col in (*MODELS, "fold_unseen", "fold_seen", "n_purged"):
        out[col] = np.nan

    grouped = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=r).split(df, df.mixed, df.drug)
    for k, (tr, te) in enumerate(grouped):
        a, b = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
        assert not set(a.drug) & set(b.drug), "drug leaked across unseen folds"
        assert not set(a.candidate_id) & set(b.candidate_id) and not set(a.pair) & set(b.pair)
        for f, feats in FEATS.items():
            for arch, s in fit_score_all(a, b, feats, ARCHS).items():
                out.loc[te, f"{arch}_{f}_unseen"] = s
        for arch, s in fit_score_all(a, b, DIS, ARCHS).items():
            out.loc[te, f"{arch}_dis_unseen"] = s
        out.loc[te, "prior_unseen"] = ucv.prior_score(a, b)
        out.loc[te, "fold_unseen"] = k

    for k, (tr, te) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=r).split(df, df.label)):
        b = df.iloc[te].reset_index(drop=True)
        a = df.iloc[tr].reset_index(drop=True)
        assert not set(a.candidate_id) & set(b.candidate_id), "held-out row in training"
        keep = ~a.pair.isin(set(b.pair))
        ap = a[keep].reset_index(drop=True)
        assert not set(ap.pair) & set(b.pair), "held-out (drug, ICD set) in purged training"
        for f, feats in FEATS.items():
            for arch, s in fit_score_all(a, b, feats, ARCHS).items():
                out.loc[te, f"{arch}_{f}_seen"] = s
            for arch, s in fit_score_all(ap, b, feats, ARCHS).items():
                out.loc[te, f"{arch}_{f}_seenp"] = s
        out.loc[te, "fold_seen"] = k
        out.loc[te, "n_purged"] = int((~keep).sum())
        # history: the drug's rows in the purged training fold
        out.loc[te, "n_hist"] = b.drug.map(ap.drug.value_counts()).fillna(0).to_numpy()
        print(f"  seen fold {k}: purged {int((~keep).sum())} twin rows from training", flush=True)

    assert out[MODELS].notna().all().all()
    out["drug_seenfold"] = out.drug + "#" + out.fold_seen.astype(int).astype(str)
    assert out.groupby("drug_seenfold").n_hist.nunique().eq(1).all()
    return out


def check_reproduction(oof: pd.DataFrame, r: int) -> None:
    path = UCV / "oof_full.parquet"
    if not path.exists():
        print("  reproduction check skipped (no unseen_drug_cv/oof_full.parquet)")
        return
    ref = pd.read_parquet(path)
    ref = ref[ref.repeat == r].reset_index(drop=True)
    if ref.empty:
        print(f"  reproduction check skipped (repeat {r} not in oof_full.parquet)")
        return
    assert (ref.candidate_id.to_numpy() == oof.candidate_id.to_numpy()).all(), "row order differs"
    errs = {}
    for src, dst in REPRO_COLS.items():
        errs[dst] = float(np.abs(ref[src].to_numpy(float) - oof[dst].to_numpy(float)).max())
        assert errs[dst] < 1e-9, f"{dst} does not reproduce unseen_drug_cv {src} ({errs[dst]})"
    print(f"  reproduction check: xgb/prior/folds match unseen_drug_cv repeat {r} (max abs diff "
          f"{max(errs.values()):.1e})", flush=True)


# ---------------------------------------------------------------- evaluation

def add_scores(stats: pd.DataFrame, models) -> pd.DataFrame:
    for m in models:
        stats[f"s:{m}"] = stats[f"conc:{m}"] + 0.5 * stats[f"tie:{m}"]
    return stats


def make_fn(models, deltas):
    scols = [f"s:{m}" for m in models]

    def fn(s):
        pairs = s.pairs.to_numpy(float)
        S = s[scols].to_numpy(float)
        pooled = S.sum(0) / pairs.sum()
        macro = (S / pairs[:, None]).mean(0)
        a, mc = dict(zip(models, pooled)), dict(zip(models, macro))
        res = {**a, **{f"macro:{m}": v for m, v in mc.items()}}
        for x, y in deltas:
            res[f"{x}-{y}"] = a[x] - a[y]
            res[f"macro:{x}-{y}"] = mc[x] - mc[y]
        return res

    return fn


def score_stats(stats, models, deltas, r, subset, basis, extra=None) -> list:
    fn = make_fn(models, deltas)
    pt, ci = fn(stats), cluster_bootstrap(stats, fn)
    rows = [{"repeat": r, "subset": subset, "basis": basis, "metric": k, "auc": v, "ci_lo": ci[k][0],
             "ci_hi": ci[k][1], "n_drugs": len(stats), "n_pairs": int(stats.pairs.sum()), **(extra or {})}
            for k, v in pt.items()]
    pairs = stats.pairs.sum()
    rows += [{"repeat": r, "subset": subset, "basis": basis, "metric": f"tie_rate:{m}",
              "auc": float(stats[f"tie:{m}"].sum() / pairs), "ci_lo": np.nan, "ci_hi": np.nan,
              "n_drugs": len(stats), "n_pairs": int(pairs), **(extra or {})} for m in models]
    return rows


def evaluate(oof, r, subset) -> list:
    rows = []
    st = add_scores(ucv.drug_stats(oof, UNSEEN, "drug"), UNSEEN)
    rows += score_stats(st, UNSEEN, DELTAS_ALL, r, subset, "all")
    st = add_scores(ucv.drug_stats(oof, MODELS, "drug_seenfold"), MODELS)
    rows += score_stats(st, MODELS, DELTAS_PAIRED, r, subset, "paired")
    return rows


def group_stats(oof) -> pd.DataFrame:
    """Per (drug x seen fold) comparison counts on the paired basis, with n_hist and the real drug id."""
    st = ucv.per_drug_stats(oof.assign(drug=oof.drug_seenfold), MODELS)
    meta = oof.drop_duplicates("drug_seenfold").set_index("drug_seenfold")
    st["group"] = st.drug
    st["n_hist"] = st.group.map(meta.n_hist)
    st["drug"] = st.group.map(meta.drug)
    return add_scores(st, MODELS)


def strata(oof, r) -> list:
    g = group_stats(oof)
    seen_models = [f"{a}_{f}_{d}" for a in ARCHS for f in FEATS for d in ("seenp", "seen", "unseen")]
    deltas = [(f"{a}_{f}_seenp", f"{a}_{f}_unseen") for a in ARCHS for f in FEATS]
    cols = ["pairs"] + [f"{c}:{m}" for m in seen_models for c in ("conc", "tie", "s")]
    rows = []
    for lo, hi in BIN_EDGES:
        sub = g[(g.n_hist >= lo) & (g.n_hist <= hi)]
        if sub.empty:
            continue
        per_drug = sub.groupby("drug", as_index=False)[cols].sum()
        rows += score_stats(per_drug, seen_models, deltas, r, "all", "strata",
                            {"bin": bin_label(lo, hi), "bin_lo": lo})
    # descriptive trend: pair-weighted least-squares slope of the per-group gap on log(1 + n_hist)
    def slope_fn(d):
        xs, w = np.log1p(d.n_hist.to_numpy(float)), d.pairs.to_numpy(float)
        res = {}
        for m, u in deltas:
            y = (d[f"s:{m}"] - d[f"s:{u}"]).to_numpy(float) / w
            xm = np.average(xs, weights=w)
            res[f"slope:{m}-{u}"] = float(np.sum(w * (xs - xm) * (y - np.average(y, weights=w)))
                                          / np.sum(w * (xs - xm) ** 2))
        return res

    pt, ci = slope_fn(g), cluster_bootstrap_rows(g.reset_index(drop=True), slope_fn)
    rows += [{"repeat": r, "subset": "all", "basis": "slope", "metric": k, "auc": v, "ci_lo": ci[k][0],
              "ci_hi": ci[k][1], "n_drugs": g.drug.nunique(), "n_pairs": int(g.pairs.sum())}
             for k, v in pt.items()]
    return rows


def summarize(res: pd.DataFrame, keys) -> pd.DataFrame:
    summ = (res.groupby(keys, sort=False, dropna=False)
            .agg(median=("auc", "median"), min=("auc", "min"), max=("auc", "max"),
                 median_ci_lo=("ci_lo", "median"), median_ci_hi=("ci_hi", "median"),
                 ci_excludes_0_pos=("ci_lo", lambda s: int((s > 0).sum())),
                 ci_excludes_0_neg=("ci_hi", lambda s: int((s < 0).sum())),
                 n_drugs=("n_drugs", "median"), n_pairs=("n_pairs", "median"), repeats=("repeat", "nunique"))
            .reset_index())
    is_delta = summ.metric.str.contains("-") | summ.metric.str.startswith("slope:")  # model names use "_" only
    summ.loc[~is_delta, ["ci_excludes_0_pos", "ci_excludes_0_neg"]] = np.nan
    return summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--repeats", type=int, default=10)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    repeats, tag = (1, "smoke") if args.smoke else (args.repeats, "full")

    df = load_pool()
    print(f"pool: {len(df)} rows, {df.drug.nunique()} drugs, {df.loc[df.mixed == 1, 'drug'].nunique()} mixed; "
          f"{int(df.pair.duplicated(keep=False).sum())} rows share (drug, ICD set) with another row", flush=True)

    rows, srows, oofs = [], [], []
    for r in range(repeats):
        t0 = time.time()
        oof = run_repeat(df, r)
        check_reproduction(oof, r)
        oofs.append(oof)
        rows += evaluate(oof, r, "all")
        rows += evaluate(oof[oof.start_year <= MATURITY_CUT_YEAR], r, "mature")
        srows += strata(oof, r)
        res = {x["metric"]: x for x in rows if x["repeat"] == r and x["subset"] == "all"}
        for f in FEATS:
            print(f"repeat {r} [{f}]: " + "  ".join(
                f"{a} seenp {res[f'{a}_{f}_seenp']['auc']:.3f} unseen {res[f'{a}_{f}_unseen']['auc']:.3f} "
                f"gap {res[f'{a}_{f}_seenp-{a}_{f}_unseen']['auc']:+.3f}" for a in ARCHS), flush=True)
        print(f"  ({time.time() - t0:.0f}s)", flush=True)

    pd.concat(oofs, ignore_index=True).to_parquet(HERE / f"oof_{tag}.parquet", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(HERE / f"results_{tag}.csv", index=False)
    summarize(res, ["subset", "basis", "metric"]).to_csv(HERE / f"summary_{tag}.csv", index=False)
    sres = pd.DataFrame(srows)
    sres.to_csv(HERE / f"strata_results_{tag}.csv", index=False)
    summarize(sres.assign(bin=sres.get("bin"), bin_lo=sres.get("bin_lo")),
              ["basis", "bin_lo", "bin", "metric"]).to_csv(HERE / f"strata_{tag}.csv", index=False)
    print(f"wrote oof_{tag}.parquet, results_{tag}.csv, summary_{tag}.csv, strata_results_{tag}.csv, "
          f"strata_{tag}.csv")


if __name__ == "__main__":
    main()
