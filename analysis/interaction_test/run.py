#!/usr/bin/env python3
"""Drug x disease interaction test — additive vs interactive models.

Hypothesis: models learn general drug propensity but not which diseases a given
drug succeeds in. Test: identical features/splits, with and without molecule x
disease interactions; compare overall AUC vs within-drug AUC, for seen drugs
(temporal split) and unseen drugs (drug-grouped CV).

    uv run python analysis/interaction_test/run.py            # full
    uv run python analysis/interaction_test/run.py --smoke    # quick check

Trains models (unlike the other post-hoc analyses). Writes predictions.parquet,
results.csv (per model) and deltas.csv (interactive - additive) here.
Pre-registered criterion: within-drug delta CI excludes 0 and >= ~0.03 while
overall delta < ~0.01.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import (DATASET, cluster_bootstrap, cluster_bootstrap_rows,  # noqa: E402
                    eligible, per_drug_stats, pooled_auc)
import models as M  # noqa: E402

PAIRS = {"xgb": ("xgb_add", "xgb_int"), "lr": ("lr_add", "lr_int")}
COLS = ["example_id", "label", "split", "smiles", "icd_codes"]


def load(smoke: bool, seed: int = 0) -> pd.DataFrame:
    df = pd.read_parquet(DATASET, columns=COLS).reset_index(drop=True)
    df["example_id"] = df["example_id"].astype(str)
    df["drug"] = df["example_id"].str.split("__").str[0]
    df["label"] = df["label"].astype(int)
    if smoke:
        keep = np.random.default_rng(seed).choice(df["drug"].unique(),
                                                  size=len(df["drug"].unique()) // 5, replace=False)
        df = df[df["drug"].isin(keep)].reset_index(drop=True)
    return df


def run_scenario(df, mol, train_idx, test_idx, *, seed, n_est, permute=False, check=False):
    tr, te = df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)
    if permute:  # null: break the drug-disease-label link, keep drug rates
        rng = np.random.default_rng(seed + 1000)
        tr = tr.copy()
        tr["label"] = tr.groupby("drug")["label"].transform(lambda s: rng.permutation(s.to_numpy()))
    out = M.fit_predict(tr, te, mol[train_idx], mol[test_idx], seed=seed,
                        n_estimators=n_est, keep_models=check)
    if check:
        clf, Mte, Dte = out.pop("_xgb_add")
        print(f"  additivity check (max |margin interaction|, should be ~0): "
              f"{M.additivity_check(clf, Mte, Dte):.2e}")
    return te, out


def evaluate(name, frame, models, reps, n_boot, rows, drows):
    """frame: example_id, drug, label, score cols '<model>|<rep>'. Appends result rows."""
    sc = lambda m: [f"{m}|{r}" for r in reps]  # noqa: E731
    all_cols = [c for m in models for c in sc(m)]
    el = eligible(frame)
    if el["drug"].nunique() < 5:
        return
    stats = per_drug_stats(el, all_cols)
    stats["n"] = stats["drug"].map(el.groupby("drug").size())

    def within(s, m):
        return float(np.mean([pooled_auc(s, c) for c in sc(m)]))

    def macro(s, m):
        a = [((s[f"conc:{c}"] + 0.5 * s[f"tie:{c}"]) / s["pairs"]).mean() for c in sc(m)]
        return float(np.mean(a))

    def sfn(s):
        d = {f"w:{m}": within(s, m) for m in models}
        for a, b in PAIRS.values():
            d[f"dw:{a}"] = within(s, b) - within(s, a)
        return d

    wp, wci = sfn(stats), cluster_bootstrap(stats, sfn, n_boot=n_boot)

    def ofn(d):
        o = {f"o:{m}": np.mean([roc_auc_score(d["label"], d[c]) for c in sc(m)]) for m in models}
        for a, b in PAIRS.values():
            o[f"do:{a}"] = o[f"o:{b}"] - o[f"o:{a}"]
        return o

    op, oci = ofn(frame), cluster_bootstrap_rows(frame, ofn, n_boot=max(n_boot // 4, 20))
    base = dict(scenario=name, n_rows=len(frame), n_drugs_eligible=len(stats),
                n_pairs=int(stats["pairs"].sum()))
    for m in models:
        rows.append({**base, "model": m, "overall_auc": op[f"o:{m}"],
                     "overall_pr": float(np.mean([average_precision_score(frame["label"], frame[c])
                                                  for c in sc(m)])),
                     "within_auc": wp[f"w:{m}"], "within_lo": wci[f"w:{m}"][0],
                     "within_hi": wci[f"w:{m}"][1], "within_macro": macro(stats, m)})
    for fam, (a, b) in PAIRS.items():
        per_a = np.mean([(s_b := (stats[f"conc:{cb}"] + .5 * stats[f"tie:{cb}"]) / stats["pairs"])
                         .gt((stats[f"conc:{ca}"] + .5 * stats[f"tie:{ca}"]) / stats["pairs"]).mean()
                         for ca, cb in zip(sc(a), sc(b))])
        drows.append({**base, "family": fam,
                      "d_within": wp[f"dw:{a}"], "d_within_lo": wci[f"dw:{a}"][0],
                      "d_within_hi": wci[f"dw:{a}"][1],
                      "d_overall": op[f"do:{a}"], "d_overall_lo": oci[f"do:{a}"][0],
                      "d_overall_hi": oci[f"do:{a}"][1], "frac_drugs_int_gt_add": float(per_a)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reps", type=int, default=3, help="repeats of drug-grouped CV")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    n_est = 150 if args.smoke else 1000
    n_boot = 40 if args.smoke else args.n_boot
    reps = 1 if args.smoke else args.reps

    t0 = time.time()
    df = load(args.smoke)
    print(f"{len(df)} rows, {df['drug'].nunique()} drugs; fingerprinting...")
    mol = M.molecule_matrix(df)
    models, rows, drows, preds = list(M.ALL_MODELS), [], [], []

    # ── A. temporal split (seen-drug regime) + permutation null ─────────────
    tr_idx = np.where(df["split"].isin(["train", "valid"]))[0]
    te_idx = np.where(df["split"] == "test")[0]
    train_drugs = set(df.iloc[tr_idx]["drug"])
    for tag, perm in (("A_temporal", False), ("A_temporal_permuted_null", True)):
        print(f"[{tag}] training ({time.time() - t0:.0f}s)")
        te, out = run_scenario(df, mol, tr_idx, te_idx, seed=0, n_est=n_est,
                               permute=perm, check=not perm)
        frame = te[["example_id", "drug", "label"]].copy()
        for m in models:
            frame[f"{m}|0"] = out[m]
            preds.append(frame[["example_id", "label"]].assign(scenario=tag, rep=0, model=m, score=out[m]))
        subsets = {"all": frame,
                   "seen_drugs": frame[frame["drug"].isin(train_drugs)],
                   "unseen_drugs": frame[~frame["drug"].isin(train_drugs)]}
        for sname, sub in subsets.items():
            evaluate(f"{tag}/{sname}", sub.reset_index(drop=True), models, [0], n_boot, rows, drows)

    # ── B. drug-grouped K-fold CV (unseen-drug regime) ──────────────────────
    from sklearn.model_selection import GroupKFold
    frame = df[["example_id", "drug", "label"]].copy()
    ud = df["drug"].unique()
    for r in range(reps):
        rng = np.random.default_rng(r)
        fold_of = dict(zip(ud, rng.permutation(len(ud)) % args.folds))
        fold = df["drug"].map(fold_of).to_numpy()
        for m in models:
            frame[f"{m}|{r}"] = np.nan
        for k in range(args.folds):
            print(f"[B_drug_grouped_cv] rep {r} fold {k} ({time.time() - t0:.0f}s)")
            te, out = run_scenario(df, mol, np.where(fold != k)[0], np.where(fold == k)[0],
                                   seed=r, n_est=n_est)
            for m in models:
                frame.loc[np.where(fold == k)[0], f"{m}|{r}"] = out[m]
        for m in models:
            preds.append(frame[["example_id", "label"]].assign(
                scenario="B_drug_grouped_cv", rep=r, model=m, score=frame[f"{m}|{r}"]))
    evaluate("B_drug_grouped_cv", frame, models, list(range(reps)), n_boot, rows, drows)

    res, dres = pd.DataFrame(rows), pd.DataFrame(drows)
    suffix = "_smoke" if args.smoke else ""
    res.to_csv(HERE / f"results{suffix}.csv", index=False)
    dres.to_csv(HERE / f"deltas{suffix}.csv", index=False)
    pd.concat(preds).to_parquet(HERE / f"predictions{suffix}.parquet", index=False)
    pd.set_option("display.width", 200)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print()
    print(dres.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
