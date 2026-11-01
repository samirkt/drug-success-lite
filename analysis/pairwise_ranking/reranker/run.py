#!/usr/bin/env python3
"""Does a lightweight pairwise reranker improve within-drug ordering of the abl_md classifier?

score = logit(abl_md p) + w . z, z = the 50 standardized disease-SVD features, w fit on
within-drug (approved, failed) pairs with an L2-penalized pairwise logistic loss. The
baseline coefficient is fixed at 1, so w = 0 reproduces abl_md's ranking exactly.
Training scores for the reranker are drug-grouped out-of-fold (oof.py); validation
drugs are split off before any base model is fit and scored by a separate model.
lambda is chosen on validation within-drug AUROC only; test labels are never touched.

OUTPUT: `rerank_score` is a RELATIVE ordering score, NOT a calibrated probability. It is
kept apart from `y_proba` (the unchanged abl_md probability) in predictions.parquet.

Pre-registered decision rule: a meaningful, reproducible improvement requires
paired delta in pooled within-drug AUROC >= +0.01, its drug-cluster 95% CI excluding 0,
positive in >= 4/5 seeds, and no significant decline in top-1 hit rate or ROC-AUC.
Otherwise report a negative result and stop.

    .venv/bin/python analysis/pairwise_ranking/reranker/run.py [--smoke] [--rebuild]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import oof as O  # noqa: E402
import reranker as R  # noqa: E402
from common import (cluster_bootstrap, cluster_bootstrap_rows, eligible,  # noqa: E402
                    load_preds, per_drug_stats, pooled_auc)
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
LAMBDAS = [np.inf, 1e-1, 1e-2, 1e-3, 1e-4]   # inf == w = 0 (baseline)
MIN_DELTA = 0.01
NOTE = ("rerank_score is a relative ordering score, NOT a calibrated probability; "
        "y_proba is the unchanged abl_md probability.")


def within_auc(score, y, drug) -> float:
    df = pd.DataFrame({"drug": drug, "label": y, "s": score})
    st = per_drug_stats(df, ["s"])
    return pooled_auc(st, "s") if len(st) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    sfx = "_smoke" if a.smoke else ""
    seeds, folds = (SEEDS[:1], 2) if a.smoke else (SEEDS, O.N_FOLDS)

    data = O.load_data(a.rebuild)
    base = load_preds(["abl_md"])
    assert (base["example_id"].to_numpy() == data["id_test"]).all(), "test rows not aligned with abl_md"
    base_test = O.logit(base["abl_md"].to_numpy())
    y_tr, d_tr = data["y_train"], data["drug_train"]
    Xd_tr, Xd_te = data["X_train"][:, 50:], data["X_test"][:, 50:]   # disease SVD block only

    preds = pd.DataFrame({"example_id": base["example_id"], "label": base["label"],
                          "phase": data["phase_test"], "drug": base["drug"],
                          "y_proba": base["abl_md"], "abl_md": base["abl_md"]})
    log, grid_rows = [], []
    for s in seeds:
        sd = O.build_seed(data, s, n_folds=folds, rebuild=a.rebuild)
        rt, va = sd["rt_idx"], sd["val_idx"]
        assert not (set(d_tr[rt]) & set(d_tr[va]))
        mu, sig = Xd_tr[rt].mean(0), Xd_tr[rt].std(0) + 1e-8
        Z = lambda X: (X - mu) / sig
        Z_rt, Z_va, Z_te = Z(Xd_tr[rt]), Z(Xd_tr[va]), Z(Xd_te)

        res = []
        for lam in LAMBDAS:
            w = R.fit(sd["oof_rt"], Z_rt, y_tr[rt], d_tr[rt], lam)
            v = within_auc(R.score(sd["base_val"], Z_va, w), y_tr[va], d_tr[va])
            res.append((lam, w, v))
            grid_rows.append({"seed": s, "lam": lam, "val_within_auc": v})
        best = res[0]
        for r in res[1:]:                         # strict > keeps the more-regularized on ties
            if r[2] > best[2]:
                best = r
        lam, w, v = best
        score_te = R.score(base_test, Z_te, w)
        assert np.allclose(R.score(base_test, Z_te, np.zeros_like(w)), base_test)  # w=0 == abl_md
        preds[f"rerank_score_s{s}"] = score_te
        log.append({"seed": s, "lam": lam, "val_within_auc": v, "val_within_auc_w0": res[0][2],
                    "val_gain": v - res[0][2], "w_norm": float(np.linalg.norm(w)),
                    "w_nonneg": int((np.abs(w) > 0.01).sum()),
                    "oof_rt_within_auc": within_auc(sd["oof_rt"], y_tr[rt], d_tr[rt]),
                    "n_rt_drugs": len(set(d_tr[rt])), "n_val_drugs": len(set(d_tr[va])),
                    "n_pairs_fit": len(R.make_pairs(y_tr[rt], d_tr[rt])[0])})
        print(log[-1], flush=True)
    pd.DataFrame(log).to_csv(HERE / f"seed_log{sfx}.csv", index=False)
    pd.DataFrame(grid_rows).to_csv(HERE / f"lambda_grid{sfx}.csv", index=False)

    cols = [f"rerank_score_s{s}" for s in seeds]
    preds["rerank_score"] = np.mean([preds[c].rank().to_numpy() for c in cols], axis=0)
    out = preds.drop(columns=["drug", "abl_md"])
    import pyarrow as pa, pyarrow.parquet as pq
    tbl = pa.Table.from_pandas(out, preserve_index=False)
    pq.write_table(tbl.replace_schema_metadata({**(tbl.schema.metadata or {}),
                                                b"note": NOTE.encode()}),
                   HERE / f"predictions{sfx}.parquet")

    # ---- evaluation: abl_md vs mean over seeds of the reranked scores
    el = eligible(preds)
    st = per_drug_stats(el, ["abl_md"] + cols)
    print("eligible drugs", len(st), "pairs", int(st["pairs"].sum()))
    avg = lambda f: float(np.mean([f(c) for c in cols]))

    def within_stats(b):
        return {"within_auc:abl_md": pooled_auc(b, "abl_md"),
                "within_auc:rerank": avg(lambda c: pooled_auc(b, c)),
                "top1:abl_md": float(b["hit:abl_md"].mean()),
                "top1:rerank": avg(lambda c: float(b[f"hit:{c}"].mean())),
                "d_within_auc": avg(lambda c: pooled_auc(b, c)) - pooled_auc(b, "abl_md"),
                "d_top1": avg(lambda c: float(b[f"hit:{c}"].mean())) - float(b["hit:abl_md"].mean()),
                "random_top1": float(b["random_hit"].mean())}

    def global_stats(b):
        y = b["label"]
        ok = y.nunique() == 2
        r = {"roc_auc:abl_md": roc_auc_score(y, b["abl_md"]) if ok else np.nan,
             "pr_auc:abl_md": average_precision_score(y, b["abl_md"]) if ok else np.nan,
             "roc_auc:rerank": avg(lambda c: roc_auc_score(y, b[c])) if ok else np.nan,
             "pr_auc:rerank": avg(lambda c: average_precision_score(y, b[c])) if ok else np.nan}
        r["d_roc_auc"] = r["roc_auc:rerank"] - r["roc_auc:abl_md"]
        r["d_pr_auc"] = r["pr_auc:rerank"] - r["pr_auc:abl_md"]
        return r

    pt, ci = within_stats(st), cluster_bootstrap(st, within_stats)
    gp, gci = global_stats(preds), cluster_bootstrap_rows(preds, global_stats)
    pt.update(gp)
    ci.update(gci)
    per_seed = pd.DataFrame({"seed": seeds,
                             "within_auc": [pooled_auc(st, c) for c in cols],
                             "top1": [float(st[f"hit:{c}"].mean()) for c in cols],
                             "roc_auc": [roc_auc_score(preds["label"], preds[c]) for c in cols]})
    per_seed["d_within_auc"] = per_seed["within_auc"] - pooled_auc(st, "abl_md")
    per_seed.to_csv(HERE / f"per_seed{sfx}.csv", index=False)

    rows = [{"metric": m, "abl_md": pt[f"{m}:abl_md"], "abl_md_lo": ci[f"{m}:abl_md"][0],
             "abl_md_hi": ci[f"{m}:abl_md"][1], "rerank": pt[f"{m}:rerank"],
             "rerank_lo": ci[f"{m}:rerank"][0], "rerank_hi": ci[f"{m}:rerank"][1],
             "rerank_seed_sd": float(per_seed[m].std(ddof=0)) if m in per_seed else np.nan}
            for m in ["within_auc", "top1", "roc_auc", "pr_auc"]]
    pd.DataFrame(rows).to_csv(HERE / f"results{sfx}.csv", index=False)
    n_better = int((per_seed["d_within_auc"] > 0).sum())
    drows = [{"metric": m, "delta": pt[f"d_{m}"], "lo": ci[f"d_{m}"][0], "hi": ci[f"d_{m}"][1]}
             for m in ["within_auc", "top1", "roc_auc", "pr_auc"]]
    for r in drows:
        r["seeds_better"] = n_better if r["metric"] == "within_auc" else np.nan
    pd.DataFrame(drows).to_csv(HERE / f"deltas{sfx}.csv", index=False)

    d = {r["metric"]: r for r in drows}
    meaningful = (d["within_auc"]["delta"] >= MIN_DELTA and d["within_auc"]["lo"] > 0
                  and n_better >= 4 and not d["top1"]["hi"] < 0 and not d["roc_auc"]["hi"] < 0)
    verdict = ("MEANINGFUL, REPRODUCIBLE IMPROVEMENT" if meaningful
               else "NO meaningful/reproducible improvement (negative result)")
    f3 = lambda v, lo, hi: f"{v:.3f} [{lo:.3f}, {hi:.3f}]"
    lines = [f"> {NOTE}", "",
             f"Test: {len(preds)} rows; within-drug/top-1 on {len(st)} eligible drugs, "
             f"{int(st['pairs'].sum())} pairs (random top-1 = {pt['random_top1']:.3f}). "
             f"Seeds: {len(seeds)}; folds: {folds}.", "",
             "| metric | abl_md | reranked (mean of seeds) | per-seed SD |", "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['metric']} | {f3(r['abl_md'], r['abl_md_lo'], r['abl_md_hi'])} | "
                     f"{f3(r['rerank'], r['rerank_lo'], r['rerank_hi'])} | "
                     f"{r['rerank_seed_sd']:.4f} |")
    lines += ["", "Paired difference, reranked − abl_md (drug-cluster bootstrap 95% CI):", "",
              "| metric | Δ [95% CI] | seeds better |", "|---|---|---|"]
    for r in drows:
        sb = f"{int(r['seeds_better'])}/{len(seeds)}" if r["metric"] == "within_auc" else ""
        lines.append(f"| {r['metric']} | {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] | {sb} |")
    lines += ["", f"**Verdict (pre-registered rule): {verdict}**", "",
              "Per-seed tuning log:", "",
              "| seed | lambda | val AUROC (w=0 → chosen) | |w| | nonneg w | OOF base within-AUROC |",
              "|---|---|---|---|---|---|"]
    for r in log:
        lines.append(f"| {r['seed']} | {r['lam']} | {r['val_within_auc_w0']:.3f} → {r['val_within_auc']:.3f} | "
                     f"{r['w_norm']:.3f} | {r['w_nonneg']} | {r['oof_rt_within_auc']:.3f} |")
    (HERE / f"results_table{sfx}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
