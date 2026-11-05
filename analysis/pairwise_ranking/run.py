#!/usr/bin/env python3
"""Does pairwise / combined ranking training improve within-drug approval ranking?

Configs (test set = the 2,637 temporal-test rows of runs/abl_md):
  abl_md      existing XGB binary classifier (read from runs/, not retrained)
  xgb_clf     XGB binary:logistic refit on the drug-grouped split (control)
  xgb_rank    XGBRanker rank:pairwise, qid = drug
  mlp_bce / mlp_pair / mlp_combo   same MLP, weighted BCE / pairwise logistic / BCE + lam*pairwise

All retrained models use the same features and a drug-grouped 15% validation
split (used only for early stopping and for picking lam). Scores are relative
(margins/logits), not probabilities. Pairwise losses get no signal from
single-class drugs; coverage is logged.

Pre-registered rule: a ranking objective "improves within-drug prioritization"
only if (a) its paired delta in within-drug AUROC vs its same-family BCE/clf
counterpart has a 95% drug-cluster CI above 0 and is positive in >=4/5 seeds,
and (b) its delta vs abl_md is not negative. Otherwise: no detectable improvement.

    uv run --group analysis python analysis/pairwise_ranking/run.py [--smoke] [--rebuild]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import data as D  # noqa: E402
from common import (cluster_bootstrap, cluster_bootstrap_rows, eligible,  # noqa: E402
                    load_preds, per_drug_stats, pooled_auc)
from util import val_within_auc  # noqa: E402,F401
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
CONFIGS = ["xgb_clf", "xgb_rank", "mlp_bce", "mlp_pair", "mlp_combo"]
DELTAS = [("xgb_clf", "abl_md"), ("xgb_rank", "abl_md"), ("mlp_bce", "abl_md"),
          ("mlp_pair", "abl_md"), ("mlp_combo", "abl_md"),
          ("xgb_rank", "xgb_clf"), ("mlp_pair", "mlp_bce"), ("mlp_combo", "mlp_bce")]
METRICS = ["within_auc", "top1", "roc_auc", "pr_auc"]


def rank_mean(cols):
    return np.mean([pd.Series(c).rank().to_numpy() for c in cols], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    sfx = "_smoke" if a.smoke else ""
    seeds = SEEDS[:1] if a.smoke else SEEDS

    d = D.load(a.rebuild)
    cov = D.coverage(d)
    print(cov.to_string(index=False))
    print("rows of single-class drugs (no pairwise signal):",
          (1 - cov.set_index("split")["frac_rows_in_mixed"]).round(3).to_dict())

    # xgboost and torch crash when imported into one process here -> one worker each
    for fam in ("xgb", "mlp"):
        cmd = [sys.executable, str(HERE / "worker.py"), fam, "--seeds", *map(str, seeds)]
        if a.smoke:
            cmd.append("--smoke")
        subprocess.run(cmd, check=True)
    scores = {}
    for fam in ("xgb", "mlp"):
        z = np.load(HERE / f"scores_{fam}{sfx}.npz")
        scores.update({k: z[k] for k in z.files})
    lam_df = pd.read_csv(HERE / f"lambda_selection{sfx}.csv")
    lam = float(lam_df.loc[lam_df["val_within_auc"].idxmax(), "lam"])

    base = load_preds(["abl_md"])
    preds = pd.DataFrame({"example_id": base["example_id"], "label": base["label"],
                          "phase": d["phase"], "drug": base["drug"], "abl_md": base["abl_md"]})
    for cfg in CONFIGS:
        cols = []
        for s in seeds:
            preds[f"{cfg}_s{s}"] = scores[f"{cfg}_s{s}"]
            cols.append(scores[f"{cfg}_s{s}"])
        preds[cfg] = rank_mean(cols)  # rank-average over seeds: scale-free relative score
    pd.concat([pd.read_csv(HERE / f"log_{f}{sfx}.csv") for f in ("xgb", "mlp")]) \
        .to_csv(HERE / f"training_log{sfx}.csv", index=False)
    preds.drop(columns="drug").to_parquet(HERE / f"predictions{sfx}.parquet", index=False)

    # same format as runs/<exp>/predictions.parquet (y_proba = relative score)
    for cfg in CONFIGS:
        out = HERE / f"runs{sfx}" / cfg
        out.mkdir(parents=True, exist_ok=True)
        preds[["example_id", "label", "phase"]].assign(y_proba=preds[cfg].astype(float)) \
            .to_parquet(out / "predictions.parquet", index=False)

    # ---- evaluation. Per-seed columns + seed-mean ("cfg") column, all in one frame.
    names = ["abl_md"] + CONFIGS
    seed_cols = [f"{c}_s{s}" for c in CONFIGS for s in seeds]
    el = eligible(preds)
    st = per_drug_stats(el, names + seed_cols)
    n_drugs, n_pairs = len(st), int(st["pairs"].sum())
    print("eligible drugs", n_drugs, "pairs", n_pairs)

    def seed_avg(stat, cfg):
        """stat(col) averaged over the config's seeds (statistic of the mean-of-seeds, not of ensembled scores)."""
        return float(np.mean([stat(f"{cfg}_s{s}") for s in seeds])) if cfg != "abl_md" else stat("abl_md")

    def within_stats(b):
        out = {}
        for c in names:
            out[f"within_auc:{c}"] = seed_avg(lambda col: pooled_auc(b, col), c)
            out[f"top1:{c}"] = seed_avg(lambda col: float(b[f"hit:{col}"].mean()), c)
        out["random_top1"] = float(b["random_hit"].mean())
        for x, y in DELTAS:
            out[f"d_within_auc:{x}-{y}"] = out[f"within_auc:{x}"] - out[f"within_auc:{y}"]
            out[f"d_top1:{x}-{y}"] = out[f"top1:{x}"] - out[f"top1:{y}"]
        return out

    point = within_stats(st)
    ci = cluster_bootstrap(st, within_stats)

    def global_stats(b):
        out = {}
        for c in names:
            def f(col, fn):
                return fn(b["label"], b[col]) if b["label"].nunique() == 2 else np.nan
            out[f"roc_auc:{c}"] = seed_avg(lambda col: f(col, roc_auc_score), c)
            out[f"pr_auc:{c}"] = seed_avg(lambda col: f(col, average_precision_score), c)
        for x, y in DELTAS:
            out[f"d_roc_auc:{x}-{y}"] = out[f"roc_auc:{x}"] - out[f"roc_auc:{y}"]
            out[f"d_pr_auc:{x}-{y}"] = out[f"pr_auc:{x}"] - out[f"pr_auc:{y}"]
        return out

    gpoint = global_stats(preds)
    gci = cluster_bootstrap_rows(preds, global_stats)
    point.update(gpoint)
    ci.update(gci)

    rows = []
    for c in names:
        sd = {}
        if c != "abl_md":
            for m, fn in (("within_auc", lambda col: pooled_auc(st, col)),
                          ("top1", lambda col: float(st[f"hit:{col}"].mean())),
                          ("roc_auc", lambda col: roc_auc_score(preds["label"], preds[col])),
                          ("pr_auc", lambda col: average_precision_score(preds["label"], preds[col]))):
                sd[m] = float(np.std([fn(f"{c}_s{s}") for s in seeds]))
        r = {"config": c}
        for m in METRICS:
            r[m], r[f"{m}_lo"], r[f"{m}_hi"] = point[f"{m}:{c}"], *ci[f"{m}:{c}"]
            r[f"{m}_seed_sd"] = sd.get(m, np.nan)
        rows.append(r)
    res = pd.DataFrame(rows)
    res.attrs["random_top1"] = point["random_top1"]
    res.to_csv(HERE / f"results{sfx}.csv", index=False)

    drows = []
    for x, y in DELTAS:
        r = {"delta": f"{x} - {y}"}
        for m in METRICS:
            k = f"d_{m}:{x}-{y}"
            r[m], r[f"{m}_lo"], r[f"{m}_hi"] = point[k], *ci[k]
        # seeds where x beats y on within-drug AUC
        wy = (pooled_auc(st, y) if y == "abl_md" else
              [pooled_auc(st, f"{y}_s{s}") for s in seeds])
        wx = [pooled_auc(st, f"{x}_s{s}") for s in seeds]
        r["seeds_better_within_auc"] = (int(sum(v > wy for v in wx)) if y == "abl_md" else
                                        int(sum(u > v for u, v in zip(wx, wy))))
        r["n_seeds"] = len(seeds)
        drows.append(r)
    dl = pd.DataFrame(drows)
    dl.to_csv(HERE / f"deltas{sfx}.csv", index=False)

    f3 = lambda v, lo, hi: f"{v:.3f} [{lo:.3f}, {hi:.3f}]"
    lines = [f"Test: {len(preds)} rows; within-drug/top-1 on {n_drugs} eligible drugs, {n_pairs} pairs "
             f"(random top-1 = {point['random_top1']:.3f}). Seeds: {len(seeds)}; lam(combo)={lam}.", "",
             "| config | within-drug AUROC | top-1 hit | ROC-AUC | PR-AUC |", "|---|---|---|---|---|"]
    for _, r in res.iterrows():
        lines.append(f"| {r['config']} | " + " | ".join(
            f3(r[m], r[f'{m}_lo'], r[f'{m}_hi']) for m in METRICS) + " |")
    lines += ["", "Paired differences (drug-cluster bootstrap 95% CI):", "",
              "| Δ | within-drug AUROC | top-1 hit | ROC-AUC | PR-AUC | seeds better (within) |",
              "|---|---|---|---|---|---|"]
    for _, r in dl.iterrows():
        lines.append(f"| {r['delta']} | " + " | ".join(
            f"{r[m]:+.3f} [{r[f'{m}_lo']:+.3f}, {r[f'{m}_hi']:+.3f}]" for m in METRICS)
            + f" | {r['seeds_better_within_auc']}/{r['n_seeds']} |")
    lines += ["", "Training coverage (pairwise losses use only mixed-label drugs):", "",
              "| " + " | ".join(cov.columns) + " |", "|" + "---|" * len(cov.columns)]
    for _, r in cov.iterrows():
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    (HERE / f"results_table{sfx}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
