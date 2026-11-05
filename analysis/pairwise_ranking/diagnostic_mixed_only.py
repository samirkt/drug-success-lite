#!/usr/bin/env python3
"""Diagnostic: how much training data does the pairwise objective actually use?

rank:pairwise gets no gradient from drugs whose training rows are all approved or
all failed. Report that coverage, then refit the XGB *classifier* on only the
mixed-label ("eligible") training drugs and compare it with the ranker and with
the all-rows classifier. Validation set, features, hyperparameters and test
evaluation are unchanged, so the only difference is which training rows are used.

    uv run python analysis/pairwise_ranking/diagnostic_mixed_only.py   (needs run.py first)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import data as D  # noqa: E402
from common import (cluster_bootstrap, eligible, load_preds, per_drug_stats,  # noqa: E402
                    pooled_auc)
from xgb_models import fit_xgb_clf  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]

d = D.load()
cov = D.coverage(d).set_index("split").loc["inner"]
print(f"training drugs: {int(cov['drugs'])}; with both approved and failed: {int(cov['mixed_drugs'])} "
      f"({cov['mixed_drugs'] / cov['drugs']:.1%})")
print(f"training rows: {int(cov['rows'])}; in those drugs: {int(cov['rows_in_mixed'])} ({cov['frac_rows_in_mixed']:.1%})")
print(f"positive-negative pairs available: {int(cov['pairs'])}")

df = pd.DataFrame({"drug": d["drug_inner"], "y": d["y_inner"]})
g = df.groupby("drug")["y"].transform
keep = ((g("max") == 1) & (g("min") == 0)).to_numpy()
sub = {**d, "X_inner": d["X_inner"][keep], "y_inner": d["y_inner"][keep], "drug_inner": d["drug_inner"][keep]}
print(f"subset: {keep.sum()} rows, positive rate {sub['y_inner'].mean():.3f} (all rows: {d['y_inner'].mean():.3f})")

preds = load_preds(["abl_md"])
z = np.load(HERE / "scores_xgb.npz")
for cfg in ("xgb_clf", "xgb_rank"):
    for s in SEEDS:
        preds[f"{cfg}_s{s}"] = z[f"{cfg}_s{s}"]
log = []
for s in SEEDS:
    predict, info = fit_xgb_clf(sub, s)
    preds[f"xgb_clf_mixed_s{s}"] = predict(d["X_test"])
    log.append({"seed": s, **info})
    print("xgb_clf_mixed", s, info, flush=True)

names = ["xgb_clf", "xgb_rank", "xgb_clf_mixed"]
st = per_drug_stats(eligible(preds), [f"{n}_s{s}" for n in names for s in SEEDS])
avg = lambda b, f, n: float(np.mean([f(b, f"{n}_s{s}") for s in SEEDS]))
auc = lambda b, c: pooled_auc(b, c)
top1 = lambda b, c: float(b[f"hit:{c}"].mean())
pairs = [("xgb_rank", "xgb_clf"), ("xgb_rank", "xgb_clf_mixed"), ("xgb_clf_mixed", "xgb_clf")]


def stats(b):
    o = {}
    for n in names:
        o[f"auc:{n}"], o[f"top1:{n}"] = avg(b, auc, n), avg(b, top1, n)
    for x, y in pairs:
        o[f"dauc:{x}-{y}"] = o[f"auc:{x}"] - o[f"auc:{y}"]
        o[f"dtop1:{x}-{y}"] = o[f"top1:{x}"] - o[f"top1:{y}"]
    return o


pt, ci = stats(st), cluster_bootstrap(st, stats)
f = lambda k: f"{pt[k]:+.3f} [{ci[k][0]:+.3f}, {ci[k][1]:+.3f}]"
g3 = lambda k: f"{pt[k]:.3f} [{ci[k][0]:.3f}, {ci[k][1]:.3f}]"
out = ["| config (training rows) | within-drug AUROC | top-1 hit |", "|---|---|---|"]
for n, lab in zip(names, ["xgb_clf (all rows)", "xgb_rank (mixed drugs only, by construction)",
                          "xgb_clf_mixed (mixed drugs only)"]):
    out.append(f"| {lab} | {g3('auc:' + n)} | {g3('top1:' + n)} |")
out += ["", "| Δ (paired, drug-cluster bootstrap) | within-drug AUROC | top-1 hit | seeds better (AUROC) |", "|---|---|---|---|"]
for x, y in pairs:
    nb = sum(pooled_auc(st, f"{x}_s{s}") > pooled_auc(st, f"{y}_s{s}") for s in SEEDS)
    out.append(f"| {x} − {y} | {f(f'dauc:{x}-{y}')} | {f(f'dtop1:{x}-{y}')} | {nb}/{len(SEEDS)} |")
(HERE / "diagnostic_mixed_only.md").write_text("\n".join(out) + "\n")
pd.DataFrame(log).to_csv(HERE / "diagnostic_mixed_only_log.csv", index=False)
print("\n".join(out))
