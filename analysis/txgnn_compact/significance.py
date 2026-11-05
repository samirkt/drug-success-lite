#!/usr/bin/env python3
"""Significance of each model's gap to baseline A, from scores_fixed.csv (no retraining).

Paired drug-cluster bootstrap (B resamples, one drug resample shared by all models). Two-sided p = 2*min(P(d<=0), P(d>=0))
with +1 smoothing; Holm correction over all (model x metric) tests and within each metric.

    PYTHONPATH=analysis/txgnn_fusion_quick:analysis/txgnn_compact DSM_ARTIFACT=repro/models/molecule_disease.pkl \
        uv run python analysis/txgnn_compact/significance.py
"""
import numpy as np
import pandas as pd

import fusion as fu
from common import eligible, per_drug_stats

B, BASE = 5000, "A"
NAMES = {"roc": "ROC-AUC", "pr": "PR-AUC", "wd": "within-drug", "top1": "top-1"}
HERE = fu.Path(__file__).resolve().parent


def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def main():
    s = pd.read_csv(HERE / "scores_fixed.csv")
    models = [c for c in s.columns if c not in ("drug", "icd_key", "label")]
    others = [m for m in models if m != BASE]
    fu.MODELS = models
    stats = per_drug_stats(eligible(s), models).set_index("drug")
    drug_u = np.array(sorted(s.drug.unique())); d_idx = pd.Series(np.arange(len(drug_u)), index=drug_u)
    row_d, el_d = d_idx[s.drug].values, d_idx[stats.index].values
    S, y = {m: s[m].values for m in models}, s.label.values.astype(int)
    point = fu.metrics_weighted(y, S, np.ones(len(y)), stats, np.ones(len(stats)))
    rng, boot = np.random.default_rng(fu.SEED), {k: [] for k in point}
    for _ in range(B):
        c = np.bincount(rng.integers(0, len(drug_u), len(drug_u)), minlength=len(drug_u)).astype(float)
        for k, v in fu.metrics_weighted(y, S, c[row_d], stats, c[el_d]).items():
            boot[k].append(v)
    recs = []
    for m in others:
        for k in NAMES:
            d = np.array(boot[f"{k}:{m}"]) - np.array(boot[f"{k}:{BASE}"])
            p = min(1.0, 2 * min((d <= 0).sum() + 1, (d >= 0).sum() + 1) / (B + 1))
            recs.append({"model": m, "metric": k, "diff": point[f"{k}:{m}"] - point[f"{k}:{BASE}"],
                         "lo": np.quantile(d, .025), "hi": np.quantile(d, .975), "p": p})
    r = pd.DataFrame(recs)
    r["p_holm_all"] = holm(r.p.values)
    r["p_holm_metric"] = r.groupby("metric").p.transform(lambda x: pd.Series(holm(x.values), index=x.index))
    r.to_csv(HERE / "significance.csv", index=False)

    def star(p): return "*" if p < 0.05 else ""
    L = [f"Gap to baseline A (model - A). Paired drug-cluster bootstrap, {B} resamples. Each cell: diff [95% CI], raw p / Holm p "
         f"(Holm over all {len(r)} tests). * = Holm p < 0.05.", "",
         "| model | " + " | ".join(NAMES.values()) + " |", "|---|" + "---|" * len(NAMES)]
    for m in others:
        cells = []
        for k in NAMES:
            x = r[(r.model == m) & (r.metric == k)].iloc[0]
            cells.append(f"{x['diff']:+.3f} [{x.lo:+.3f}, {x.hi:+.3f}] p={x.p:.3f} / {x.p_holm_all:.3f}{star(x.p_holm_all)}")
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    (HERE / "significance.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("\nraw p<0.05:", int((r.p < .05).sum()), "| Holm(all) p<0.05:", int((r.p_holm_all < .05).sum()),
          "| Holm(within metric) p<0.05:", int((r.p_holm_metric < .05).sum()))
    print(r[r.p_holm_all < .05][["model", "metric", "diff", "p", "p_holm_all", "p_holm_metric"]].to_string(index=False))


main()
