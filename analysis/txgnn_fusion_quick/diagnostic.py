#!/usr/bin/env python3
"""Diagnostic for fusion.py: is the B/C drop from TxGNN content, or from added dimensionality / hyperparameter choice?

    uv run python analysis/txgnn_fusion_quick/diagnostic.py     # from repo root, ~2-3 min

Adds, on the same rows/pairs/seeds as fusion.py:
  *_fix  B and C refit with A's selected hyperparameters (no per-model selection)
  N*_fix  A + Gaussian-noise columns of the same width as B / C (embeddings replaced by noise), A's hyperparameters
  N*_sel  the same noise models with their own grouped-CV selection (like fusion.py's B / C)
Compares embeddings vs noise of equal width, paired drug-cluster bootstrap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import fusion as fu
from common import eligible, per_drug_stats

xe = fu.xe


def main() -> None:
    rows, train, test = fu.load()
    y, groups, drugs = train.label.values, train.drug.values, train.drug.values
    X = fu.blocks(rows, train, test)
    old = pd.read_csv(fu.HERE / "scores.csv")
    cv = pd.read_csv(fu.HERE / "cv.csv")
    a = cv[cv.features == "A"].sort_values("cv_within_drug_auc").iloc[-1]
    depth, cs = int(a.max_depth), float(a.colsample)
    print(f"A's hyperparameters: depth={depth} colsample={cs}", flush=True)

    rng = np.random.default_rng(0)
    nz = rng.normal(size=(len(train) + len(test), 1536)).astype(np.float32)
    noise = {"NB": (np.hstack([X["A"][0], nz[:len(train), :1024]]), np.hstack([X["A"][1], nz[len(train):, :1024]])),
             "NC": (np.hstack([X["A"][0], nz[:len(train)]]), np.hstack([X["A"][1], nz[len(train):]]))}

    scores = test[["drug", "icd_key", "label"]].copy()
    scores["A"], scores["B_sel"], scores["C_sel"] = old["A"], old["B"], old["C"]   # fusion.py results
    fixed = {"B_fix": X["B"], "C_fix": X["C"], "NB_fix": noise["NB"], "NC_fix": noise["NC"]}
    for name, (Xtr, Xte) in fixed.items():
        scores[name] = np.mean([xe.fit_predict(Xtr, y, groups, Xte, depth, cs, s) for s in xe.SEEDS], axis=0)
        print(f"{name} done", flush=True)
    log = []
    for name in ("NB", "NC"):
        Xtr, Xte = noise[name]
        d, c = xe.select(Xtr, y, groups, drugs, name, log)
        scores[f"{name}_sel"] = np.mean([xe.fit_predict(Xtr, y, groups, Xte, d, c, s) for s in xe.SEEDS], axis=0)
        print(f"{name}_sel: depth={d} colsample={c}", flush=True)
    scores.to_csv(fu.HERE / "diag_scores.csv", index=False)

    models = [c for c in scores.columns if c not in ("drug", "icd_key", "label")]
    fu.MODELS = models
    stats = per_drug_stats(eligible(scores), models).set_index("drug")
    drug_u = np.array(sorted(scores.drug.unique()))
    d_idx = pd.Series(np.arange(len(drug_u)), index=drug_u)
    row_d, el_d = d_idx[scores.drug].values, d_idx[stats.index].values
    S = {m: scores[m].values for m in models}
    yv = scores.label.values.astype(int)
    point = fu.metrics_weighted(yv, S, np.ones(len(yv)), stats, np.ones(len(stats)))
    brng = np.random.default_rng(fu.SEED)
    boot = {k: [] for k in point}
    for _ in range(fu.N_BOOT):
        counts = np.bincount(brng.integers(0, len(drug_u), len(drug_u)), minlength=len(drug_u)).astype(float)
        w = counts[row_d]
        for k, v in fu.metrics_weighted(yv, S, w, stats, counts[el_d]).items():
            boot[k].append(v)

    pairs = [("B_sel", "A"), ("C_sel", "A"), ("B_fix", "A"), ("C_fix", "A"), ("NB_fix", "A"), ("NC_fix", "A"),
             ("NB_sel", "A"), ("NC_sel", "A"), ("B_fix", "NB_fix"), ("C_fix", "NC_fix"), ("B_sel", "NB_sel"), ("C_sel", "NC_sel")]
    names = {"roc": "ROC", "pr": "PR", "wd": "within-drug", "top1": "top-1"}
    lines = ["| comparison | " + " | ".join(names.values()) + " |", "|---|" + "---|" * len(names)]
    for m, b in pairs:
        cells = []
        for k in names:
            d = np.array(boot[f"{k}:{m}"]) - np.array(boot[f"{k}:{b}"])
            lo, hi = np.quantile(d, [0.025, 0.975])
            cells.append(f"{point[f'{k}:{m}'] - point[f'{k}:{b}']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        lines.append(f"| {m} - {b} | " + " | ".join(cells) + " |")
    lines += ["", "Levels: " + ", ".join(f"{m} ROC {point[f'roc:{m}']:.3f} / within-drug {point[f'wd:{m}']:.3f}" for m in models)]
    (fu.HERE / "diagnostic_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
