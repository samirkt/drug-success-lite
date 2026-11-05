#!/usr/bin/env python3
"""compact.py with no per-model selection: every model uses A's hyperparameters (depth 6, colsample 0.6).

    PYTHONPATH=analysis/txgnn_fusion_quick:analysis/txgnn_compact DSM_ARTIFACT=repro/models/molecule_disease.pkl \
        uv run python analysis/txgnn_compact/compact_fixed.py

Models: A (= B50, identical, shipped 100-d), B32, C32, C50, plus TxGNN-only T32/T50 (the TxGNN columns of C32/C50). Same blocks, rows, seeds and bootstrap as compact.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import compact as cp
import fusion as fu
from common import eligible, per_drug_stats

xe, HERE = fu.xe, cp.HERE
DEPTH, CS = 6, 0.6
MODELS = ["A", "B32", "C32", "C50", "T32", "T50", "T_raw", "C_raw"]
PAIRS = [("B32", "A"), ("C32", "B32"), ("C32", "A"), ("C50", "A"), ("T32", "B32"), ("T50", "A"), ("C32", "T32"), ("C50", "T50"),
         ("T_raw", "T50"), ("C_raw", "A"), ("C_raw", "T_raw")]
NAMES = {"roc": "ROC-AUC", "pr": "PR-AUC", "wd": "within-drug", "top1": "top-1"}


def main() -> None:
    rows, train, test = fu.load()
    y, groups, drugs = train.label.values, train.drug.values, train.drug.values
    X = cp.blocks(rows, train, test)
    X["T32"] = (X["C32"][0][:, 64:], X["C32"][1][:, 64:])      # TxGNN drug + disease PCA only
    X["T50"] = (X["C50"][0][:, 100:], X["C50"][1][:, 100:])
    assert X["T32"][0].shape[1] == 64 and X["T50"][0].shape[1] == 100
    z = np.load(fu.TC / "cache" / "emb_strong.npz")      # raw 512-d TxGNN drug + disease, no PCA (as fusion.blocks)
    dv, nv = dict(zip(z["drug_ids"], z["drug"])), dict(zip(z["dis_ids"], z["dis"]))
    raw = [np.hstack([np.stack([dv[x] for x in d.tx_drug]),
                      np.stack([np.mean([nv[n] for n in q.split("|")], axis=0) for q in d.tx_nodes])]).astype(np.float32)
           for d in (train, test)]
    X["T_raw"] = tuple(raw)
    X["C_raw"] = tuple(np.hstack([X["A"][i], raw[i]]) for i in (0, 1))
    assert X["T_raw"][0].shape[1] == 1024 and X["C_raw"][0].shape[1] == 1124
    scores, fit = test[["drug", "icd_key", "label"]].copy(), {}
    for m in MODELS:
        Xtr, Xte = X[m]
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(3).split(Xtr, y, groups):
            oof[te] = xe.fit_predict(Xtr[tr], y[tr], groups[tr], Xtr[te], DEPTH, CS, 0)
        both = np.mean([xe.fit_predict(Xtr, y, groups, np.vstack([Xtr, Xte]), DEPTH, CS, s) for s in xe.SEEDS], axis=0)
        scores[m] = both[len(y):]
        fit[m] = (roc_auc_score(y, both[:len(y)]), roc_auc_score(y, oof))
        print(m, "width", Xtr.shape[1], "train/CV ROC %.3f/%.3f" % fit[m], flush=True)
    d = np.abs(pd.read_csv(fu.TC / "xgb_scores.csv")["xgb_own"].values - scores["A"].values).max()
    print(f"A vs xgb_own: max abs diff {d:.2e}")
    assert d < 1e-4
    scores.to_csv(HERE / "scores_fixed.csv", index=False)

    fu.MODELS = MODELS
    stats = per_drug_stats(eligible(scores), MODELS).set_index("drug")
    drug_u = np.array(sorted(scores.drug.unique()))
    d_idx = pd.Series(np.arange(len(drug_u)), index=drug_u)
    row_d, el_d = d_idx[scores.drug].values, d_idx[stats.index].values
    S, yv = {m: scores[m].values for m in MODELS}, scores.label.values.astype(int)
    point = fu.metrics_weighted(yv, S, np.ones(len(yv)), stats, np.ones(len(stats)))
    rng, boot = np.random.default_rng(fu.SEED), {k: [] for k in point}
    for _ in range(fu.N_BOOT):
        c = np.bincount(rng.integers(0, len(drug_u), len(drug_u)), minlength=len(drug_u)).astype(float)
        for k, v in fu.metrics_weighted(yv, S, c[row_d], stats, c[el_d]).items():
            boot[k].append(v)

    def cell(k, m, b=None, sign=False):
        v = np.array(boot[f"{k}:{m}"]) - (np.array(boot[f"{k}:{b}"]) if b else 0)
        lo, hi = np.quantile(v, [0.025, 0.975])
        p = point[f"{k}:{m}"] - (point[f"{k}:{b}"] if b else 0)
        return f"{p:+.3f} [{lo:+.3f}, {hi:+.3f}]" if sign else f"{p:.3f} [{lo:.3f}, {hi:.3f}]"

    L = [f"All models: depth {DEPTH}, colsample {CS}, 5 seeds. {len(scores)} test pairs / {scores.drug.nunique()} drugs; "
         f"within-drug set {len(stats)} drugs. 95% CIs: {fu.N_BOOT} paired drug-cluster bootstrap resamples.", "",
         "| model | features | " + " | ".join(NAMES.values()) + " | train ROC | CV ROC |", "|---|---|" + "---|" * (len(NAMES) + 2)]
    desc = {"A": "ours, 100 (= B50)", "B32": "ours PCA-32, 64", "C32": "B32 + TxGNN PCA-32, 128", "C50": "A + TxGNN PCA-50, 200", "T32": "TxGNN only PCA-32, 64", "T50": "TxGNN only PCA-50, 100",
            "T_raw": "TxGNN only, raw 512+512, 1024", "C_raw": "A + TxGNN raw, 1124"}
    for m in MODELS:
        L.append(f"| {m} | {desc[m]} | " + " | ".join(cell(k, m) for k in NAMES) + f" | {fit[m][0]:.3f} | {fit[m][1]:.3f} |")
    L += ["", "| difference | " + " | ".join(NAMES.values()) + " |", "|---|" + "---|" * len(NAMES)]
    for m, b in PAIRS:
        L.append(f"| {m} - {b} | " + " | ".join(cell(k, m, b, True) for k in NAMES) + " |")
    (HERE / "results_fixed.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
