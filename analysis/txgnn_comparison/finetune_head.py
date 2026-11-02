#!/usr/bin/env python3
"""Stage 4e — fine-tune TxGNN's DistMult indication head on our approval labels (GNN frozen).

    uv run python analysis/txgnn_comparison/finetune_head.py

TxGNN's score is linear in the relation vector w:  score = (h_drug ⊙ z_disease) · w0. With the encoder frozen,
fine-tuning the head is logistic regression on x = h_drug ⊙ mean_{mapped nodes}(z_node) (512 features; the mean
over nodes of the score = the primary aggregation rule), with  logit = x·w + b  and loss
    class-weighted BCE + λ/2 ||w − w_ref||²       (b unpenalized; L-BFGS, analytic gradient)

Variants (all share the same frozen pretrained encoder, so pretrained-vs-scratch tests the pretrained SCORING
VECTOR w0, not encoder pretraining):
  head_strong          strong-masked embeddings, init / regularize toward w0     (primary)
  head_ctrl            unmasked embeddings,      init / regularize toward w0
  head_scratch_strong  strong-masked embeddings, init / regularize toward 0
Zero-shot baselines from the SAME embeddings (w = w0, b = 0): txgnn_w0_strong, txgnn_w0_ctrl.
Leakage diagnostic (no fitting): kg_degree_orig = mean original rev_indication degree of the mapped nodes —
the one KG-derived quantity the prototype step still reads from the unmasked graph.

λ is chosen per variant by 3-fold drug-grouped CV on training rows (pooled within-drug AUC of out-of-fold
predictions); every validation fold must hold >= MIN_ELIGIBLE drugs with both labels. w = w0 is scored on the
same folds. Train/test rows are those of xgb_on_embeddings.py. Writes head_scores.csv and head_cv.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import per_drug_stats, pooled_auc  # noqa: E402

CACHE, OUT, OUT_CV = HERE / "cache", HERE / "head_scores.csv", HERE / "head_cv.csv"
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
MIN_ELIGIBLE = 50
VARIANTS = {"head_strong": ("strong", True), "head_ctrl": ("ctrl", True), "head_scratch_strong": ("strong", False)}


def norm(i) -> str:
    s = str(i)
    return s[:-2] if s.endswith(".0") else s


def fit(X, y, w_ref, lam) -> tuple:
    """Class-weighted logistic regression with an L2 pull toward w_ref; starts at w_ref, b = 0."""
    sw = np.where(y == 1, (y == 0).sum() / max(1, (y == 1).sum()), 1.0)
    sw = sw / sw.sum()

    def f(theta):
        w, b = theta[:-1], theta[-1]
        z = X @ w + b
        loss = np.sum(sw * (np.logaddexp(0.0, z) - y * z)) + 0.5 * lam * np.sum((w - w_ref) ** 2)
        r = sw * (1.0 / (1.0 + np.exp(-z)) - y)
        return loss, np.append(X.T @ r + lam * (w - w_ref), r.sum())

    res = minimize(f, np.append(w_ref, 0.0), jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    assert res.success or "ABNORMAL" not in str(res.message), res.message
    return res.x[:-1], res.x[-1]


def wd_auc(drugs, y, s) -> float:
    return pooled_auc(per_drug_stats(pd.DataFrame({"drug": drugs, "label": y, "s": s}), ["s"]), "s")


def features(df, z):
    dv = dict(zip(z["drug_ids"], z["drug"]))
    zi = {n: i for i, n in enumerate(z["dis_ids"])}
    d = np.stack([dv[x] for x in df.tx_drug]).astype(np.float64)
    nodes = [[zi[norm(n)] for n in s.split("|")] for s in df.tx_nodes]
    e = np.stack([z["dis"][ix].mean(axis=0) for ix in nodes]).astype(np.float64)
    deg = np.array([z["dis_deg_orig"][ix].mean() for ix in nodes], dtype=np.float64)
    return d * e, deg


def main() -> None:
    rows = pd.read_csv(HERE / "xgb_rows.csv", keep_default_na=False)
    pairs = pd.read_csv(HERE / "pairs.csv", keep_default_na=False)
    cov = (rows.tx_drug != "") & (rows.tx_nodes != "")
    train = rows[cov & (rows.split != "test")].reset_index(drop=True)
    test = pairs[(pairs.tx_drug != "") & (pairs.tx_nodes != "")].reset_index(drop=True)
    y, groups = train.label.values.astype(np.float64), train.drug.values
    print(f"train {len(train)} rows / {train.drug.nunique()} drugs (pos {y.mean():.3f});  "
          f"test {len(test)} pairs / {test.drug.nunique()} drugs", flush=True)

    folds = list(GroupKFold(3).split(train, y, groups))
    log = []
    for k, (_, va) in enumerate(folds):
        st = per_drug_stats(pd.DataFrame({"drug": groups[va], "label": y[va], "s": 0.0}), ["s"])
        print(f"fold {k}: {len(va)} rows, {len(st)} eligible drugs, {int(st.pairs.sum())} comparisons", flush=True)
        assert len(st) >= MIN_ELIGIBLE, f"fold {k} has only {len(st)} eligible drugs"
        log.append({"variant": "fold_check", "fold": k, "n_rows": len(va), "eligible_drugs": len(st),
                    "comparisons": int(st.pairs.sum())})

    data = {g: (features(train, z), features(test, z), z["w0"].astype(np.float64))
            for g in ("ctrl", "strong") for z in [np.load(CACHE / f"head_{g}.npz")]}
    scores = test[["drug", "icd_key"]].copy()
    ty = test.label.values

    # zero-shot baselines on the exact same embeddings, and the degree-only leakage diagnostic
    for g, ((Xtr, _), (Xte, deg_te), w0) in data.items():
        scores[f"txgnn_w0_{g}"] = Xte @ w0
        oof = Xtr @ w0
        log.append({"variant": f"txgnn_w0_{g}", "lambda": np.nan,
                    "cv_within_drug_auc": np.mean([wd_auc(groups[va], y[va], oof[va]) for _, va in folds])})
    scores["kg_degree_orig"] = data["strong"][1][1]
    ref = pd.read_csv(HERE / "txgnn_scores.csv", dtype={"tx_node": str}).assign(tx_node=lambda d: d.tx_node.map(norm))
    ref = ref.set_index(["tx_drug", "tx_node"]).txgnn_score
    tm = np.array([np.mean([ref[(d, n)] for n in s.split("|")]) for d, s in zip(test.tx_drug, test.tx_nodes)])
    err = np.abs(scores.txgnn_w0_ctrl.values - tm).max()
    assert err < 1e-3, f"txgnn_w0_ctrl differs from txgnn_mean by {err}"
    print(f"txgnn_w0_ctrl == txgnn_mean on test (max abs diff {err:.1e})", flush=True)

    for name, (g, pretrained) in VARIANTS.items():
        (Xtr, _), (Xte, _), w0 = data[g]
        w_ref = w0 if pretrained else np.zeros_like(w0)
        cv = {}
        for lam in LAMBDAS:
            oof = np.zeros(len(y))
            per_fold = []
            for tr, va in folds:
                w, b = fit(Xtr[tr], y[tr], w_ref, lam)
                oof[va] = Xtr[va] @ w + b
                per_fold.append(wd_auc(groups[va], y[va], oof[va]))
            cv[lam] = float(np.mean(per_fold))
            log.append({"variant": name, "lambda": lam, "cv_within_drug_auc": cv[lam],
                        **{f"fold{k}": a for k, a in enumerate(per_fold)}})
        lam = max(cv, key=cv.get)
        w, b = fit(Xtr, y, w_ref, lam)
        scores[name] = Xte @ w + b
        cos = float(w @ w0 / (np.linalg.norm(w) * np.linalg.norm(w0)))
        rel = float(np.linalg.norm(w - w0) / np.linalg.norm(w0))
        w0cv = next(r["cv_within_drug_auc"] for r in log if r["variant"] == f"txgnn_w0_{g}")
        print(f"{name:20s} cv by λ: " + " ".join(f"{l:g}:{a:.3f}" for l, a in cv.items())
              + f" | w0 cv {w0cv:.3f} | chose λ={lam:g}  cos(w,w0)={cos:.3f}  |w-w0|/|w0|={rel:.2f}"
              + f" | test {wd_auc(test.drug.values, ty, scores[name].values):.3f}", flush=True)
        log.append({"variant": name, "lambda": lam, "chosen": True, "cos_w_w0": cos, "rel_change": rel})

    for c in ("txgnn_w0_ctrl", "txgnn_w0_strong", "kg_degree_orig"):
        print(f"{c:20s} test {wd_auc(test.drug.values, ty, scores[c].values):.3f}")
    scores.to_csv(OUT, index=False)
    pd.DataFrame(log).to_csv(OUT_CV, index=False)
    print(f"wrote {OUT}, {OUT_CV}")


if __name__ == "__main__":
    main()
