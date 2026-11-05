#!/usr/bin/env python3
"""Quick TxGNN feature-fusion check: does TxGNN add approval signal to our molecule+disease features?

    uv run python analysis/txgnn_fusion_quick/fusion.py        # run from the repo root

  A  ours (100 pipeline features: molecule PCA-50 + ICD SVD-50)
  B  A + TxGNN drug embedding + TxGNN disease embedding                    (100 + 1024)
  C  B + elementwise drug * disease product                                (100 + 1536)

(NB: xgb_on_embeddings.py also has sets called A/B/C; those are embedding-only. Here A/B/C are the fusion models.)

Reuses xgb_on_embeddings.py unchanged: same covered train rows, same covered test pairs, same grouped-CV grid
selection on train only, same 5-seed XGBoost. TxGNN blocks are the strong-masked, pretrained-checkpoint embeddings
(cache/emb_strong.npz), raw 512-d, no PCA. Exploratory only: the checkpoint weights saw every KG drug-disease edge.
Paired drug-cluster bootstrap: each replicate resamples test drugs once and scores A, B and C on that resample.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
TC = HERE.parent / "txgnn_comparison"
REPO = HERE.parent.parent
for p in (TC, HERE.parent, REPO):
    sys.path.insert(0, str(p))
os.environ.setdefault("DSM_ARTIFACT", "repro/models/molecule_disease.pkl")
import xgb_on_embeddings as xe  # noqa: E402  (fit_predict, select, GRID, SEEDS; main() is guarded)
from common import eligible, per_drug_stats  # noqa: E402

N_BOOT, SEED = 1000, 0
MODELS = ["A", "B", "C"]


def load():
    rows = pd.read_csv(TC / "xgb_rows.csv", keep_default_na=False)
    pairs = pd.read_csv(TC / "pairs.csv", keep_default_na=False)
    cov = (rows.tx_drug != "") & (rows.tx_nodes != "")
    train = rows[cov & (rows.split != "test")].reset_index(drop=True)
    test = pairs[(pairs.tx_drug != "") & (pairs.tx_nodes != "")].reset_index(drop=True)
    assert (train.split != "test").all() and len(train) == 7060 and len(test) == 1529, (len(train), len(test))
    return rows, train, test


def blocks(rows, train, test):
    """Our 100 features (as xgb_on_embeddings' xgb_own control) and the three TxGNN blocks."""
    from dsm.datasets import materialize
    from dsm.experiments import DATASETS
    from dsm.serve import load_predictor
    pipe = load_predictor()["pipeline"]
    df = pd.read_parquet(materialize(DATASETS["ours_di"]))
    assert len(df) == len(rows) and (df["label"].astype(int).values == rows.label.values).all()
    first = rows[rows.split == "test"].drop_duplicates(["drug", "icd_key"]).set_index(["drug", "icd_key"])["row"]
    te_rows = [first[(d, k)] for d, k in zip(test.drug, test.icd_key)]

    def own(idx):
        sub = df.iloc[list(idx)]
        return pipe.transform(pd.DataFrame({"smiles": sub["smiles"].values,
                                            "icd_codes": list(sub["icd_codes"])})).astype(np.float32)

    z = np.load(TC / "cache" / "emb_strong.npz")
    dv, nv = dict(zip(z["drug_ids"], z["drug"])), dict(zip(z["dis_ids"], z["dis"]))

    def tx(d):
        a = np.stack([dv[x] for x in d.tx_drug])
        b = np.stack([np.mean([nv[n] for n in s.split("|")], axis=0) for s in d.tx_nodes])
        assert a.shape[1] == b.shape[1] == 512 and np.isfinite(a).all() and np.isfinite(b).all()
        return a, b, a * b

    (dtr, etr, itr), (dte, ete, ite) = tx(train), tx(test)
    o_tr, o_te = own(train["row"]), own(te_rows)
    return {"A": (o_tr, o_te),
            "B": (np.hstack([o_tr, dtr, etr]), np.hstack([o_te, dte, ete])),
            "C": (np.hstack([o_tr, dtr, etr, itr]), np.hstack([o_te, dte, ete, ite]))}


def metrics_weighted(y, S, w, stats, wd):
    """Row-level ROC/PR and within-drug pooled AUC / top-1 under per-drug resample weights (w per row, wd per eligible drug)."""
    out = {}
    for m in MODELS:
        out[f"roc:{m}"] = roc_auc_score(y, S[m], sample_weight=w)
        out[f"pr:{m}"] = average_precision_score(y, S[m], sample_weight=w)
        pairs = (stats["pairs"].values * wd).sum()
        out[f"wd:{m}"] = ((stats[f"conc:{m}"].values * wd).sum() + 0.5 * (stats[f"tie:{m}"].values * wd).sum()) / pairs
        out[f"top1:{m}"] = (stats[f"hit:{m}"].values * wd).sum() / wd.sum()
    return out


def main() -> None:
    rows, train, test = load()
    y, groups, drugs = train.label.values, train.drug.values, train.drug.values
    X = blocks(rows, train, test)
    assert all(X[m][0].shape[0] == len(train) and X[m][1].shape[0] == len(test) for m in MODELS)
    print({m: X[m][0].shape[1] for m in MODELS}, flush=True)

    scores, log = test[["drug", "icd_key", "label"]].copy(), []
    for m in MODELS:
        Xtr, Xte = X[m]
        depth, cs = xe.select(Xtr, y, groups, drugs, m, log)
        scores[m] = np.mean([xe.fit_predict(Xtr, y, groups, Xte, depth, cs, s) for s in xe.SEEDS], axis=0)
        print(f"{m}: chose depth={depth} colsample={cs}", flush=True)
        if m == "A":   # baseline must reproduce the existing xgb_own control before anything else is trusted
            ref = pd.read_csv(TC / "xgb_scores.csv")
            assert (ref.drug.values == scores.drug.values).all() and (ref.icd_key.values == scores.icd_key.values).all()
            diff = np.abs(ref["xgb_own"].values - scores["A"].values).max()
            print(f"baseline check vs xgb_scores.csv[xgb_own]: max abs diff {diff:.2e}", flush=True)
            assert diff < 1e-4, "baseline A does not reproduce xgb_own; stop and diagnose"
    scores.to_csv(HERE / "scores.csv", index=False)
    pd.DataFrame(log).to_csv(HERE / "cv.csv", index=False)

    # ---- evaluation + paired drug-cluster bootstrap -------------------------------------------------
    el = eligible(scores.assign(drug=scores.drug))
    stats = per_drug_stats(el, MODELS).set_index("drug")
    drug_u = np.array(sorted(scores.drug.unique()))
    d_idx = pd.Series(np.arange(len(drug_u)), index=drug_u)
    row_d = d_idx[scores.drug].values
    el_d = d_idx[stats.index].values
    S = {m: scores[m].values for m in MODELS}
    yv = scores.label.values.astype(int)

    point = metrics_weighted(yv, S, np.ones(len(yv)), stats, np.ones(len(stats)))
    rng = np.random.default_rng(SEED)
    boot = {k: [] for k in point}
    for _ in range(N_BOOT):
        counts = np.bincount(rng.integers(0, len(drug_u), len(drug_u)), minlength=len(drug_u)).astype(float)
        w = counts[row_d]
        if yv[w > 0].min() == yv[w > 0].max():
            continue
        for k, v in metrics_weighted(yv, S, w, stats, counts[el_d]).items():
            boot[k].append(v)
    ci = lambda v: tuple(np.quantile(v, [0.025, 0.975]))  # noqa: E731

    out = []
    for metric, label in (("roc", "ROC-AUC"), ("pr", "PR-AUC"), ("wd", "within-drug AUROC"), ("top1", "top-1 hit rate")):
        rec = {"metric": label}
        for m in MODELS:
            rec[m], (rec[f"{m}_lo"], rec[f"{m}_hi"]) = point[f"{metric}:{m}"], ci(boot[f"{metric}:{m}"])
        for m in ("B", "C"):
            d = np.array(boot[f"{metric}:{m}"]) - np.array(boot[f"{metric}:A"])
            rec[f"{m}-A"], (rec[f"{m}-A_lo"], rec[f"{m}-A_hi"]) = point[f"{metric}:{m}"] - point[f"{metric}:A"], ci(d)
        out.append(rec)
    res = pd.DataFrame(out)
    res.to_csv(HERE / "results.csv", index=False)

    f = lambda r, k: f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"  # noqa: E731
    g = lambda r, k: f"{r[k]:+.3f} [{r[k + '_lo']:+.3f}, {r[k + '_hi']:+.3f}]"  # noqa: E731
    npairs = int(stats["pairs"].sum())
    lines = [f"Covered test pairs: {len(scores)} pairs / {scores.drug.nunique()} drugs, {int(yv.sum())} approved; "
             f"within-drug set: {len(stats)} drugs / {npairs} comparisons. Bootstrap: {N_BOOT} paired drug-cluster resamples.", "",
             "| metric | A baseline | B +embeddings | C +interaction | B - A | C - A |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.metric} | {f(r, 'A')} | {f(r, 'B')} | {f(r, 'C')} | {g(r, 'B-A')} | {g(r, 'C-A')} |"
              for _, r in res.iterrows()]
    (HERE / "results_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
