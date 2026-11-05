#!/usr/bin/env python3
"""Compact feature representations + TxGNN fusion: is our model overparameterized, and does compact TxGNN help?

    PYTHONPATH=analysis/txgnn_fusion_quick uv run python analysis/txgnn_compact/compact.py   # from repo root

  A      shipped pipeline, unchanged: molecule (ECFP4+MACCS) PCA-50 + ICD-ancestor multi-hot SVD-50     (100)
  A_raw  same encoders, no reduction (raw fingerprint bits + ICD multi-hot)                             (reference)
  Bk     the same pipeline refit with PCA-k / SVD-k per group, k in {32, 50}   (B50 must equal A)
  Ck     Bk + TxGNN drug embedding PCA-k + TxGNN disease embedding PCA-k

Our reducers are fit on repro/data/train.parquet (the frame the shipped pipeline was fit on); TxGNN PCAs on the
covered train rows. Rows, pairs, grid selection and 5-seed XGBoost are those of fusion.py / xgb_on_embeddings.py.
TxGNN blocks are the strong-masked pretrained-checkpoint embeddings: exploratory, not leakage-controlled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import fusion as fu
from common import eligible, per_drug_stats, pooled_auc

xe, HERE = fu.xe, fu.Path(__file__).resolve().parent
KS = (32, 50)
MODELS = ["A", "A_raw", "B32", "C32", "B50", "C50"]
PAIRS = [("B32", "A"), ("C32", "B32"), ("C32", "A"), ("C50", "B50"), ("A_raw", "A")]


def blocks(rows, train, test):
    from dsm.datasets import materialize
    from dsm.experiments import DATASETS
    from dsm.serve import load_predictor
    shipped = load_predictor()["pipeline"]            # also puts repro/src on sys.path
    from features import FeaturePipeline
    df = pd.read_parquet(materialize(DATASETS["ours_di"]))
    assert len(df) == len(rows) and (df["label"].astype(int).values == rows.label.values).all()
    first = rows[rows.split == "test"].drop_duplicates(["drug", "icd_key"]).set_index(["drug", "icd_key"])["row"]
    te_rows = [first[(d, k)] for d, k in zip(test.drug, test.icd_key)]

    fit_df = pd.read_parquet(fu.REPO / "repro" / "data" / "train.parquet")
    yrs = pd.to_datetime(fit_df["earliest_start_date"]).dt.year
    te_yrs = pd.to_datetime(df.iloc[te_rows]["earliest_start_date"]).dt.year
    assert yrs.max() <= 2019 < te_yrs.min(), (yrs.max(), te_yrs.min())      # reducers never see test-period rows
    print(f"reducer fit frame: {len(fit_df)} rows, start years {yrs.min()}-{yrs.max()}; test years from {te_yrs.min()}")

    def frame(idx):
        sub = df.iloc[list(idx)]
        return pd.DataFrame({"smiles": sub["smiles"].values, "icd_codes": list(sub["icd_codes"])})
    ftr, fte = frame(train["row"]), frame(te_rows)

    def ours(pipe):
        return pipe.transform(ftr).astype(np.float32), pipe.transform(fte).astype(np.float32)

    X = {"A": ours(shipped)}
    pipes = {k: FeaturePipeline.fit(fit_df, ("molecule", "disease"), seed=0, n_components=k) for k in (*KS, None)}
    X["A_raw"] = ours(pipes[None])
    for k in KS:
        X[f"B{k}"] = ours(pipes[k])
        ev = [round(float(r.explained_variance_ratio_.sum()), 3) for r in pipes[k].reducers]
        print(f"our blocks k={k}: explained variance (molecule, disease) = {ev}")
    diff = max(np.abs(X["B50"][i] - X["A"][i]).max() for i in (0, 1))
    print(f"B50 vs shipped A features: max abs diff {diff:.2e}", flush=True)
    assert diff < 1e-5, "refit PCA-50 pipeline does not reproduce the shipped features; stop and diagnose"

    z = np.load(fu.TC / "cache" / "emb_strong.npz")
    dv, nv = dict(zip(z["drug_ids"], z["drug"])), dict(zip(z["dis_ids"], z["dis"]))

    def tx(d):
        a = np.stack([dv[x] for x in d.tx_drug])
        b = np.stack([np.mean([nv[n] for n in s.split("|")], axis=0) for s in d.tx_nodes])
        assert a.shape[1] == b.shape[1] == 512 and np.isfinite(a).all() and np.isfinite(b).all()
        return a, b

    (dtr, etr), (dte, ete) = tx(train), tx(test)
    for k in KS:
        pd_, pe = PCA(k, random_state=0).fit(dtr), PCA(k, random_state=0).fit(etr)   # train rows only
        print(f"TxGNN k={k}: explained variance (drug, disease) = "
              f"{pd_.explained_variance_ratio_.sum():.3f}, {pe.explained_variance_ratio_.sum():.3f}")
        Btr, Bte = X[f"B{k}"]
        X[f"C{k}"] = (np.hstack([Btr, pd_.transform(dtr), pe.transform(etr)]).astype(np.float32),
                      np.hstack([Bte, pd_.transform(dte), pe.transform(ete)]).astype(np.float32))
    for m in MODELS:
        assert X[m][0].shape[0] == len(train) and X[m][1].shape[0] == len(test)
        assert np.isfinite(X[m][0]).all() and np.isfinite(X[m][1]).all()
    return X


def wd_auc(drugs, y, s):
    return pooled_auc(per_drug_stats(pd.DataFrame({"drug": drugs, "label": y, "s": s}), ["s"]), "s")


def main() -> None:
    rows, train, test = fu.load()
    y, groups, drugs = train.label.values, train.drug.values, train.drug.values
    X = blocks(rows, train, test)
    print({m: X[m][0].shape[1] for m in MODELS}, flush=True)

    scores, log, fit = test[["drug", "icd_key", "label"]].copy(), [], []
    for m in MODELS:
        Xtr, Xte = X[m]
        depth, cs = xe.select(Xtr, y, groups, drugs, m, log)
        oof = np.zeros(len(y))                          # chosen config's grouped-CV predictions (as select computes them)
        for tr, te in GroupKFold(3).split(Xtr, y, groups):
            oof[te] = xe.fit_predict(Xtr[tr], y[tr], groups[tr], Xtr[te], depth, cs, 0)
        both = np.mean([xe.fit_predict(Xtr, y, groups, np.vstack([Xtr, Xte]), depth, cs, s) for s in xe.SEEDS], axis=0)
        ins, scores[m] = both[:len(y)], both[len(y):]
        yt = test.label.values
        fit.append({"model": m, "width": Xtr.shape[1], "max_depth": depth, "colsample": cs,
                    "train_roc": roc_auc_score(y, ins), "cv_roc": roc_auc_score(y, oof), "test_roc": roc_auc_score(yt, scores[m]),
                    "train_wd": wd_auc(drugs, y, ins), "cv_wd": wd_auc(drugs, y, oof), "test_wd": wd_auc(test.drug.values, yt, scores[m])})
        print(f"{m}: depth={depth} colsample={cs} " + " ".join(f"{k}={v:.3f}" for k, v in fit[-1].items() if k.endswith(("roc", "wd"))), flush=True)
        if m == "A":
            ref = pd.read_csv(fu.TC / "xgb_scores.csv")
            assert (ref.drug.values == scores.drug.values).all() and (ref.icd_key.values == scores.icd_key.values).all()
            d = np.abs(ref["xgb_own"].values - scores["A"].values).max()
            print(f"baseline check vs xgb_scores.csv[xgb_own]: max abs diff {d:.2e}", flush=True)
            assert d < 1e-4, "baseline A does not reproduce xgb_own; stop and diagnose"
    d = np.abs(scores["B50"].values - scores["A"].values).max()
    print(f"B50 vs A test scores: max abs diff {d:.2e}", flush=True)
    assert d < 1e-4
    scores.to_csv(HERE / "scores.csv", index=False)
    pd.DataFrame(log).to_csv(HERE / "cv.csv", index=False)
    fit = pd.DataFrame(fit)
    fit["train_minus_cv_wd"] = fit.train_wd - fit.cv_wd
    fit.to_csv(HERE / "overfit.csv", index=False)

    # ---- paired drug-cluster bootstrap (as fusion.py / diagnostic.py) ------------------------------------
    fu.MODELS = MODELS
    stats = per_drug_stats(eligible(scores), MODELS).set_index("drug")
    drug_u = np.array(sorted(scores.drug.unique()))
    d_idx = pd.Series(np.arange(len(drug_u)), index=drug_u)
    row_d, el_d = d_idx[scores.drug].values, d_idx[stats.index].values
    S = {m: scores[m].values for m in MODELS}
    yv = scores.label.values.astype(int)
    point = fu.metrics_weighted(yv, S, np.ones(len(yv)), stats, np.ones(len(stats)))
    rng = np.random.default_rng(fu.SEED)
    boot = {k: [] for k in point}
    for _ in range(fu.N_BOOT):
        counts = np.bincount(rng.integers(0, len(drug_u), len(drug_u)), minlength=len(drug_u)).astype(float)
        for k, v in fu.metrics_weighted(yv, S, counts[row_d], stats, counts[el_d]).items():
            boot[k].append(v)
    ci = lambda v: np.quantile(v, [0.025, 0.975])  # noqa: E731

    names = {"roc": "ROC-AUC", "pr": "PR-AUC", "wd": "within-drug AUROC", "top1": "top-1"}
    out = []
    for m in MODELS:
        for k in names:
            lo, hi = ci(boot[f"{k}:{m}"])
            out.append({"row": m, "metric": k, "value": point[f"{k}:{m}"], "lo": lo, "hi": hi})
    for m, b in PAIRS:
        for k in names:
            lo, hi = ci(np.array(boot[f"{k}:{m}"]) - np.array(boot[f"{k}:{b}"]))
            out.append({"row": f"{m} - {b}", "metric": k, "value": point[f"{k}:{m}"] - point[f"{k}:{b}"], "lo": lo, "hi": hi})
    res = pd.DataFrame(out)
    res.to_csv(HERE / "results.csv", index=False)

    def table(rows_, sign):
        fmt = "{:+.3f} [{:+.3f}, {:+.3f}]" if sign else "{:.3f} [{:.3f}, {:.3f}]"
        lines = ["| | " + " | ".join(names.values()) + " |", "|---|" + "---|" * len(names)]
        for r in rows_:
            sub = res[res.row == r].set_index("metric")
            lines.append(f"| {r} | " + " | ".join(fmt.format(*sub.loc[k, ["value", "lo", "hi"]]) for k in names) + " |")
        return lines

    npairs = int(stats["pairs"].sum())
    lines = [f"Covered test pairs: {len(scores)} / {scores.drug.nunique()} drugs, {int(yv.sum())} approved; within-drug set "
             f"{len(stats)} drugs / {npairs} comparisons. {fu.N_BOOT} paired drug-cluster bootstrap resamples. "
             "B50 is identical to A (checked), so C50 - B50 = C50 - A.", "", "**Levels**", ""]
    lines += table(MODELS, False) + ["", "**Paired differences**", ""] + table([f"{m} - {b}" for m, b in PAIRS], True)
    lines += ["", "**Fit: train (in-sample) vs grouped CV (held-out train drugs) vs test**", "",
              "| model | width | depth / colsample | ROC train / CV / test | within-drug train / CV / test |", "|---|---|---|---|---|"]
    lines += [f"| {r.model} | {r.width} | {r.max_depth} / {r.colsample} | {r.train_roc:.3f} / {r.cv_roc:.3f} / {r.test_roc:.3f} "
              f"| {r.train_wd:.3f} / {r.cv_wd:.3f} / {r.test_wd:.3f} |" for r in fit.itertuples()]
    (HERE / "results_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
