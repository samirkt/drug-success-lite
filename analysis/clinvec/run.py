"""Step 3-4: molecule PCA-50 + ClinVec disease PCA-50 -> XGBoost, same recipe as abl_md.

Mirrors dsm.models.sklearn_adapter.fit_encoders_clf (same inner-val split/seed, MoleculeFP + PCA-50,
build_model('xgb') defaults) with only the disease block swapped. Calibration is skipped: the stored
abl_md predictions.parquet holds raw (pre-calibration) y_proba, so raw scores are the like-for-like.

    uv run python analysis/clinvec/run.py [--seeds 0 1 2 3 4] [--check-baseline]

Variants written to predictions/<name>_s<seed>.parquet:
  clinvec_full     train on ALL train rows; rows with no matched code get the train-mean disease
                   vector (= 0 after PCA) + a `clinvec_missing` flag. Predicts every test row.
  clinvec_covered  train on covered train rows only; predicts covered test rows only.
  baseline_replica (--check-baseline) the existing ICD multi-hot + SVD-50 via fit_encoders_clf.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))

from sklearn.decomposition import PCA  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from clinvec_lookup import DATASET, load_clinvec, pooled  # noqa: E402
from dsm.model import build_model  # noqa: E402
from dsm.models.sklearn_adapter import MoleculeFP, fit_encoders_clf  # noqa: E402

N_COMP = 50
OUT = HERE / "predictions"


def fit_predict_clinvec(train_df, test_df, index, emb, *, seed, covered_only, use_mol=True):
    """Returns (test scores, info dict). PCA reducers fit on the inner-train slice only."""
    tr_vec, tr_cov = pooled(train_df, index, emb)
    te_vec, te_cov = pooled(test_df, index, emb)
    if covered_only:
        train_df, tr_vec, tr_cov = train_df[tr_cov], tr_vec[tr_cov], tr_cov[tr_cov]
        test_df, te_vec, te_cov = test_df[te_cov], te_vec[te_cov], te_cov[te_cov]
    train_df = train_df.reset_index(drop=True); test_df = test_df.reset_index(drop=True)

    y = train_df["label"].to_numpy(dtype=int)
    inner_idx, val_idx = train_test_split(np.arange(len(train_df)), test_size=0.1, stratify=y, random_state=seed)

    mol = MoleculeFP()
    mol_tr = mol.transform(train_df); mol_te = mol.transform(test_df)
    mol_pca = PCA(n_components=min(N_COMP, mol_tr.shape[1] - 1), random_state=seed).fit(mol_tr[inner_idx])

    fit_rows = inner_idx[tr_cov[inner_idx]]  # disease PCA sees covered inner-train rows only
    dis_pca = PCA(n_components=N_COMP, random_state=seed).fit(tr_vec[fit_rows])

    def feats(mol_m, vec, cov):
        d = np.zeros((len(vec), N_COMP), dtype=np.float32)   # uncovered -> PCA-space train mean (0)
        if cov.any():
            d[cov] = dis_pca.transform(vec[cov])
        blocks = ([mol_pca.transform(mol_m)] if use_mol else []) + [d, (~cov).astype(np.float32)[:, None]]
        return np.hstack(blocks).astype(np.float32)

    X_tr, X_te = feats(mol_tr, tr_vec, tr_cov), feats(mol_te, te_vec, te_cov)
    y_inner, y_val = y[inner_idx], y[val_idx]
    spw = (len(y_inner) - y_inner.sum()) / y_inner.sum()
    clf = build_model("xgb", scale_pos_weight=spw, random_state=seed)
    clf.fit(X_tr[inner_idx], y_inner, X_val=X_tr[val_idx], y_val=y_val)
    info = {"explained_variance_pca50": float(dis_pca.explained_variance_ratio_.sum()),
            "n_pca_fit_rows": int(len(fit_rows)),
            "n_pca_fit_unique_diseases": int(len({tuple(sorted(map(str, train_df.icd_codes[i]))) for i in fit_rows})),
            "n_train": int(len(train_df)), "n_test": int(len(test_df))}
    return test_df, clf.predict_proba(X_te)[:, 1], info


def write(test_df, scores, name, seed):
    OUT.mkdir(exist_ok=True)
    pd.DataFrame({"example_id": test_df["example_id"].astype(str).values,
                  "label": test_df["label"].astype(np.int8).values,
                  "phase": test_df["phase"].astype(str).values,
                  "y_proba": scores.astype(float)}).to_parquet(OUT / f"{name}_s{seed}.parquet", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--check-baseline", action="store_true")
    ap.add_argument("--disease-only", action="store_true",
                    help="drop the molecule block: writes clinvec_do_{full,covered} and icd_do (ICD multi-hot+SVD-50)")
    a = ap.parse_args()
    df = pd.read_parquet(DATASET)
    train_df = df[df.split.isin(["train", "valid"])].reset_index(drop=True)
    test_df = df[df.split == "test"].reset_index(drop=True)
    index, emb = load_clinvec()
    infos = {}
    for seed in a.seeds:
        pre = "clinvec_do_" if a.disease_only else "clinvec_"
        for name, cov_only in ((pre + "full", False), (pre + "covered", True)):
            te, s, info = fit_predict_clinvec(train_df, test_df, index, emb, seed=seed, covered_only=cov_only,
                                              use_mol=not a.disease_only)
            write(te, s, name, seed); infos[f"{name}_s{seed}"] = info
            print(name, seed, info, flush=True)
        if a.check_baseline or a.disease_only:
            feats = ("disease",) if a.disease_only else ("molecule", "disease")
            pipe, clf, *_ = fit_encoders_clf(train_df, feats, model="xgb", seed=seed, pca=N_COMP)
            name = "icd_do" if a.disease_only else "baseline_replica"
            write(test_df, clf.predict_proba(pipe.transform(test_df))[:, 1], name, seed)
            print(name, seed, flush=True)
    (HERE / ("pca_info_disease_only.json" if a.disease_only else "pca_info.json")).write_text(json.dumps(infos, indent=2))


if __name__ == "__main__":
    main()
