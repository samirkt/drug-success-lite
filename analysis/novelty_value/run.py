#!/usr/bin/env python3
"""Do biological features add more value for structurally novel drugs?

Post-hoc over the saved abl_* predictions (no training). Novelty of a test drug =
max ECFP4 Tanimoto to any train+valid drug other than itself. Test drugs are split
into novelty strata (drug-level tertiles; low = most novel); ROC-AUC per model x
stratum, paired model differences, and the low-minus-high stratum contrast, all
with drug-cluster bootstrap CIs. Two views: every test drug, and unseen drugs only
(drug absent from training).

    uv run python analysis/novelty_value/run.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(REPO))
from common import DATASET, RUNS as RUNS_DIR, load_preds  # noqa: E402
from dsm.stratify import seen_lookup  # noqa: E402

N_BOOT = 1000
RUNS = {  # label -> runs/<exp>
    "mol": "abl_molecule", "dis": "abl_disease", "tgt": "abl_target", "pwy": "abl_pathway",
    "tgt_genes": "abl_target_genes", "admet": "abl_admet", "md": "abl_md", "md+t": "abl_mdt",
    "md+p": "abl_mdp", "md+a": "abl_mda", "md+tp": "abl_mdtp", "full": "abl_mdtpa",
}
RUNS = {k: v for k, v in RUNS.items() if (RUNS_DIR / v / "predictions.parquet").exists()}  # runs_repro lacks target_genes
TAG = RUNS_DIR.name  # "runs" or "runs_repro" (DSM_RUNS) -> keeps result files separate
CONTRASTS = [  # (b, a) -> AUC(b) - AUC(a)
    ("md", "mol"), ("full", "mol"), ("full", "md"),
    ("md+t", "md"), ("md+p", "md"), ("md+a", "md"), ("md+tp", "md"),
    ("dis", "mol"), ("tgt", "mol"), ("pwy", "mol"), ("tgt_genes", "mol"), ("admet", "mol"),
]
CONTRASTS = [(b, a) for b, a in CONTRASTS if b in RUNS and a in RUNS]


def ecfp4(smiles) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = np.zeros((len(smiles), 2048), dtype=np.float32)
    for i, s in enumerate(smiles):
        for smi in (s if s is not None else []):  # list per row; bit-union (as MoleculeFP)
            m = Chem.MolFromSmiles(str(smi))
            if m is not None:
                out[i] = np.maximum(out[i], gen.GetFingerprintAsNumPy(m))
    return out


def novelty(d: pd.DataFrame, test_drugs: pd.Series) -> pd.Series:
    """Max Tanimoto of each test drug to train+valid drugs, excluding itself."""
    d = d.assign(drug=d["example_id"].astype(str).str.split("__").str[0])
    smi = d.groupby("drug")["smiles"].first()  # one smiles-list per drug
    train = np.array(sorted(set(d.loc[d["split"].isin(["train", "valid"]), "drug"])))
    fp_tr, fp_te = ecfp4(smi.loc[train]), ecfp4(smi.loc[test_drugs.index])
    inter = fp_te @ fp_tr.T
    union = fp_te.sum(1)[:, None] + fp_tr.sum(1)[None, :] - inter
    sim = inter / np.maximum(union, 1)
    sim[test_drugs.index.to_numpy()[:, None] == train[None, :]] = -1.0  # exclude self
    return pd.Series(sim.max(1), index=test_drugs.index)


def auc(sub: pd.DataFrame, col: str) -> float:
    return float(roc_auc_score(sub["label"], sub[col])) if sub["label"].nunique() == 2 else np.nan


def run_view(view: str, df: pd.DataFrame, scheme: str, rows_auc: list, rows_delta: list) -> None:
    ds = df.groupby("drug")["sim"].first()
    if scheme == "tertile":
        q = ds.quantile([1 / 3, 2 / 3]).to_numpy()
        cuts = [-np.inf, q[0], q[1], np.inf]
    else:  # fixed thresholds
        cuts = [-np.inf, 0.4, 0.6, np.inf]
    df = df.assign(stratum=pd.cut(df["sim"], cuts, labels=["low", "mid", "high"]).astype(str))
    strata = ["all", "low", "mid", "high"]
    cols = list(RUNS)
    idx = df.reset_index(drop=True).groupby("drug").indices
    dl = np.array(list(idx))
    df = df.reset_index(drop=True)

    def stats(d):
        return {(m, s): auc(d if s == "all" else d[d["stratum"] == s], m) for s in strata for m in cols}

    def derived(a):  # a: {(m, s): auc} -> {(name, s): delta}
        o = {}
        for b, c in CONTRASTS:
            for s in strata:
                o[(f"{b} - {c}", s)] = a[(b, s)] - a[(c, s)]
            for k in ("mol", b):  # low-minus-high gap
                pass
            o[(f"{b} - {c}", "low-high")] = o[(f"{b} - {c}", "low")] - o[(f"{b} - {c}", "high")]
        for m in cols:
            o[(f"{m} AUC", "low-high")] = a[(m, "low")] - a[(m, "high")]
        return o

    pt = stats(df)
    dpt = derived(pt)
    rng = np.random.default_rng(0)
    A, D = [], []
    for _ in range(N_BOOT):
        pick = rng.choice(dl, size=len(dl), replace=True)
        a = stats(df.iloc[np.concatenate([idx[d] for d in pick])])
        A.append(a)
        D.append(derived(a))
    A, D = pd.DataFrame(A), pd.DataFrame(D)

    info = {s: (df if s == "all" else df[df["stratum"] == s]) for s in strata}
    for (m, s), v in pt.items():
        lo, hi = np.nanquantile(A[(m, s)], [0.025, 0.975])
        sub = info[s]
        rows_auc.append(dict(view=view, scheme=scheme, stratum=s, model=m, auc=v, lo=lo, hi=hi,
                             n_rows=len(sub), n_drugs=sub["drug"].nunique(),
                             pos_rate=sub["label"].mean(),
                             sim_min=sub["sim"].min(), sim_max=sub["sim"].max()))
    for (name, s), v in dpt.items():
        lo, hi = np.nanquantile(D[(name, s)], [0.025, 0.975])
        rows_delta.append(dict(view=view, scheme=scheme, contrast=name, stratum=s, delta=v, lo=lo, hi=hi))


def main() -> None:
    p = load_preds(list(RUNS.values())).rename(columns={v: k for k, v in RUNS.items()})
    d = pd.read_parquet(DATASET, columns=["example_id", "split", "smiles"])
    d["example_id"] = d["example_id"].astype(str)
    p["seen"] = p["example_id"].map(seen_lookup(pd.read_parquet(DATASET), "dsm")).astype(bool)
    sim = novelty(d, p.groupby("drug").size())
    p["sim"] = p["drug"].map(sim)
    print(f"test rows {len(p)}, drugs {p['drug'].nunique()}; unseen rows {int((~p['seen']).sum())}, "
          f"drugs {p.loc[~p['seen'], 'drug'].nunique()}")
    print("overall AUC:", {m: round(auc(p, m), 3) for m in RUNS})
    print("sim quantiles (all / unseen):",
          p.groupby("drug")["sim"].first().quantile([.1, .33, .5, .67, .9]).round(3).tolist(),
          p[~p["seen"]].groupby("drug")["sim"].first().quantile([.1, .33, .5, .67, .9]).round(3).tolist())

    ra, rd = [], []
    for view, frame in (("all", p), ("unseen", p[~p["seen"]])):
        for scheme in ("tertile", "fixed"):
            print(f"bootstrapping {view}/{scheme}...", flush=True)
            run_view(view, frame, scheme, ra, rd)
    pd.DataFrame(ra).to_csv(HERE / f"results_auc_{TAG}.csv", index=False)
    pd.DataFrame(rd).to_csv(HERE / f"results_delta_{TAG}.csv", index=False)
    print(f"wrote results_auc_{TAG}.csv, results_delta_{TAG}.csv")


if __name__ == "__main__":
    main()
