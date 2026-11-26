#!/usr/bin/env python3
"""Stage 3 of 3: cross-validated ours vs TxGNN (weak mask) vs disease prior, within-drug AUROC.

    uv run python analysis/txgnn_cv/build_pairs.py                               # stage 1 (~15 s)
    txgnn/.venv/bin/python analysis/txgnn_cv/score_txgnn_cv.py                   # stage 2 (~10 min)
    uv run python analysis/txgnn_cv/run.py [--smoke]                             # stage 3

* Ours: the served molecule+disease recipe, refit per training fold (fit_score from analysis/unseen_drug_cv/run.py:
  repro fit_model, inner stratified 10% validation slice for early stopping; check_reproduction() asserts the recipe
  reproduces repro/models/molecule_disease.pkl). Row scores are averaged to (drug, ICD set) pairs; all rows of a pair
  share a fold in both designs, so each pair is scored by one fold model.
* Prior: smoothed approval rate of the ICD set in the training fold only (prior_score, pseudocount 10).
* TxGNN: released checkpoint, held-out fold's own drug-disease edges removed (stage 2); mean over the pair's nodes.
  `txgnn_ctrl` = unmasked score, reference only.
* Designs (10 folds x 5 repeats; see build_pairs.py):
    drug   held-out whole drugs. Every comparison of a drug is scored by one model (basis `all`).
    split  seen drugs: each drug's pairs are split into two halves in two different folds; only comparisons within a
           half are scored (basis `within_half`), so both sides of a comparison come from the same model.
* Metric: pooled within-drug AUROC over drugs with >= 1 approved and >= 1 failed evaluated pair (within the half for
  `split`); paired drug-cluster bootstrap (analysis/common.py, 1000 resamples), always resampling whole drugs.
* Leakage: the checkpoint was trained on every KG edge, so masking cannot remove what its weights learned. The
  no-KG-edge subsets are the leakage-robust result; leakage.csv reports how KG edges split by label.

Outputs: results_<tag>.csv (per repeat), summary_<tag>.csv, results_table_<tag>.md, leakage_<tag>.csv,
oof_<tag>.parquet (git-ignored).
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bp = load_module(HERE / "build_pairs.py", "txgnn_cv_build_pairs")
ucv = load_module(HERE.parent / "unseen_drug_cv" / "run.py", "unseen_drug_cv_run")       # fit_score, prior_score
txc = load_module(HERE.parent / "txgnn_comparison" / "run.py", "txgnn_comparison_run")  # kg_neighbourhood
from common import cluster_bootstrap, per_drug_stats, pooled_auc  # noqa: E402  (path set by the modules above)

MODELS = ["ours", "txgnn_weak", "prior", "txgnn_ctrl"]
DELTAS = [("txgnn_weak", "ours"), ("ours", "prior"), ("txgnn_weak", "prior"), ("txgnn_ctrl", "ours")]
N_BOOT = 1000
BASIS = {"drug": ("all", "drug"), "split": ("within_half", "drug_fold")}   # (basis name, comparison group)


# ------------------------------------------------------------------ scores

def score_ours(pool: pd.DataFrame, pairs: pd.DataFrame, design: str, r: int) -> pd.DataFrame:
    """Out-of-fold ours / prior per evaluation pair for one design x repeat."""
    col = f"fold_{design}_r{r}"
    ev = pool.drugbank_id != ""
    out = pd.Series(np.nan, index=pool.index), pd.Series(np.nan, index=pool.index)
    for k in range(bp.N_FOLDS):
        tr = pool[pool[col] != k].reset_index(drop=True)
        te_mask = (pool[col] == k) & ev
        te = pool[te_mask].reset_index(drop=True)
        out[0][te_mask] = ucv.fit_score(tr, te, ucv.MD)
        out[1][te_mask] = ucv.prior_score(tr, te)
    sc = (pool.loc[ev, ["drugbank_id", "key"]].assign(ours=out[0][ev], prior=out[1][ev])
          .groupby(["drugbank_id", "key"]).mean())
    res = pairs.join(sc, on=["drugbank_id", "key"])[["ours", "prior"]]
    assert res.notna().all().all()
    return res


def txgnn_pair_scores(pairs: pd.DataFrame, weak: pd.DataFrame, ctrl: pd.DataFrame, design: str, r: int) -> pd.DataFrame:
    """Mean over each covered pair's nodes of the fold-masked weak score (and the unmasked ctrl score)."""
    col = f"fold_{design}_r{r}"
    cov = pairs[pairs.covered & ~pairs.conflict]
    ex = (cov[[col, "tx_drug", "tx_nodes"]].rename(columns={col: "fold"})
          .assign(tx_node=cov.tx_nodes.str.split("|")).explode("tx_node").reset_index())
    w = weak[(weak.design == design) & (weak.repeat == r)].drop(columns=["design", "repeat"])
    ex = ex.merge(w, on=["fold", "tx_drug", "tx_node"], how="left").merge(ctrl, on=["tx_drug", "tx_node"], how="left")
    assert ex[["weak", "ctrl"]].notna().all().all(), "missing TxGNN scores; re-run score_txgnn_cv.py"
    agg = ex.groupby("index")[["weak", "ctrl"]].mean().rename(columns={"weak": "txgnn_weak", "ctrl": "txgnn_ctrl"})
    return agg.reindex(pairs.index)


def kg_flags(pairs: pd.DataFrame) -> pd.DataFrame:
    """kg_any / kg_indication / kg_sibling per pair, as in txgnn_comparison/run.py:load()."""
    adj, drug_dis = txc.kg_neighbourhood()
    kg = pd.read_csv(txc.KG, usecols=["x_type", "x_id", "relation", "y_type", "y_id"], dtype=str)
    ind = kg[(kg.relation == "indication") & (kg.x_type == "drug") & (kg.y_type == "disease")]
    ind = set(zip(ind.x_id, ind.y_id.map(txc.norm)))
    rows = []
    for d, ns in zip(pairs.tx_drug, pairs.tx_nodes):
        nodes = ns.split("|") if ns else []
        mine = drug_dis.get(d, set())
        rows.append({"kg_any": any(n in mine for n in nodes), "kg_indication": any((d, n) in ind for n in nodes),
                     "kg_sibling": any(m in mine for n in nodes for m in adj.get(n, ()))})
    return pd.DataFrame(rows, index=pairs.index)


def check_kg_flags() -> None:
    """Our per-(drug,node) KG flag logic must match the flags stage 2 of txgnn_comparison read from the graph."""
    ref = pd.read_csv(HERE.parent / "txgnn_comparison" / "txgnn_scores.csv", dtype={"tx_drug": str, "tx_node": str})
    ref["tx_node"] = ref.tx_node.map(txc.norm)
    got = kg_flags(pd.DataFrame({"tx_drug": ref.tx_drug, "tx_nodes": ref.tx_node}))
    want_any = ref[["kg_indication", "kg_contra", "kg_offlabel"]].any(axis=1)
    assert (got.kg_any.values == want_any.values).all() and (got.kg_indication.values == ref.kg_indication.values).all()
    print(f"KG flags reproduce txgnn_comparison on {len(ref)} (drug, node) pairs", flush=True)


# ------------------------------------------------------------------ evaluation

SUBSETS = {
    "covered": lambda d: d.covered,
    "covered_no_kg_edge": lambda d: d.covered & ~d.kg_any,
    "covered_single_node": lambda d: d.covered & (d.n_nodes == 1),
    "covered_single_node_no_kg_edge": lambda d: d.covered & (d.n_nodes == 1) & ~d.kg_any,
    "covered_single_node_no_direct_or_sibling_edge": lambda d: d.covered & (d.n_nodes == 1) & ~d.kg_any & ~d.kg_sibling,
    "covered_single_node_orig_train": lambda d: d.covered & (d.n_nodes == 1) & (d.orig_split == "train"),
    "covered_single_node_orig_test": lambda d: d.covered & (d.n_nodes == 1) & (d.orig_split == "test"),
}


def drug_stats(df: pd.DataFrame, group: str) -> pd.DataFrame:
    """Comparisons formed within `group`, summed to one row per drug (the bootstrap always resamples drugs)."""
    st = per_drug_stats(df.assign(drug=df[group]), MODELS)
    if st.empty:
        return st
    st["drug"] = st.drug.map(dict(zip(df[group], df["drugbank_id"])))
    cols = ["pairs"] + [f"{c}:{m}" for m in MODELS for c in ("conc", "tie")]
    return st.groupby("drug", as_index=False)[cols].sum()


def stat_fn(s):
    a = {m: pooled_auc(s, m) for m in MODELS}
    return {**a, **{f"{x}-{y}": a[x] - a[y] for x, y in DELTAS}}


def evaluate(oof: pd.DataFrame, design: str, r: int, n_boot: int) -> list:
    out = []
    base = oof[~oof.conflict].assign(drug=oof.drugbank_id)
    base["drug_fold"] = base.drugbank_id + "#" + base[f"fold_{design}_r{r}"].astype(str)
    basis, group = BASIS[design]
    for subset, sel in SUBSETS.items():
        st = drug_stats(base[sel(base)], group)
        if st.empty:
            continue
        pt, ci = stat_fn(st), cluster_bootstrap(st, stat_fn, n_boot=n_boot)
        out += [{"design": design, "repeat": r, "subset": subset, "basis": basis, "metric": k, "auc": v,
                 "ci_lo": ci[k][0], "ci_hi": ci[k][1], "n_drugs": len(st), "n_pairs": int(st.pairs.sum())}
                for k, v in pt.items()]
    return out


def leakage(pairs: pd.DataFrame) -> pd.DataFrame:
    cov = pairs[pairs.covered & ~pairs.conflict]
    rows = []
    for split in ("train", "test", "both", "all"):
        s = cov if split == "all" else cov[cov.orig_split == split]
        for sub, ss in (("covered", s), ("single_node", s[s.n_nodes == 1])):
            for lab, name in ((1, "approved"), (0, "failed")):
                x = ss[ss.label == lab]
                rows.append({"orig_split": split, "subset": sub, "label": name, "n_pairs": len(x),
                             "pct_kg_indication": 100 * x.kg_indication.mean() if len(x) else np.nan,
                             "pct_kg_any": 100 * x.kg_any.mean() if len(x) else np.nan,
                             "pct_kg_sibling": 100 * x.kg_sibling.mean() if len(x) else np.nan})
    return pd.DataFrame(rows)


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    summ = (res.groupby(["design", "subset", "basis", "metric"], sort=False)
            .agg(median=("auc", "median"), min=("auc", "min"), max=("auc", "max"),
                 median_ci_lo=("ci_lo", "median"), median_ci_hi=("ci_hi", "median"),
                 ci_excludes_0_pos=("ci_lo", lambda s: int((s > 0).sum())),
                 ci_excludes_0_neg=("ci_hi", lambda s: int((s < 0).sum())),
                 n_drugs=("n_drugs", "median"), n_pairs=("n_pairs", "median"), repeats=("repeat", "nunique"))
            .reset_index())
    summ.loc[~summ.metric.str.contains("-"), ["ci_excludes_0_pos", "ci_excludes_0_neg"]] = np.nan
    return summ


def table(summ: pd.DataFrame, path: Path) -> None:
    s = summ
    lines = ["| design | subset | drugs / comps | ours | TxGNN weak | prior | TxGNN − ours (k CI<0 / k CI>0) |",
             "|---|---|---|---|---|---|---|"]
    for (design, subset), g in s.groupby(["design", "subset"], sort=False):
        g = g.set_index("metric")
        f = lambda m: f"{g.loc[m, 'median']:.3f} [{g.loc[m, 'median_ci_lo']:.3f}, {g.loc[m, 'median_ci_hi']:.3f}]"
        d = g.loc["txgnn_weak-ours"]
        lines.append(f"| {design} | {subset} | {int(d.n_drugs)} / {int(d.n_pairs)} | {f('ours')} | {f('txgnn_weak')} | "
                     f"{f('prior')} | {f('txgnn_weak-ours')} ({int(d.ci_excludes_0_neg)}/{int(d.repeats)} · "
                     f"{int(d.ci_excludes_0_pos)}/{int(d.repeats)}) |")
    path.write_text("Medians over repeats; brackets = median of per-repeat 95% drug-cluster bootstrap CIs.\n\n"
                    + "\n".join(lines) + "\n")


# ------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 repeat, 200 bootstrap resamples")
    ap.add_argument("--designs", default="split,drug")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    designs = args.designs.split(",")
    repeats, n_boot, tag = (1, 200, "smoke") if args.smoke else (bp.REPEATS, N_BOOT, "full")

    tr, va, te = (ucv.load_split(p) for p in (ucv.TRAIN_PATH, ucv.VALIDATION_PATH, ucv.TEST_PATH))
    ucv.check_reproduction(tr, va, te)
    check_kg_flags()
    pool = bp.assign_folds(bp.load_pool())
    pairs = pd.read_parquet(CACHE / "pairs.parquet")
    cached = pd.read_parquet(CACHE / "pool.parquet")
    folds = [c for c in pool.columns if c.startswith("fold_")]
    assert (cached.candidate_id.values == pool.candidate_id.values).all() and \
        (cached[folds].values == pool[folds].values).all(), "folds differ from cache/pool.parquet; re-run stage 1"
    pairs = pairs.join(kg_flags(pairs))
    weak = pd.read_csv(CACHE / "txgnn_weak.csv", dtype={"tx_drug": str, "tx_node": str}, keep_default_na=False)
    ctrl = pd.read_csv(CACHE / "txgnn_ctrl.csv", dtype={"tx_drug": str, "tx_node": str}, keep_default_na=False)
    for d in (weak, ctrl):
        d["tx_node"] = d.tx_node.map(txc.norm)
    leak = leakage(pairs)
    leak.to_csv(HERE / f"leakage_{tag}.csv", index=False)

    rows, oofs = [], []
    for design in designs:
        for r in range(repeats):
            t0 = time.time()
            oof = pairs.join(score_ours(pool, pairs, design, r)).join(txgnn_pair_scores(pairs, weak, ctrl, design, r))
            oofs.append(oof.assign(design=design, repeat=r))
            res = evaluate(oof, design, r, n_boot)
            rows += res
            x = {(z["subset"], z["metric"]): z for z in res}
            msg = "  ".join(f"{s.replace('covered_', '')}: Δ {x[(s, 'txgnn_weak-ours')]['auc']:+.3f} "
                            f"[{x[(s, 'txgnn_weak-ours')]['ci_lo']:+.3f}, {x[(s, 'txgnn_weak-ours')]['ci_hi']:+.3f}]"
                            for s in ("covered", "covered_single_node", "covered_single_node_no_kg_edge"))
            print(f"{design} r{r} ({time.time() - t0:.0f}s)  TxGNN−ours  {msg}", flush=True)

    keep = ["drugbank_id", "key", "label", "orig_split", "covered", "n_nodes", "kg_any", "kg_indication", "kg_sibling",
            "design", "repeat", *MODELS]
    pd.concat(oofs, ignore_index=True)[keep].to_parquet(HERE / f"oof_{tag}.parquet", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(HERE / f"results_{tag}.csv", index=False)
    summ = summarize(res)
    summ.to_csv(HERE / f"summary_{tag}.csv", index=False)
    table(summ, HERE / f"results_table_{tag}.md")
    pd.set_option("display.width", 220)
    print("\n" + (HERE / f"results_table_{tag}.md").read_text())
    print(leak.round(1).to_string(index=False))
    print(f"\nwrote results_{tag}.csv, summary_{tag}.csv, results_table_{tag}.md, leakage_{tag}.csv, oof_{tag}.parquet")


if __name__ == "__main__":
    main()
