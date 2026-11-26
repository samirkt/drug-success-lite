#!/usr/bin/env python3
"""Our models vs TxGNN on within-drug disease selection, stratified by disease frequency in training.

Post-hoc over txgnn_comparison/ (no training, no TxGNN inference):
  * pairs   - txgnn_comparison/pairs.csv, the Table S7 basis (208 drugs / 1,644 (DrugBank id, ICD set) test pairs);
              evaluated on the TxGNN-covered subset (146 drugs / 785 pairs), where TxGNN has a score.
  * TxGNN   - weak mask (the pair's own KG edges removed), mean over the pair's TxGNN disease nodes, built by
              txgnn_comparison/run.py:load().
  * ours    - released repro full and molecule+disease models (repro/results/*_predictions.parquet), joined on
              opaque drug key + full ICD set and averaged over the pair's test rows.
  * base rate (M=1) - approval rate of repro train + validation programs (starts <= 2019) with the same set of
              3-character ICD codes, smoothed toward the training mean; unseen sets get the mean.
Frequency = n_match, the number of such training programs (as in disease_base_rate_selection/). In each bucket each
drug keeps only its pairs in that bucket and is scored if still mixed-outcome. Metrics: pooled within-drug AUROC
(ties 1/2, as txgnn_comparison) and tie-averaged top-1 hit (as disease_base_rate_selection). CIs: 1,000-replicate
drug-cluster bootstrap; deltas are paired, each with a two-sided bootstrap p. Interaction = (model - TxGNN) in sparse minus in common, drugs resampled
jointly.

    uv run python analysis/txgnn_by_frequency/run.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
from common import bootstrap_draws, ci_from_draws, p_from_draws  # noqa: E402

REPRO = ROOT / "repro"
M = 1
SELECTORS = {"full model": "full", "molecule + disease": "md", "TxGNN (weak mask)": "txgnn", "base rate (M=1)": "br"}
DELTAS = [("full", "txgnn"), ("md", "txgnn"), ("full", "md"), ("txgnn", "br"), ("full", "br"), ("md", "br")]
BUCKETS = {"all": (0, np.inf), "unseen (0)": (0, 0), "rare (1-4)": (1, 4), "sparse (0-4)": (0, 4),
           "uncommon (5-19)": (5, 19), "common (20+)": (20, np.inf)}
SPARSE, COMMON = "sparse (0-4)", "common (20+)"
EXPECT = {"scan": (208, 1644), "covered": (146, 785), "txgnn_auc": 0.6872611464968152, "ours_auc": 0.7089171974522293}


def import_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def flat(cell) -> list[str]:
    out = []

    def rec(x):
        if isinstance(x, (list, tuple, np.ndarray)):
            for y in x:
                rec(y)
        elif x is not None and str(x).strip():
            out.append(str(x).strip().upper())
    rec(cell)
    return out


def cat_key(codes) -> str:
    return ";".join(sorted({c[:3] for c in codes}))


def load() -> pd.DataFrame:
    tc = import_path("txgnn_comparison_run", HERE.parent / "txgnn_comparison" / "run.py")
    pairs = tc.load()[["drug", "icd_key", "label", "ours", "covered", "txgnn_weak"]]
    pairs = pairs.rename(columns={"txgnn_weak": "txgnn"})

    # repro scores per (opaque drug, full ICD set)
    idmap = pd.read_csv(ROOT / "data" / "repro_drug_id_map.csv")
    idmap = idmap[idmap["original_key"].str.startswith("db:")]
    opaque = dict(zip(idmap["original_key"].str[3:], idmap["opaque_key"]))
    test = pd.read_parquet(REPRO / "data" / "test.parquet", columns=["candidate_id", "label", "icd_codes"])
    for col, f in (("full", "full"), ("md", "molecule_disease")):
        p = pd.read_parquet(REPRO / "results" / f"{f}_predictions.parquet")
        assert (p["candidate_id"].to_numpy() == test["candidate_id"].to_numpy()).all()
        test[col] = p["y_proba"].to_numpy()
    test["d"] = test["candidate_id"].str.split("__").str[0]
    test["icd_key"] = test["icd_codes"].map(lambda c: ";".join(sorted(set(flat(c)))))
    rep = test.groupby(["d", "icd_key"]).agg(repro_label=("label", "mean"), full=("full", "mean"),
                                              md=("md", "mean"), n_rows=("label", "size")).reset_index()
    pairs["d"] = pairs["drug"].map(opaque)
    out = pairs.merge(rep, on=["d", "icd_key"], how="left", validate="one_to_one")
    assert out[["full", "md"]].notna().all().all(), "every TxGNN pair must match a repro test row"
    n_conflict = int((out["repro_label"] != out["label"]).sum())

    # training-only 3-char ICD-set base rate and n_match
    cols = ["label", "icd_codes"]
    train = pd.concat([pd.read_parquet(REPRO / "data" / f"{s}.parquet", columns=cols) for s in ("train", "validation")])
    train["cat"] = train["icd_codes"].map(lambda c: cat_key(flat(c)))
    g = float(train["label"].mean())
    agg = train.groupby("cat")["label"].agg(["sum", "count"])
    out["cat"] = out["icd_key"].str.split(";").map(cat_key)
    n = agg["count"].reindex(out["cat"]).fillna(0).to_numpy()
    s = agg["sum"].reindex(out["cat"]).fillna(0).to_numpy()
    out["n_match"] = n.astype(int)
    out["br"] = np.where(n > 0, (s + M * g) / np.maximum(n + M, 1e-12), g)
    print(f"{len(out)} pairs; {n_conflict} with a repro label disagreeing with pairs.csv (pairs.csv label used); "
          f"{(out['n_rows'] > 1).mean():.1%} averaged over >1 repro row; training mean {g:.3f}")
    return out


def per_drug(df: pd.DataFrame) -> pd.DataFrame:
    """One row per mixed-outcome drug: comparison count, per-selector concordant/tied counts, tie-averaged top-1 hit."""
    rows = []
    for drug, grp in df.groupby("drug"):
        y = grp["label"].to_numpy() == 1
        if y.all() or not y.any():
            continue
        row = {"drug": drug, "pairs": int(y.sum() * (~y).sum()), "n_cand": len(y), "random": float(y.mean())}
        for c in SELECTORS.values():
            sc = grp[c].to_numpy()
            d = sc[y][:, None] - sc[~y][None, :]
            row[f"conc:{c}"], row[f"tie:{c}"] = int((d > 0).sum()), int((d == 0).sum())
            row[f"hit:{c}"] = float(y[sc == sc.max()].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def auc(st: pd.DataFrame, c: str) -> float:
    p = st["pairs"].sum()
    return float((st[f"conc:{c}"].sum() + 0.5 * st[f"tie:{c}"].sum()) / p) if p else float("nan")


def metrics(st: pd.DataFrame) -> dict:
    out = {}
    for c in SELECTORS.values():
        out[f"auc|{c}"], out[f"top1|{c}"] = auc(st, c), float(st[f"hit:{c}"].mean())
    out["top1|random"] = float(st["random"].mean())
    for a, b in DELTAS:
        out[f"dauc|{a}-{b}"] = out[f"auc|{a}"] - out[f"auc|{b}"]
        out[f"dtop1|{a}-{b}"] = out[f"top1|{a}"] - out[f"top1|{b}"]
    return out


def summarise(st: pd.DataFrame, bucket: str) -> list:
    draws = bootstrap_draws(st, metrics)
    pt, ci, pv = metrics(st), ci_from_draws(draws), p_from_draws(draws)
    base = {"bucket": bucket, "n_drugs": len(st), "n_pairs": int(st["pairs"].sum()), "n_candidates": int(st["n_cand"].sum())}
    rows = []
    for k, v in pt.items():
        kind, what = k.split("|")
        rows.append({**base, "metric": kind, "selector": what, "estimate": v, "lo": ci[k][0], "hi": ci[k][1],
                     "p": pv[k] if kind.startswith("d") else np.nan})
    return rows


def interaction(a: pd.DataFrame, b: pd.DataFrame) -> list:
    m = a.merge(b, on="drug", how="outer", suffixes=("@a", "@b"))

    def sub(s, tag):
        cols = [c for c in s.columns if c.endswith(tag)]
        return s[cols].dropna(subset=[f"pairs{tag}"]).rename(columns=lambda c: c[: -len(tag)])

    def fn(s):
        ma, mb = metrics(sub(s, "@a")), metrics(sub(s, "@b"))
        return {f"{kind}|{x}-{y}": ma[f"{kind}|{x}-{y}"] - mb[f"{kind}|{x}-{y}"]
                for kind in ("dauc", "dtop1") for x, y in DELTAS}

    draws = bootstrap_draws(m, fn)
    pt, ci, pv = fn(m), ci_from_draws(draws), p_from_draws(draws)
    return [{"comparison": f"({k.split('|')[1]}) {SPARSE} minus {COMMON}", "metric": k.split("|")[0][1:],
             "estimate": v, "lo": ci[k][0], "hi": ci[k][1], "p": pv[k]} for k, v in pt.items()]


def main() -> None:
    df = load()
    def size(frame):  # (mixed-outcome drugs, approved-vs-failed comparisons), txgnn_comparison's n_drugs / n_pairs
        y = frame.groupby("drug")["label"].agg(["sum", "size"])
        y = y[(y["sum"] > 0) & (y["sum"] < y["size"])]
        return len(y), int((y["sum"] * (y["size"] - y["sum"])).sum())

    assert size(df) == EXPECT["scan"], f"pair set must reproduce the Table S7 basis, got {size(df)}"
    cov = df[df["covered"].astype(bool)].copy()
    assert cov["txgnn"].notna().all()
    assert size(cov) == EXPECT["covered"], f"covered subset must reproduce txgnn_comparison, got {size(cov)}"
    n_cov_pairs = size(cov)[1]  # comparisons
    st_all = per_drug(cov)
    assert abs(auc(st_all, "txgnn") - EXPECT["txgnn_auc"]) < 1e-9, "TxGNN weak must reproduce txgnn_comparison"
    ref = per_drug(cov.assign(md=cov["ours"]))
    assert abs(auc(ref, "md") - EXPECT["ours_auc"]) < 1e-9, "calibrated md must reproduce txgnn_comparison"
    assert abs(auc(st_all, "md") - EXPECT["ours_auc"]) < 0.01, auc(st_all, "md")
    print(f"covered: {len(st_all)} drugs / {n_cov_pairs} comparisons; TxGNN {auc(st_all, 'txgnn'):.3f} (expect 0.687), "
          f"repro md {auc(st_all, 'md'):.3f} (txgnn_comparison calibrated md 0.709)")

    rows, st = [], {}
    for b, (lo, hi) in BUCKETS.items():
        st[b] = per_drug(cov[cov["n_match"].between(lo, hi)])
        print(f"{b:16s} {len(st[b]):4d} drugs  {int(st[b]['pairs'].sum()) if len(st[b]) else 0:5d} comparisons")
        if len(st[b]) >= 2:
            rows += summarise(st[b], b)
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "results.csv", index=False)
    inter = pd.DataFrame(interaction(st[SPARSE], st[COMMON]))
    inter.to_csv(HERE / "interaction.csv", index=False)

    pd.set_option("display.width", 220)
    f = lambda x: f"{x:+.3f}" if abs(x) < 1 else f"{x:.3f}"  # noqa: E731
    for kind in ("auc", "top1"):
        w = res[res["metric"] == kind].pivot_table(index="bucket", columns="selector", values="estimate", sort=False)
        print(f"\n{kind}:\n" + w.to_string(float_format=lambda x: f"{x:.3f}"))
    d = res[res["metric"].isin(["dauc", "dtop1"]) & res["selector"].isin(["full-txgnn", "md-txgnn", "txgnn-br"])]
    print("\n" + d[["bucket", "n_drugs", "metric", "selector", "estimate", "lo", "hi"]].to_string(index=False, float_format=f))
    print("\n" + inter.to_string(index=False, float_format=f))


if __name__ == "__main__":
    main()
