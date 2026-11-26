#!/usr/bin/env python3
"""Novel-molecule slice, cross-validated: leave-one-drug-out (unseen) vs leave-one-pair-out (seen) within-drug AUROC.

    uv run python analysis/novel_molecule_lodo/run.py              # full run (resumable; see cache/)
    uv run python analysis/novel_molecule_lodo/run.py --smoke      # 30 drugs, 20 seen rounds
    uv run python analysis/novel_molecule_lodo/run.py --bench 8    # time 8 full-model LODO fits and exit

Why: novel_molecule_slice/ has only 8 eligible unseen drugs (38 pairs) in the temporal test set, so its unseen CI is
[0.50, 0.94]. This re-asks the seen-vs-unseen question over the whole repro pool (14,134 rows, 711 mixed-outcome
drugs, 28,705 comparisons) in one deterministic run.

Design:
* Models: full (molecule, disease, target, pathway, admet; the abl_mdtpa feature set), molecule+disease (the served
  recipe), both via repro `train.fit_model` with early-stopping validation carved as in production; plus the
  smoothed ICD-set disease prior (pseudocount 10). Helpers are reused from unseen_drug_cv/run.py. Raw scores.
* UNSEEN (leave-one-drug-out): for each mixed-outcome drug, train on every other drug's rows and score its rows.
* SEEN (leave-one-pair-out, batched in rounds): each drug's approved x failed comparisons get a fixed random order;
  round k holds out the k-th comparison of every drug that has one (2 rows per drug) and trains on everything else.
  Every comparison is scored by one model that excludes both of its rows but keeps the drug's other rows. Drugs with
  exactly 2 rows would keep none, so they are not in the seen arm.
* Bases: `unseen_all` = LODO over all mixed drugs; `paired` = the seen-arm comparisons, scored by both arms, so
  seen - unseen is paired on identical comparisons.
* Metric: pooled (pair-weighted) and drug-macro within-drug AUROC; paired drug-cluster bootstrap (common.py,
  n_boot=1000, seed=0).
Caveat: CV mixes time periods (a held-out drug can be scored by a model trained on later programs).
Outputs: oof_unseen_<tag>.parquet, pairs_seen_<tag>.parquet, results_<tag>.csv.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import lodo_core as core  # noqa: E402
from common import cluster_bootstrap, per_drug_stats, pooled_auc  # noqa: E402

MODELS = ["full", "md", "prior"]
DELTAS = [("full_unseen", "prior_unseen"), ("md_unseen", "prior_unseen"), ("full_unseen", "md_unseen"),
          ("full_seen", "full_unseen"), ("md_seen", "md_unseen"), ("full_seen", "md_seen"),
          ("prior_seen", "prior_unseen")]
CACHE = HERE / "cache"


def chunks(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def run_all(kind, tids, drugs, args, tag) -> dict:
    """Run every (model, chunk of tasks) not already cached; return {model: frame(task, row, score)}."""
    d = CACHE / tag
    d.mkdir(parents=True, exist_ok=True)
    jobs, files = [], {m: [] for m in MODELS}
    for m in MODELS:
        size = args.chunk if m != "prior" else max(len(tids), 1)  # the prior needs no fitting: one chunk
        for i, c in enumerate(chunks(tids, size)):
            out = d / f"{kind}_{m}_{i:05d}.parquet"
            files[m].append(out)
            if not out.exists():
                jobs.append((m, c, str(out)))
    n_fits = sum(len(c) for m, c, _ in jobs if m != "prior")
    print(f"[{kind}] {len(tids)} tasks x {len(MODELS)} models: {len(jobs)} chunks to run ({n_fits} fits), "
          f"{sum(len(v) for v in files.values()) - len(jobs)} cached", flush=True)
    if jobs:
        t0, done = time.time(), 0
        gen = Parallel(n_jobs=args.workers, return_as="generator_unordered")(
            delayed(core.run_chunk)(kind, c, m, drugs, args.threads, out) for m, c, out in jobs)
        for _ in gen:
            done += 1
            if done % max(1, len(jobs) // 20) == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"  [{kind}] {done}/{len(jobs)} chunks, {el / 60:.1f} min elapsed, "
                      f"~{el / done * (len(jobs) - done) / 60:.1f} min left", flush=True)
    return {m: pd.concat([pd.read_parquet(f) for f in files[m]], ignore_index=True) for m in MODELS}


def pair_stats(pairs: pd.DataFrame, models) -> pd.DataFrame:
    """One row per drug from pair-level scores (columns pos:<m>, neg:<m>), in common.per_drug_stats' format."""
    cols = {"pairs": ("drug", "size")}
    tmp = pairs[["drug"]].copy()
    for m in models:
        tmp[f"conc:{m}"] = (pairs[f"pos:{m}"] > pairs[f"neg:{m}"]).astype(int)
        tmp[f"tie:{m}"] = (pairs[f"pos:{m}"] == pairs[f"neg:{m}"]).astype(int)
        cols[f"conc:{m}"] = (f"conc:{m}", "sum")
        cols[f"tie:{m}"] = (f"tie:{m}", "sum")
    return tmp.groupby("drug", as_index=False).agg(**cols)


def evaluate(stats: pd.DataFrame, models, basis: str) -> list:
    def fn(s):
        a = {m: pooled_auc(s, m) for m in models}
        macro = {f"macro:{m}": float(((s[f"conc:{m}"] + 0.5 * s[f"tie:{m}"]) / s.pairs).mean()) for m in models}
        dd = {f"{x}-{y}": a[x] - a[y] for x, y in DELTAS if x in a and y in a}
        dm = {f"macro:{x}-{y}": macro[f"macro:{x}"] - macro[f"macro:{y}"] for x, y in DELTAS if x in a and y in a}
        return {**a, **dd, **macro, **dm}

    pt, ci = fn(stats), cluster_bootstrap(stats, fn)
    return [{"basis": basis, "metric": k, "auc": v, "ci_lo": ci[k][0], "ci_hi": ci[k][1],
             "n_drugs": len(stats), "n_pairs": int(stats.pairs.sum())} for k, v in pt.items()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="30 random mixed drugs, first 20 seen rounds")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--threads", type=int, default=2, help="XGBoost threads per fit")
    ap.add_argument("--chunk", type=int, default=20, help="fits per cached chunk")
    ap.add_argument("--bench", type=int, default=0, help="time this many full-model LODO fits, then exit")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    tag = "smoke" if args.smoke else "full"

    core.set_threads(args.threads)
    core.ucv.check_reproduction(*core.splits())  # recipe check under the per-fit thread setting used below
    df = core.pool()
    drugs = core.mixed_drugs(df)
    if args.smoke:
        drugs = sorted(np.random.default_rng(0).choice(drugs, 30, replace=False).tolist())
    drugs = tuple(drugs)
    sch = core.seen_schedule(drugs)
    rounds = list(range(int(sch["round"].max()) + 1))
    if args.smoke:
        rounds = rounds[:20]
        sch = sch[sch["round"].isin(rounds)]
    print(f"pool: {len(df)} rows, {df.drug.nunique()} drugs; unseen arm {len(drugs)} drugs; seen arm "
          f"{sch.drug.nunique()} drugs, {len(sch)} comparisons in {len(rounds)} rounds; "
          f"{args.workers} workers x {args.threads} threads", flush=True)

    if args.bench:
        t0 = time.time()
        Parallel(n_jobs=args.workers)(delayed(core.run_task)("lodo", d, "full", drugs, args.threads)
                                      for d in drugs[:args.bench])
        el = time.time() - t0
        n_fits = 2 * (len(drugs) + len(rounds))
        print(f"bench: {args.bench} fits in {el:.1f}s -> {el / args.bench:.2f}s/fit at this parallelism; "
              f"full run of {n_fits} fits ~{el / args.bench * n_fits / 60:.0f} min")
        return

    # unseen arm: row-level scores (one model per held-out drug)
    res = run_all("lodo", list(drugs), drugs, args, tag)
    oof = df.loc[df.drug.isin(drugs), ["candidate_id", "drug", "label", "start_year"]].copy()
    for m in MODELS:
        s = res[m].set_index("row")["score"]
        assert s.index.is_unique and set(s.index) == set(oof.index)
        oof[f"{m}_unseen"] = s.reindex(oof.index).to_numpy()
    oof.to_parquet(HERE / f"oof_unseen_{tag}.parquet")

    # seen arm: pair-level scores (one model per round), joined to the unseen scores of the same rows
    res = run_all("seen", rounds, drugs, args, tag)
    pairs = sch.copy()
    for m in MODELS:
        s = res[m].set_index(["task", "row"])["score"]
        assert s.index.is_unique
        for side in ("pos", "neg"):
            pairs[f"{side}:{m}_seen"] = s.reindex(pd.MultiIndex.from_arrays([pairs["round"], pairs[side]])).to_numpy()
            pairs[f"{side}:{m}_unseen"] = oof[f"{m}_unseen"].reindex(pairs[side]).to_numpy()
    assert pairs.notna().all().all()
    pairs.to_parquet(HERE / f"pairs_seen_{tag}.parquet", index=False)

    unseen_models = [f"{m}_unseen" for m in MODELS]
    both = [f"{m}_{c}" for m in MODELS for c in ("seen", "unseen")]
    rows = evaluate(per_drug_stats(oof, unseen_models), unseen_models, "unseen_all")
    rows += evaluate(pair_stats(pairs, both), both, "paired")
    out = pd.DataFrame(rows)
    out.to_csv(HERE / f"results_{tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + out[~out.metric.str.startswith("macro")].round(4).to_string(index=False))
    print(f"\nwrote oof_unseen_{tag}.parquet, pairs_seen_{tag}.parquet, results_{tag}.csv")


if __name__ == "__main__":
    main()
