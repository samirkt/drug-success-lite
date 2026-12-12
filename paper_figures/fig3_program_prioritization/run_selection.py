#!/usr/bin/env python3
"""Approval rate among the top X% of programs, X = 1..100, on the 2,637-program temporal test set.

Scores: released repro models (full, molecule + disease) and historical approval-rate baselines (disease, drug,
fitted combined; pseudocount M = 1), all from analysis/baseline_incremental_value. Random = the overall approval
rate. Ties at a cutoff count fractionally (as core.metrics_weighted). CIs: 1,000-replicate drug-cluster bootstrap,
seed 0, the same draws as core.bootstrap, shared by every method so model - baseline gaps are paired.

The whole analysis is run twice: on every test program, and on programs that started in 2020-2021 (ranked again within
that group). Later start years mostly contain programs that already got approved, so their approval rate is inflated.

Both groups are then repeated on the programs TxGNN can score (files *_txgnn*), adding TxGNN as a baseline. TxGNN
scores are the weak-mask, Platt-calibrated column of analysis/brier_comparison/scores.parquet (run that first); every
method is ranked again within the covered programs, so all methods select from the same programs.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/fig3_program_prioritization/run_selection.py      # ~20 s; writes data/*.csv
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"
REPO = HERE.parent.parent
BIV = REPO / "analysis" / "baseline_incremental_value"
sys.path.insert(0, str(BIV))
import core as C  # noqa: E402

M = 1
PCTS = np.arange(1, 101)
AT = 10  # highlighted selection threshold (%)
THRESHOLDS = [5, 10, 20, 50]  # bar-chart thresholds (%); comparisons{suffix}.csv
METHODS = {  # column -> display label
    "full": "Our model (full)",
    "md": "Our model (molecule + disease)",
    "combined": "Historical combined rate",
    "drug_rate": "Historical drug rate",
    "disease": "Historical disease rate",
}
TXGNN = {"txgnn": "TxGNN"}
MODELS = ["full", "md"]
BASELINES = ["combined", "drug_rate", "disease"]
COHORTS = {  # name -> (file suffix, start years, TxGNN-covered only, (programs, drugs, approved))
    "all": ("", None, False, (2637, 1137, 624)),
    "2020-2021": ("_2020_2021", (2020, 2021), False, (1486, 798, 210)),
    "all, TxGNN covered": ("_txgnn", None, True, (1564, 723, 374)),
    "2020-2021, TxGNN covered": ("_txgnn_2020_2021", (2020, 2021), True, (878, 512, 126)),
}
Q = [(1 - C.LEVEL) / 2 * 100, (1 + C.LEVEL) / 2 * 100]


def load_biv_run():
    spec = importlib.util.spec_from_file_location("biv_run", BIV / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def curve(ys: np.ndarray, starts: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Approval rate among the top PCTS% of weighted programs; tied scores at a cutoff count fractionally."""
    pos = np.add.reduceat(w * ys, starts)
    wt = np.add.reduceat(w, starts)
    cp, cw = np.cumsum(pos), np.cumsum(wt)
    k = PCTS / 100 * cw[-1]
    j = np.minimum(np.searchsorted(cw, k, side="left"), len(cw) - 1)
    prev_w = np.where(j > 0, cw[j - 1], 0.0)
    prev_p = np.where(j > 0, cp[j - 1], 0.0)
    frac = np.divide(k - prev_w, wt[j], out=np.zeros_like(k), where=wt[j] > 0)
    return (prev_p + frac * pos[j]) / k


def analyze(t: pd.DataFrame, methods: dict = METHODS, baselines: list = BASELINES
            ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(curves, improvement, comparisons) for one group of programs. improvement has every model x baseline at AT%;
    comparisons has every model x baseline at each of THRESHOLDS (unadjusted two-sided bootstrap p)."""
    t = t.reset_index(drop=True)
    y = t["label"].to_numpy(dtype=float)
    codes, drugs = pd.factorize(t["drug"])
    nd = len(drugs)
    pre = {m: C.prep(y, t[m].to_numpy(dtype=float)) for m in methods}

    def once(counts: np.ndarray) -> np.ndarray:
        w = counts[codes].astype(float)
        rows = [curve(pre[m][1], pre[m][2], w[pre[m][0]]) for m in methods]
        rows.append(np.full(len(PCTS), (w * y).sum() / w.sum()))  # random = overall rate
        return np.stack(rows)

    names = list(methods) + ["random"]
    point = once(np.ones(nd, dtype=int))
    rng = np.random.default_rng(0)  # same draw sequence as core.bootstrap(seed=0)
    boot = np.stack([once(np.bincount(rng.integers(0, nd, nd), minlength=nd)) for _ in range(C.N_BOOT)])
    lo, hi = np.percentile(boot, Q, axis=0)

    labels = {**methods, "random": "Random selection"}
    cur = pd.DataFrame([{"method": m, "label": labels[m], "pct_selected": p, "approval_rate": point[i, k],
                         "lo": lo[i, k], "hi": hi[i, k]}
                        for i, m in enumerate(names) for k, p in enumerate(PCTS)])

    idx = {m: i for i, m in enumerate(names)}

    def compare(pct: int) -> list[dict]:
        k = pct - 1
        # strongest drawn baseline at pct, chosen on the point estimate and held fixed across resamples
        best = max(baselines, key=lambda m: point[idx[m], k])
        rows = []
        for m in MODELS:
            for base in baselines:
                a, bb = idx[m], idx[base]
                rel_b = boot[:, a, k] / boot[:, bb, k] - 1
                pp_b = boot[:, a, k] - boot[:, bb, k]
                p = float(min(1.0, 2 * min((pp_b <= 0).mean(), (pp_b >= 0).mean())))
                rows.append({"model": m, "model_label": labels[m], "baseline": base, "baseline_label": labels[base],
                             "pct_selected": pct, "model_rate": point[a, k], "baseline_rate": point[bb, k],
                             "rel_improvement": point[a, k] / point[bb, k] - 1,
                             "rel_lo": np.percentile(rel_b, Q[0]), "rel_hi": np.percentile(rel_b, Q[1]),
                             "pp_gap": point[a, k] - point[bb, k],
                             "pp_lo": np.percentile(pp_b, Q[0]), "pp_hi": np.percentile(pp_b, Q[1]), "p": p,
                             "strongest_baseline": base == best})
        return rows

    imp = pd.DataFrame(compare(AT))
    comp = pd.DataFrame([r for pct in THRESHOLDS for r in compare(pct)])
    return cur, imp, comp


def reference(t: pd.DataFrame) -> pd.DataFrame:
    """Levels and gaps from core.bootstrap: a separate calculation to check analyze() against."""
    u = t.reset_index(drop=True)
    res = C.bootstrap([u], C.SCORERS, C.PAIRS, seed=0)
    return pd.DataFrame(C.tidy([C.unit_meta(u)], C.SCORERS, C.PAIRS, *res))


def check(cur: pd.DataFrame, imp: pd.DataFrame, comp: pd.DataFrame, ref: pd.DataFrame, base: float) -> None:
    assert np.allclose(cur.loc[cur["pct_selected"] == 100, "approval_rate"], base), "curves must meet at 100%"
    for pct in (10, 20, 50):
        for m in METHODS:  # TxGNN is not in the reference calculation
            met = f"rate{pct}"
            r = ref.query("kind == 'level' and scorer == @m and metric == @met").iloc[0]
            c = cur.query("method == @m and pct_selected == @pct").iloc[0]
            assert np.allclose([c.approval_rate, c.lo, c.hi], [r.estimate, r.lo, r.hi], atol=1e-9), (m, pct)
    for row in imp[imp["baseline"].isin(BASELINES)].itertuples():
        sc = f"{row.model} - {row.baseline}"
        r = ref.query("kind == 'delta' and scorer == @sc and metric == 'rate10'").iloc[0]
        assert np.allclose([row.pp_gap, row.pp_lo, row.pp_hi], [r.estimate, r.lo, r.hi], atol=1e-9), sc
    for row in comp[comp["pct_selected"].isin([10, 20, 50]) & comp["baseline"].isin(BASELINES)].itertuples():
        sc, met = f"{row.model} - {row.baseline}", f"rate{row.pct_selected}"
        r = ref.query("kind == 'delta' and scorer == @sc and metric == @met").iloc[0]
        assert np.allclose([row.pp_gap, row.pp_lo, row.pp_hi], [r.estimate, r.lo, r.hi], atol=1e-9), (sc, met)
    at = comp[comp["pct_selected"] == AT].reset_index(drop=True)
    assert np.allclose(at[["pp_gap", "p"]], imp[["pp_gap", "p"]]), "comparisons at AT% must equal improvement"


def load_scores() -> tuple[pd.DataFrame, np.ndarray]:
    """(t, start year): every temporal test program with model scores, historical rates and TxGNN."""
    R = load_biv_run()
    train, test = R.load()
    b, _ = C.baselines(train, test, M, grouped=False, seed=0)  # training labels only; one fit serves both groups
    t = pd.concat([test, b], axis=1)
    dates = pd.read_parquet(REPO / "repro" / "data" / "test.parquet", columns=["candidate_id", "earliest_start_date"])
    assert (dates["candidate_id"].to_numpy() == t["candidate_id"].to_numpy()).all()
    year = pd.to_datetime(dates["earliest_start_date"]).dt.year.to_numpy()
    sc = pd.read_parquet(REPO / "analysis" / "brier_comparison" / "scores.parquet",
                         columns=["candidate_id", "label", "txgnn"])
    assert (sc["candidate_id"].to_numpy() == t["candidate_id"].to_numpy()).all()
    assert (sc["label"].to_numpy() == t["label"].to_numpy()).all()
    t["txgnn"] = sc["txgnn"].to_numpy()
    return t, year


def main() -> None:
    t, year = load_scores()
    for name, (suffix, years, covered, expected) in COHORTS.items():
        keep = np.ones(len(t), bool) if years is None else (year >= years[0]) & (year <= years[1])
        if covered:
            keep &= t["txgnn"].notna().to_numpy()
        u = t[keep]
        assert (len(u), u["drug"].nunique(), int(u["label"].sum())) == expected, f"unexpected cohort: {name}"
        base = expected[2] / expected[0]
        methods, baselines = (({**METHODS, **TXGNN}, BASELINES + list(TXGNN)) if covered else (METHODS, BASELINES))
        cur, imp, comp = analyze(u, methods, baselines)
        if years is None and not covered:
            ref = pd.read_csv(BIV / "results_temporal.csv").query("variant == 'all' and M == @M")
        else:
            ref = reference(u)
        check(cur, imp, comp, ref, base)
        out = imp
        if years is None and not covered:  # keeps its original layout: strongest baseline only
            out = imp[imp["strongest_baseline"]].drop(columns="strongest_baseline")
        cur.to_csv(OUT / f"curves{suffix}.csv", index=False)
        if not covered:
            out.to_csv(OUT / f"improvement_at_{AT}{suffix}.csv", index=False)
        comp.to_csv(OUT / f"comparisons{suffix}.csv", index=False)

        print(f"\n== {name}: {len(u)} programs, {u['drug'].nunique()} drugs, overall approval rate {base:.3f}")
        print(cur[cur.pct_selected.isin([1, 5, 10, 20, 50, 100])]
              .pivot(index="pct_selected", columns="method", values="approval_rate").round(3).to_string())
        print(cur[cur.pct_selected == AT].to_string(index=False))
        print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print(comp[["model", "baseline", "pct_selected", "pp_gap", "pp_lo", "pp_hi", "p"]]
              .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print("checks passed: matches the reference calculation at 10/20/50% (levels and gaps, all methods but "
              "TxGNN); all curves meet at 100%")


if __name__ == "__main__":
    main()
