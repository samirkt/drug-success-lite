"""Shared evaluation harness for the validation experiments (PROTOCOL 1.4-1.6). Used by E1-E4.

One table `t`: one row per program with columns label, drug and one score column per method (higher = more likely
approved). Every method in a call is evaluated on exactly the same rows, and one drug-cluster bootstrap resample is
shared by every method, so all differences are paired.

  ranking(t, methods, ref, ...)      top-X% approval rate (X = 1..100, tie-fractional), AUROC, PR-AUC; levels,
                                     paired differences vs `ref` (and extra pairs), percentile CIs, two-sided p.
  calibration(t, prob_cols, ref, ...) Brier, calibration slope and ECE (10 equal-frequency bins) with CIs, and paired
                                     Brier differences vs `ref`. Use on the mature (2020-21) cohort only.
  holm(p)                            Holm step-down adjusted p-values.

The draw sequence (numpy default_rng(seed); counts = bincount(integers(0, n_drugs, n_drugs))) and the top-X% / AUROC
/ PR formulas are those of paper_figures/fig3_program_prioritization/run_selection.py and
analysis/baseline_incremental_value/core.py, so with B = 1,000 the harness reproduces Fig 3 exactly (checked by
validation/e2/run.py:gate before any new result is computed).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis" / "baseline_incremental_value"))
import core as C  # noqa: E402

PCTS = np.arange(1, 101)
REPORT_PCTS = (5, 10, 20, 50)
LEVEL = 0.95
Q = [(1 - LEVEL) / 2 * 100, (1 + LEVEL) / 2 * 100]


# ── point metrics on weighted rows (weights = drug bootstrap counts) ──────────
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


def _check(t: pd.DataFrame, cols) -> None:
    missing = [c for c in ["label", "drug", *cols] if c not in t]
    assert not missing, f"missing columns {missing}"
    assert t[list(cols)].notna().all().all(), "NaN score: every method must score every row"
    assert t["candidate_id"].is_unique if "candidate_id" in t else True


def draws(t: pd.DataFrame, B: int, seed: int):
    codes, drugs = pd.factorize(t["drug"])
    nd = len(drugs)
    rng = np.random.default_rng(seed)
    return codes, nd, (np.bincount(rng.integers(0, nd, nd), minlength=nd) for _ in range(B))


def p_two_sided(d: np.ndarray) -> float:
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def holm(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, (m - i) * p[j])
        adj[j] = min(1.0, running)
    return adj


# ── ranking metrics ───────────────────────────────────────────────────────────
def ranking(t: pd.DataFrame, methods: list[str], ref: str | None = None, *, pairs: list[tuple[str, str]] = (),
            B: int = 2000, seed: int = 0, include_random: bool = True):
    """Returns (curves, levels, diffs).
    curves: method x pct (1..100) approval rate with CI.
    levels: method x metric (top5/10/20/50, auroc, pr_auc) with CI.
    diffs:  (a - b) for every method vs ref plus `pairs`, per metric, with CI and two-sided p."""
    t = t.reset_index(drop=True)
    _check(t, methods)
    y = t["label"].to_numpy(dtype=float)
    pre = {m: C.prep(y, t[m].to_numpy(dtype=float)) for m in methods}
    names = list(methods) + (["random"] if include_random else [])
    codes, nd, gen = draws(t, B, seed)

    def once(counts):
        w = counts[codes].astype(float)
        cur, disc = [], []
        for m in methods:
            order, ys, starts = pre[m]
            cur.append(curve(ys, starts, w[order]))
            disc.append(C.metrics_weighted(ys, starts, w[order])[:2])  # roc, pr
        if include_random:
            cur.append(np.full(len(PCTS), (w * y).sum() / w.sum()))
            disc.append(np.array([0.5, (w * y).sum() / w.sum()]))
        return np.stack(cur), np.stack(disc)

    pc, pd_ = once(np.ones(nd, dtype=int))
    bc, bd = zip(*(once(c) for c in gen))
    bc, bd = np.stack(bc), np.stack(bd)
    lo, hi = np.percentile(bc, Q, axis=0)
    curves = pd.DataFrame([{"method": m, "pct_selected": p, "approval_rate": pc[i, k], "lo": lo[i, k], "hi": hi[i, k]}
                           for i, m in enumerate(names) for k, p in enumerate(PCTS)])

    # metric matrix: top-X at REPORT_PCTS then auroc, pr_auc
    mets = [f"top{p}" for p in REPORT_PCTS] + ["auroc", "pr_auc"]
    ks = [p - 1 for p in REPORT_PCTS]
    P = np.concatenate([pc[:, ks], pd_], axis=1)
    Bm = np.concatenate([bc[:, :, ks], bd], axis=2)
    blo, bhi = np.percentile(Bm, Q, axis=0)
    levels = pd.DataFrame([{"method": m, "metric": mt, "estimate": P[i, j], "lo": blo[i, j], "hi": bhi[i, j]}
                           for i, m in enumerate(names) for j, mt in enumerate(mets)])
    idx = {m: i for i, m in enumerate(names)}
    all_pairs = ([(m, ref) for m in names if ref is not None and m != ref] + list(pairs))
    rows = []
    for a, b in dict.fromkeys(all_pairs):
        d_pt = P[idx[a]] - P[idx[b]]
        d_bt = Bm[:, idx[a]] - Bm[:, idx[b]]
        dlo, dhi = np.percentile(d_bt, Q, axis=0)
        for j, mt in enumerate(mets):
            rows.append({"a": a, "b": b, "metric": mt, "diff": d_pt[j], "lo": dlo[j], "hi": dhi[j],
                         "p": p_two_sided(d_bt[:, j])})
    diffs = pd.DataFrame(rows)
    meta = {"n_programs": len(t), "n_drugs": nd, "n_approved": int(y.sum()), "prevalence": float(y.mean()), "B": B}
    for df in (curves, levels, diffs):
        for k, v in meta.items():
            df[k] = v
    return curves, levels, diffs


# ── probability metrics (mature cohort only) ──────────────────────────────────
def _slope(y, p, w):
    """Calibration slope: weighted logistic regression of y on logit(p) (Newton, 2 parameters)."""
    x = C.logit(p)
    X = np.column_stack([np.ones_like(x), x])
    beta = np.array([0.0, 1.0])
    for _ in range(50):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        g = X.T @ (w * (y - mu))
        H = (X * (w * mu * (1 - mu))[:, None]).T @ X
        step = np.linalg.solve(H + 1e-9 * np.eye(2), g)
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    return beta[1]


def _ece(y, p, w, bins_idx, n_bins=10):
    tot = w.sum()
    e = 0.0
    for b in range(n_bins):
        m = bins_idx == b
        wb = w[m].sum()
        if wb > 0:
            e += wb / tot * abs((w[m] * y[m]).sum() / wb - (w[m] * p[m]).sum() / wb)
    return e


def calibration(t: pd.DataFrame, prob_cols: list[str], ref: str | None = None, *, B: int = 2000, seed: int = 0,
                n_bins: int = 10):
    """Returns (levels, diffs). levels: method x {brier, slope, ece, mean_pred}. diffs: Brier(a) - Brier(ref).
    ECE bins are equal-frequency on the unweighted point-estimate predictions and kept fixed across resamples."""
    t = t.reset_index(drop=True)
    _check(t, prob_cols)
    y = t["label"].to_numpy(dtype=float)
    probs = {m: np.clip(t[m].to_numpy(dtype=float), 1e-6, 1 - 1e-6) for m in prob_cols}
    bins = {m: np.minimum((pd.Series(p).rank(method="first").to_numpy() - 1) * n_bins // len(p), n_bins - 1)
            .astype(int) for m, p in probs.items()}
    codes, nd, gen = draws(t, B, seed)

    def once(counts):
        w = counts[codes].astype(float)
        out = []
        for m in prob_cols:
            p = probs[m]
            out.append([(w * (p - y) ** 2).sum() / w.sum(), _slope(y, p, w), _ece(y, p, w, bins[m], n_bins),
                        (w * p).sum() / w.sum()])
        return np.array(out)

    pt = once(np.ones(nd, dtype=int))
    bt = np.stack([once(c) for c in gen])
    lo, hi = np.percentile(bt, Q, axis=0)
    mets = ["brier", "slope", "ece", "mean_pred"]
    levels = pd.DataFrame([{"method": m, "metric": mt, "estimate": pt[i, j], "lo": lo[i, j], "hi": hi[i, j]}
                           for i, m in enumerate(prob_cols) for j, mt in enumerate(mets)])
    rows = []
    if ref is not None:
        r = prob_cols.index(ref)
        for i, m in enumerate(prob_cols):
            if m == ref:
                continue
            d = bt[:, i, 0] - bt[:, r, 0]
            dlo, dhi = np.percentile(d, Q)
            rows.append({"a": m, "b": ref, "metric": "brier", "diff": pt[i, 0] - pt[r, 0], "lo": dlo, "hi": dhi,
                         "p": p_two_sided(d)})
    meta = {"n_programs": len(t), "n_drugs": nd, "n_approved": int(y.sum()), "observed_rate": float(y.mean()),
            "B": B}
    levels = levels.assign(**meta)
    diffs = pd.DataFrame(rows).assign(**meta)
    return levels, diffs


def reliability(t: pd.DataFrame, col: str, n_bins: int = 10) -> pd.DataFrame:
    """Equal-frequency reliability-curve points (mean predicted vs observed) for one probability column."""
    p = t[col].to_numpy(dtype=float)
    b = np.minimum((pd.Series(p).rank(method="first").to_numpy() - 1) * n_bins // len(p), n_bins - 1).astype(int)
    df = pd.DataFrame({"bin": b, "pred": p, "obs": t["label"].to_numpy(dtype=float)})
    g = df.groupby("bin").agg(mean_pred=("pred", "mean"), observed=("obs", "mean"), n=("obs", "size")).reset_index()
    return g.assign(method=col)
