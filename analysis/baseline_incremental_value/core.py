"""Shared pieces: historical-rate baselines, tie-aware ROC/PR/top-k enrichment, paired drug-cluster bootstrap.

Baselines (all from training-period labels only):
  disease   : smoothed approval rate of training programs with the same sorted set of 3-character ICD categories,
              (approved + M*g) / (n + M), g = training mean; no match -> g.
  drug      : the same, keyed on the drug (its other training programs); no history -> g ("unavailable").
  combined  : logistic regression on [logit(disease rate), logit(drug rate)]. Training rates are out-of-fold
              (inner 5-fold) so the training row's own label is never in its own features.
  combined_add : logit(disease) + logit(drug), no fitting (naive additive log-odds; rank-equivalent to a
              logit(g)-centred sum).
Metrics: ROC-AUC, PR-AUC (sklearn definitions, ties as thresholds) and approval enrichment in the top 10/20/50% of
programs: the approval rate among them and the lift over the base rate. Tied scores at a cutoff are included
fractionally. All are computed with integer row weights (the drug's bootstrap count) over a single score sort, so one
drug resample serves every scorer and every metric, making the model - baseline deltas paired.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

FRACS = (0.1, 0.2, 0.5)
METRICS = ["roc", "pr"] + [f"rate{int(f * 100)}" for f in FRACS] + [f"lift{int(f * 100)}" for f in FRACS]
N_BOOT = 1000
LEVEL = 0.95


def flat(cell) -> list:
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


def exact_key(codes) -> str:
    return ";".join(sorted(set(codes)))


# ── baselines ────────────────────────────────────────────────────────────────
def smooth_rate(train_key, train_y, test_key, M: float):
    """(rate, n_match) per test row. rate = (sum + M*g)/(n + M); no training match -> g."""
    train_key, test_key = np.asarray(train_key), np.asarray(test_key)
    y = np.asarray(train_y, dtype=float)
    g = float(y.mean())
    agg = pd.DataFrame({"k": train_key, "y": y}).groupby("k")["y"].agg(["sum", "count"])
    n = agg["count"].reindex(test_key).fillna(0).to_numpy()
    s = agg["sum"].reindex(test_key).fillna(0).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(n > 0, (s + M * g) / (n + M), g)
    return rate, n.astype(int)


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def baselines(train: pd.DataFrame, test: pd.DataFrame, M: float, *, grouped: bool, seed: int) -> pd.DataFrame:
    """train/test need columns drug, cat, label. Returns test-aligned disease, drug_rate, combined, combined_add, n_drug."""
    rd, n_dis = smooth_rate(train["cat"], train["label"], test["cat"], M)
    rs, n_drug = smooth_rate(train["drug"], train["label"], test["drug"], M)
    # combined: out-of-fold training rates. Grouped (by drug) when the test drugs are held out, so the drug rate in
    # training mimics what the test rows will see.
    y = train["label"].to_numpy()
    if grouped:
        splits = StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(train, y, train["drug"])
    else:
        splits = StratifiedKFold(5, shuffle=True, random_state=seed).split(train, y)
    Xtr = np.zeros((len(train), 2))
    for tr, va in splits:
        a, b = train.iloc[tr], train.iloc[va]
        Xtr[va, 0] = logit(smooth_rate(a["cat"], a["label"], b["cat"], M)[0])
        Xtr[va, 1] = logit(smooth_rate(a["drug"], a["label"], b["drug"], M)[0])
    lr = LogisticRegression(C=1e6, max_iter=2000).fit(Xtr, y)
    Xte = np.column_stack([logit(rd), logit(rs)])
    return pd.DataFrame({
        "disease": rd, "drug_rate": rs, "combined": lr.decision_function(Xte), "combined_add": Xte.sum(axis=1),
        "n_drug": n_drug, "n_dis": n_dis}, index=test.index), lr


# ── metrics ──────────────────────────────────────────────────────────────────
def prep(y: np.ndarray, s: np.ndarray):
    order = np.argsort(-s, kind="stable")
    ss = s[order]
    starts = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])
    return order, y[order], starts


def metrics_weighted(ys: np.ndarray, starts: np.ndarray, w: np.ndarray) -> np.ndarray:
    pos = np.add.reduceat(w * ys, starts)
    wt = np.add.reduceat(w, starts)
    neg = wt - pos
    cp, cn, cw = np.cumsum(pos), np.cumsum(neg), np.cumsum(wt)
    P, N, W = cp[-1], cn[-1], cw[-1]
    roc = (pos * (N - cn + 0.5 * neg)).sum() / (P * N)
    ap = (pos * cp / np.maximum(cw, 1e-12)).sum() / P
    base = P / W
    rates = []
    for f in FRACS:
        k = f * W
        j = int(np.searchsorted(cw, k, side="left"))
        prev_w = cw[j - 1] if j > 0 else 0.0
        prev_p = cp[j - 1] if j > 0 else 0.0
        sel = prev_p + (k - prev_w) / wt[j] * pos[j]
        rates.append(sel / k)
    return np.array([roc, ap, *rates, *[r / base for r in rates]])


# ── paired drug-cluster bootstrap over one or several "units" (CV repeats) ───
def bootstrap(units: list[pd.DataFrame], scorers: list[str], pairs: list[tuple[str, str]], *, seed: int = 0):
    """units: frames with label, drug and one column per scorer. pairs: (a, b) -> a - b.
    Returns (point, boot) dicts of arrays [n_unit, n_pair_or_scorer, n_metric] and [n_boot, ...]."""
    codes_all, drugs = pd.factorize(pd.concat([u["drug"] for u in units]))
    sizes = np.cumsum([0] + [len(u) for u in units])
    prepped = []
    for i, u in enumerate(units):
        y = u["label"].to_numpy(dtype=float)
        prepped.append((codes_all[sizes[i]:sizes[i + 1]], {s: prep(y, u[s].to_numpy(dtype=float)) for s in scorers}))
    nd = len(drugs)
    rng = np.random.default_rng(seed)

    def once(counts):
        out = np.empty((len(units), len(scorers), len(METRICS)))
        for i, (code, pre) in enumerate(prepped):
            w = counts[code].astype(float)
            for j, s in enumerate(scorers):
                order, ys, starts = pre[s]
                out[i, j] = metrics_weighted(ys, starts, w[order])
        return out

    idx = {s: j for j, s in enumerate(scorers)}
    point = once(np.ones(nd))
    boot = np.empty((N_BOOT, *point.shape))
    for b in range(N_BOOT):
        boot[b] = once(np.bincount(rng.integers(0, nd, nd), minlength=nd))
    pair_point = np.stack([point[:, idx[a]] - point[:, idx[b]] for a, b in pairs], axis=1)
    pair_boot = np.stack([boot[:, :, idx[a]] - boot[:, :, idx[b]] for a, b in pairs], axis=2)
    return point, boot, pair_point, pair_boot


def tidy(units_meta: list[dict], scorers, pairs, point, boot, pair_point, pair_boot, **tags) -> list[dict]:
    """Long rows per unit (repeat) plus pooled (mean over units) rows, with percentile CIs."""
    q = [(1 - LEVEL) / 2 * 100, (1 + LEVEL) / 2 * 100]
    rows = []
    nu = point.shape[0]
    views = [(u, point[u], boot[:, u], pair_point[u], pair_boot[:, u]) for u in range(nu)]
    if nu > 1:
        views.append((-1, point.mean(0), boot.mean(1), pair_point.mean(0), pair_boot.mean(1)))
    for u, pt, bt, ppt, pbt in views:
        meta = units_meta[u] if u >= 0 else {"n_rows": int(np.mean([m["n_rows"] for m in units_meta])),
                                             "n_drugs": int(np.mean([m["n_drugs"] for m in units_meta])),
                                             "base_rate": float(np.mean([m["base_rate"] for m in units_meta]))}
        for j, s in enumerate(scorers):
            for k, m in enumerate(METRICS):
                lo, hi = np.percentile(bt[:, j, k], q)
                rows.append({**tags, "repeat": u, "kind": "level", "scorer": s, "metric": m, "estimate": pt[j, k],
                             "lo": lo, "hi": hi, **meta})
        for j, (a, b) in enumerate(pairs):
            for k, m in enumerate(METRICS):
                lo, hi = np.percentile(pbt[:, j, k], q)
                rows.append({**tags, "repeat": u, "kind": "delta", "scorer": f"{a} - {b}", "metric": m,
                             "estimate": ppt[j, k], "lo": lo, "hi": hi, **meta})
    return rows


def unit_meta(u: pd.DataFrame) -> dict:
    return {"n_rows": len(u), "n_drugs": int(u["drug"].nunique()), "base_rate": float(u["label"].mean())}


SCORERS = ["full", "md", "disease", "drug_rate", "combined", "combined_add"]
PAIRS = ([(m, b) for m in ("full", "md") for b in ("disease", "drug_rate", "combined", "combined_add")]
         + [("full", "md"), ("combined", "disease")])
