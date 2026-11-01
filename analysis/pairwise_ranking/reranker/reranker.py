"""Linear pairwise reranker: score = base_logit + Z @ w  (baseline coefficient fixed at 1).

w is fit on within-drug (approved, failed) pairs with the logistic pairwise loss
mean softplus(-(s_pos - s_neg)) + lam * ||w||^2. w = 0 reproduces the base
ordering exactly. Outputs are relative scores, not probabilities.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def make_pairs(y, drug):
    """Index arrays (pos, neg) of all within-drug (approved, failed) pairs."""
    order = np.argsort(drug, kind="stable")
    ip, ineg = [], []
    start = 0
    ds = drug[order]
    bounds = np.flatnonzero(ds[1:] != ds[:-1]) + 1
    for g in np.split(order, bounds):
        pos, neg = g[y[g] == 1], g[y[g] == 0]
        if len(pos) and len(neg):
            ip.append(np.repeat(pos, len(neg)))
            ineg.append(np.tile(neg, len(pos)))
    if not ip:
        return np.empty(0, int), np.empty(0, int)
    return np.concatenate(ip), np.concatenate(ineg)


def fit(base, Z, y, drug, lam):
    """-> w (len Z.shape[1]). lam=inf returns zeros."""
    p = Z.shape[1]
    if not np.isfinite(lam):
        return np.zeros(p)
    ip, ineg = make_pairs(y, drug)
    assert len(ip) > 0, "no within-drug pairs to fit"
    db = base[ip] - base[ineg]
    dz = Z[ip] - Z[ineg]

    def obj(w):
        m = db + dz @ w
        loss = np.logaddexp(0.0, -m).mean() + lam * (w @ w)
        g = -(dz * (1.0 / (1.0 + np.exp(m)))[:, None]).mean(axis=0) + 2 * lam * w
        return loss, g

    res = minimize(obj, np.zeros(p), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return res.x


def score(base, Z, w):
    return base + Z @ w
