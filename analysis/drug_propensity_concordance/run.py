#!/usr/bin/env python3
"""Does molecular similarity predict same-indication approval beyond a drug's approval history elsewhere?

    uv run python analysis/drug_propensity_concordance/run.py            # full (1000 draws / bootstrap replicates)
    uv run python analysis/drug_propensity_concordance/run.py --quick    # 100 / 100, for iteration
    uv run python analysis/drug_propensity_concordance/plots.py          # figures from the CSVs

Retrospective association study. Read-only, no training. Builds on analysis/similarity_concordance/run.py (cohort,
pairs, fixed-effect solver, molecule identity and mechanism helpers are imported from it unchanged).

Three nested nulls for the labels of the same within-disease pairs (727 mixed-outcome diseases, 204,972 pairs):
  1. unadjusted        labels permuted across all cohort units (ignores disease)
  2. disease           labels permuted within each disease (the similarity_concordance null)
  3. drug + disease    within each disease exactly a_d approvals, drawn with odds exp(beta' z_md): Fisher's
                       noncentral hypergeometric, i.e. the conditional-logit null. z_md = molecule m's smoothed approval
                       history in diseases NOT equivalent to d (equivalent = shares an ICD-10 code). beta = 0 is null 2.
Every null gives per-unit E[y] and per-pair E[y_i y_j] (analytic for 1-2, Monte Carlo for 3); every statistic's
expectation is a weighted sum of those, so cluster-bootstrap replicates just reweight pairs.

Statistics per similarity bin, against each null: phi (label correlation over ordered pairs), P(partner approved |
approved anchor), concordance, approved-end share, and a residual correlation rho_e = sum[(y_i-p_i)(y_j-p_j) - cov0_ij]
/ sum sqrt(v_i v_j) which is 0 in expectation under the null. Trend: disease-FE slope of the normalised residual
product on Tanimoto. p-values from null draws; CIs = union of disease, molecule and two-way cluster bootstraps.

Outputs (this directory): cohort.csv, propensity.csv, headline.csv, bins.csv, sensitivity.csv, mechanism.csv,
selftest.csv, beta_boot.csv. Association only.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, sparse, stats as sst

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "analysis"))
import common  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sc = _load_module("simconc_run", REPO / "analysis/similarity_concordance/run.py")
wdf, sg = sc.wdf, sc.sg

LO, HI = sc.LO, sc.HI
LEVEL, SEED = common.LEVEL, common.SEED
NULLS = ("unadj", "disease", "drug")
NULL_LABEL = {"unadj": "unadjusted", "disease": "disease-adjusted", "drug": "drug + disease-adjusted"}
N_CAL_REP = 3  # synthetic replicates per calibration grid point
N_CONST = 2000  # Monte Carlo draws used for the drug-null pair constants (separate from the p-value draws)


# ================================================================ drug history
def disease_codes(d: pd.DataFrame, dis_col: str = "dis") -> dict:
    """Union of ICD-10 codes over each disease's rows (213 diseases carry more than one code set)."""
    out: dict = {}
    for k, v in zip(d[dis_col], d["icd_codes"]):
        out.setdefault(k, set()).update(map(str, v))
    return out


def equivalence(codes: dict, mode: str) -> dict:
    """dis -> set of diseases treated as the same indication (always includes itself)."""
    if mode == "self":
        return {k: {k} for k in codes}
    tr = (lambda c: c[:3]) if mode == "icd3" else (lambda c: c)
    cs = {k: {tr(c) for c in v} for k, v in codes.items()}
    inv: dict = {}
    for k, v in cs.items():
        for c in v:
            inv.setdefault(c, set()).add(k)
    return {k: set().union({k}, *[inv[c] for c in v]) for k, v in cs.items()}


def history(u_hist: pd.DataFrame, keys: pd.DataFrame, equiv: dict) -> tuple[np.ndarray, np.ndarray]:
    """For each (drug, dis) row of `keys`: approvals A and indications N of that drug among u_hist units whose disease
    is outside equiv[dis]."""
    by: dict = {}
    for m, k, y in zip(u_hist.drug, u_hist.dis, u_hist.label):
        by.setdefault(m, []).append((k, y))
    A = np.zeros(len(keys))
    N = np.zeros(len(keys))
    for n, (m, k) in enumerate(zip(keys.drug, keys.dis)):
        E = equiv.get(k, {k})
        for k2, y in by.get(m, ()):
            if k2 not in E:
                A[n] += y
                N[n] += 1
    return A, N


def fit_betabinom(A: np.ndarray, N: np.ndarray) -> tuple[float, float]:
    """Empirical-Bayes beta-binomial prior (pi, kappa) by marginal likelihood over molecules' full histories."""
    A, N = A[N > 0], N[N > 0]

    def nll(t):
        pi, kap = 1 / (1 + np.exp(-t[0])), np.exp(t[1])
        return -sst.betabinom.logpmf(A, N, kap * pi, kap * (1 - pi)).sum()

    t0 = [np.log(A.sum() / (N.sum() - A.sum())), 0.0]
    r = optimize.minimize(nll, t0, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-8, maxiter=2000))
    return float(1 / (1 + np.exp(-r.x[0]))), float(np.exp(r.x[1]))


def design(A: np.ndarray, N: np.ndarray, pi: float, kappa: float, form: str) -> tuple[np.ndarray, list[str]]:
    """Unit covariates for the drug null."""
    if form == "smoothed":
        r = (A + kappa * pi) / (N + kappa)
        return np.column_stack([np.log(r / (1 - r)), np.log1p(N)]), ["logit_r", "log1p_N"]
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where(N > 0, A / N, 0.0)
    if form == "unsmoothed":
        return np.column_stack([raw, (N == 0).astype(float), np.log1p(N)]), ["raw_rate", "no_history", "log1p_N"]
    if form == "strata":  # non-parametric: categories of the raw rate, N = 0 is the reference
        has = N > 0
        cols = [has & (raw == 0), has & (raw > 0) & (raw < 0.5), has & (raw >= 0.5) & (raw < 1), has & (raw == 1)]
        return np.column_stack(cols).astype(float), ["rate=0", "0<rate<.5", ".5<=rate<1", "rate=1"]
    raise ValueError(form)


# ================================================================ conditional-logit null (exact a_d per disease)
class Strata:
    """Units of each disease laid out as a ragged (disease x position) array, diseases sorted by size so that at
    position t the active diseases are a prefix. All DPs run over positions, vectorised across diseases."""

    def __init__(self, grp: np.ndarray, y: np.ndarray):
        nd = grp.max() + 1
        self.n = np.bincount(grp, minlength=nd)
        self.a = np.bincount(grp, weights=y, minlength=nd).astype(int)
        self.order = np.argsort(-self.n, kind="stable")           # disease rank -> disease code
        self.rank = np.empty(nd, int)
        self.rank[self.order] = np.arange(nd)
        pos = np.zeros(len(grp), int)
        seen = np.zeros(nd, int)
        for u, g in enumerate(grp):
            pos[u] = seen[g]
            seen[g] += 1
        self.pos, self.r = pos, self.rank[grp]
        self.nmax = int(self.n.max())
        self.m = np.array([(self.n > t).sum() for t in range(self.nmax)])  # active diseases at position t
        self.unit_at = [None] * self.nmax                          # position t -> unit index for each active rank
        for t in range(self.nmax):
            idx = np.full(self.m[t], -1)
            sel = self.pos == t
            idx[self.r[sel]] = np.flatnonzero(sel)
            self.unit_at[t] = idx
        self.K = int(self.a.max())
        self.a_r = self.a[self.order]

    def loglik(self, lw: np.ndarray, y: np.ndarray, dw: np.ndarray | None = None) -> float:
        """Conditional log-likelihood sum_d dw_d [sum_{approved} lw - log e_{a_d}(exp lw)]."""
        D = len(self.order)
        L = np.full((D, self.K + 1), -np.inf)
        L[:, 0] = 0.0
        for t in range(self.nmax):
            m = self.m[t]
            w = lw[self.unit_at[t]][:, None]
            L[:m, 1:] = np.logaddexp(L[:m, 1:], L[:m, :-1] + w)
        dens = L[np.arange(D), self.a_r]
        num = np.bincount(self.r, weights=lw * y, minlength=D)
        per = num - dens
        if dw is not None:
            per = per * dw[self.order]
        return float(per.sum())

    def sample(self, lw: np.ndarray, n_draws: int, rng) -> np.ndarray:
        """Exact draws (units x n_draws, int8) with exactly a_d approvals per disease, P(set) ~ prod exp(lw)."""
        D = len(self.order)
        # backward tables B[t][r, k] = log e_k(items t.. of disease rank r), rows = diseases active at t
        B = [None] * (self.nmax + 1)
        nxt = np.full((D, self.K + 1), -np.inf)
        nxt[:, 0] = 0.0
        tables = [None] * self.nmax
        for t in range(self.nmax - 1, -1, -1):
            m = self.m[t]
            w = lw[self.unit_at[t]][:, None]
            cur = nxt[:m].copy()
            cur[:, 1:] = np.logaddexp(nxt[:m, 1:], nxt[:m, :-1] + w)
            tables[t] = (nxt[:m].copy(), cur)  # (after-this-item table, including-this-item table)
            nxt = np.full((D, self.K + 1), -np.inf)
            nxt[:, 0] = 0.0
            nxt[:m] = cur
        Y = np.zeros((len(lw), n_draws), np.int8)
        rem = np.repeat(self.a_r[:, None], n_draws, 1)
        for t in range(self.nmax):
            m = self.m[t]
            after, incl = tables[t]
            r = rem[:m]
            w = lw[self.unit_at[t]][:, None]
            rm1 = np.clip(r - 1, 0, None)
            lp = w + np.take_along_axis(after, rm1, 1) - np.take_along_axis(incl, r, 1)
            p = np.where(r > 0, np.exp(np.minimum(lp, 0.0)), 0.0)
            sel = rng.random(p.shape) < p
            Y[self.unit_at[t]] = sel
            rem[:m] -= sel
        assert (rem == 0).all(), "conditional sampler did not place every approval"
        return Y


def fit_beta(S: Strata, Z: np.ndarray, y: np.ndarray, dw: np.ndarray | None = None) -> np.ndarray:
    mu, sd = Z.mean(0), Z.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Zs = (Z - mu) / sd

    def f(b):
        return -S.loglik(Zs @ b, y, dw)

    r = optimize.minimize(f, np.zeros(Z.shape[1]), method="L-BFGS-B")
    return r.x / sd  # coefficients on the raw covariates (centering is absorbed by the disease effect)


# ================================================================ nulls
@dataclass
class Null:
    name: str
    p: np.ndarray        # per unit E[y]
    eaa: np.ndarray      # per pair E[y_i y_j]
    Y: np.ndarray | None = None  # null draws (units x n), for p-values
    beta: np.ndarray | None = None

    def subset(self, mask):
        return replace(self, eaa=self.eaa[mask])


def pair_eaa(P, Y: np.ndarray, chunk: int = 20000) -> np.ndarray:
    out = np.empty(len(P.i))
    for s in range(0, len(P.i), chunk):
        a, b = P.i[s:s + chunk], P.j[s:s + chunk]
        out[s:s + chunk] = (Y[a] & Y[b]).mean(1)
    return out


def null_unadj(P, n_draws, rng) -> Null:
    A, Nn = P.y.sum(), len(P.y)
    Y = np.stack([rng.permutation(P.y) for _ in range(n_draws)], 1).astype(np.int8) if n_draws else None
    return Null("unadj", np.full(Nn, A / Nn), np.full(len(P.i), A * (A - 1) / (Nn * (Nn - 1))), Y)


def null_disease(P, n_draws, rng) -> Null:
    a, n = P.disease_counts()
    p = (a / n)[P.ugrp]
    eaa = (a * (a - 1) / (n * (n - 1)))[P.dis]
    Y = np.stack([sc.permute_within(P, rng) for _ in range(n_draws)], 1).astype(np.int8) if n_draws else None
    return Null("disease", p, eaa, Y)


def null_drug(P, S: Strata, Z: np.ndarray, n_draws, rng, beta=None, n_const=N_CONST) -> Null:
    if beta is None:
        beta = fit_beta(S, Z, P.y)
    lw = Z @ beta
    C = S.sample(lw, n_const, rng)
    Y = S.sample(lw, n_draws, rng) if n_draws else None
    return Null("drug", C.mean(1), pair_eaa(P, C), Y, beta)


# ================================================================ statistics
def phi_of(AA, FF, AF):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (4 * AA * FF - AF ** 2) / ((2 * AA + AF) * (2 * FF + AF))


def stats(P, nulls: list[Null], y: np.ndarray, w: np.ndarray, schemes=("main", "hl", "dec"), fe: bool = True,
          fe_extra: dict | None = None) -> dict:
    """All bin statistics for the given label vector against each null's expectation. Keys '<null>.<scheme>.<stat>'."""
    yi, yj = y[P.i].astype(float), y[P.j].astype(float)
    aa, ff = yi * yj, (1 - yi) * (1 - yj)
    out: dict = {}
    for s in schemes:
        b, nb, _ = P.schemes[s]

        def S(v):
            return np.bincount(b, w * v, nb)

        W, AA, FF, AE = np.bincount(b, w, nb), S(aa), S(ff), S(yi + yj)
        with np.errstate(divide="ignore", invalid="ignore"):
            phi_o = phi_of(AA, FF, W - AA - FF)
            pA_o, pF_o = 2 * AA / AE, 2 * FF / (2 * W - AE)
            for nl in nulls:
                pi, pj = nl.p[P.i], nl.p[P.j]
                eAA = S(nl.eaa)
                eAE = S(pi + pj)
                eFF = W - eAE + eAA
                cov0 = nl.eaa - pi * pj
                R = S((yi - pi) * (yj - pj) - cov0)
                V = S(np.sqrt(pi * (1 - pi) * pj * (1 - pj)))
                k = f"{nl.name}.{s}"
                out[f"{k}.w"] = W
                out[f"{k}.phi"] = phi_o
                out[f"{k}.phi_exp"] = phi_of(eAA, eFF, W - eAA - eFF)
                out[f"{k}.phi_exc"] = phi_o - out[f"{k}.phi_exp"]
                out[f"{k}.pA"] = pA_o
                out[f"{k}.pA_exp"] = 2 * eAA / eAE
                out[f"{k}.pA_exc"] = pA_o - out[f"{k}.pA_exp"]
                out[f"{k}.pA_lift"] = pA_o / out[f"{k}.pA_exp"]
                out[f"{k}.pF"] = pF_o
                out[f"{k}.pF_exp"] = 2 * eFF / (2 * W - eAE)
                out[f"{k}.pF_exc"] = pF_o - out[f"{k}.pF_exp"]
                out[f"{k}.conc_exc"] = (AA + FF - eAA - eFF) / W
                out[f"{k}.app_exc"] = (AE - eAE) / (2 * W)
                out[f"{k}.rho_e"] = R / V
    if "hl" in schemes:
        for nl in nulls:
            for m in ("phi_exc", "pA_exc", "pA_lift", "conc_exc", "app_exc", "rho_e", "phi", "pA", "pA_exp", "phi_exp"):
                v = out[f"{nl.name}.hl.{m}"]
                out[f"{nl.name}.{m}_hi"] = v[2]
                out[f"{nl.name}.{m}_lo"] = v[0]
                out[f"{nl.name}.{m}_hi_minus_lo"] = v[2] - v[0]
    if fe:
        for nl in nulls:
            pi, pj = nl.p[P.i], nl.p[P.j]
            sv = np.sqrt(pi * (1 - pi) * pj * (1 - pj))
            sbar = np.sum(w * sv) / np.sum(w)
            resid = ((yi - pi) * (yj - pj) - (nl.eaa - pi * pj)) / sbar
            X = {"T": P.T, **(fe_extra or {})}
            beta = sc.fe_ols(P.dis, w, list(X.values()), resid, P.nd)
            for name, bv in zip(X, beta):
                out[f"{nl.name}.fe.{name}"] = bv
    return out


def boot_weights(P, rng, n_boot):
    for _ in range(n_boot):
        md = np.bincount(rng.integers(0, P.nd, P.nd), minlength=P.nd).astype(float)[P.dis]
        mm = np.bincount(rng.integers(0, P.nm, P.nm), minlength=P.nm).astype(float)
        mm = mm[P.mi] * mm[P.mj]
        yield {"bd": md, "bm": mm, "b2": md * mm}


def evaluate(P, nulls: list[Null], n_perm: int, n_boot: int, schemes=("main", "hl", "dec"), fe=True, fe_extra=None,
             seed=SEED) -> dict:
    bw = sc.base_weights(P)
    res = {wt: {"obs": stats(P, nulls, P.y, w, schemes, fe, fe_extra), "perm": {}, "bd": [], "bm": [], "b2": []}
           for wt, w in bw.items()}
    for nl in nulls:
        if nl.Y is None:
            continue
        for wt, w in bw.items():
            lst = [stats(P, [nl], nl.Y[:, b], w, schemes, fe, fe_extra) for b in range(min(n_perm, nl.Y.shape[1]))]
            res[wt]["perm"].update({k: np.array([d[k] for d in lst], float) for k in lst[0]})
    rng = np.random.default_rng(seed + 1)
    for mult in boot_weights(P, rng, n_boot):
        for wt, w in bw.items():
            for kind, mw in mult.items():
                res[wt][kind].append(stats(P, nulls, P.y, w * mw, schemes, fe, fe_extra))
    for wt in res:
        for kind in ("bd", "bm", "b2"):
            lst = res[wt][kind]
            res[wt][kind] = {k: np.array([d[k] for d in lst], float) for k in lst[0]} if lst else {}
    return res


def _q(a):
    lo = (1 - LEVEL) / 2
    if a is None or len(a) == 0:
        return np.nan, np.nan
    return np.nanquantile(a, lo, axis=0), np.nanquantile(a, 1 - lo, axis=0)


def summarize(r: dict, key: str) -> dict:
    """Point, null mean/band and two-sided permutation p, and the union of the three cluster-bootstrap CIs."""
    obs = r["obs"][key]
    null = r["perm"].get(key)
    out = dict(value=obs)
    los, his = [], []
    for kind in ("bd", "bm", "b2"):
        lo, hi = _q(r[kind].get(key))
        out[f"ci_{kind}_lo"], out[f"ci_{kind}_hi"] = lo, hi
        los.append(lo)
        his.append(hi)
    out["ci_lo"], out["ci_hi"] = np.fmin.reduce(los), np.fmax.reduce(his)
    if null is not None and len(null):
        out["null_mean"] = np.nanmean(null, axis=0)
        out["null_lo"], out["null_hi"] = _q(null)
        out["p_perm"] = sc._p_two_sided(obs, null)
    else:
        out["null_mean"] = out["null_lo"] = out["null_hi"] = out["p_perm"] = np.nan
    return out


HEADLINE = ["phi_hi", "phi_exp_hi", "phi_exc_hi", "phi_exc_hi_minus_lo", "pA_hi", "pA_exp_hi", "pA_exc_hi", "pA_lift_hi",
            "pA_exc_hi_minus_lo", "conc_exc_hi", "conc_exc_hi_minus_lo", "app_exc_hi", "rho_e_hi", "rho_e_lo",
            "rho_e_hi_minus_lo", "fe.T"]
SENS = ["phi_exc_hi", "pA_exc_hi", "pA_lift_hi", "rho_e_hi", "phi_exc_hi_minus_lo", "fe.T"]


def headline_rows(res: dict, stats_=HEADLINE, nulls=NULLS, **extra) -> list[dict]:
    rows = []
    for wt, r in res.items():
        for nl in nulls:
            for s in stats_:
                key = f"{nl}.{s}"
                if key not in r["obs"]:
                    continue
                sm = summarize(r, key)
                rows.append(dict(**extra, weighting=wt, null=nl, stat=s, **{k: float(v) for k, v in sm.items()}))
    return rows


def bins_table(P, res: dict, nulls=NULLS) -> pd.DataFrame:
    rows = []
    for s in ("main", "dec", "hl"):
        b, nb, labs = P.schemes[s]
        npairs = np.bincount(b, minlength=nb)
        ndis = np.array([len(np.unique(P.dis[b == q])) for q in range(nb)])
        nmol = np.array([len(np.unique(np.r_[P.mi[b == q], P.mj[b == q]])) for q in range(nb)])
        Tmid = np.array([np.median(P.T[b == q]) if (b == q).any() else np.nan for q in range(nb)])
        for wt, r in res.items():
            for nl in nulls:
                per = {m: summarize(r, f"{nl}.{s}.{m}") for m in
                       ("phi", "phi_exp", "phi_exc", "pA", "pA_exp", "pA_exc", "pA_lift", "pF", "pF_exp", "conc_exc",
                        "app_exc", "rho_e")}
                for q in range(nb):
                    row = dict(scheme=s, weighting=wt, null=nl, bin=q, label=labs[q], T_median=Tmid[q],
                               n_pairs=int(npairs[q]), n_diseases=int(ndis[q]), n_molecules=int(nmol[q]))
                    for m, sm in per.items():
                        row[m] = float(np.asarray(sm["value"])[q])
                        for f in ("ci_lo", "ci_hi", "null_mean", "null_lo", "null_hi", "p_perm"):
                            v = sm[f]
                            row[f"{m}_{f}"] = float(np.asarray(v)[q]) if np.ndim(v) else float(v)
                    rows.append(row)
    return pd.DataFrame(rows)


def counts(P, mask_hi=None) -> dict:
    hi = P.T >= HI if mask_hi is None else mask_hi
    lo_, hi_ = np.minimum(P.mi[hi], P.mj[hi]), np.maximum(P.mi[hi], P.mj[hi])
    return dict(n_pairs=len(P.T), n_diseases=len(np.unique(P.dis)), n_molecules=len(np.unique(np.r_[P.mi, P.mj])),
                n_units=len(np.unique(np.r_[P.i, P.j])), n_hi_pairs=int(hi.sum()),
                n_hi_diseases=len(np.unique(P.dis[hi])), n_hi_molecules=len(np.unique(np.r_[P.mi[hi], P.mj[hi]])),
                n_hi_molecule_pairs=len(set(zip(lo_.tolist(), hi_.tolist()))))


# ================================================================ pipeline
@dataclass
class Setup:
    P: object
    S: Strata
    Z: np.ndarray
    znames: list
    A: np.ndarray
    N: np.ndarray
    pi: float
    kappa: float
    nulls: dict


def pipeline(u_pairs, u_hist, fp_index, Tm, codes, eq_mode="icd", form="smoothed", n_draws=0, seed=SEED,
             deciles=False, prior=None) -> Setup:
    P = sc.build_pairs(u_pairs, fp_index, Tm, deciles=deciles)
    keys = pd.DataFrame(dict(drug=P.umol, dis=P.dis_names[P.ugrp]))
    eq = equivalence(codes, eq_mode)
    A, N = history(u_hist, keys, eq)
    if prior is None:
        g = u_hist.groupby("drug")["label"].agg(["sum", "size"])
        prior = fit_betabinom(g["sum"].to_numpy(float), g["size"].to_numpy(float))
    pi, kappa = prior
    Z, zn = design(A, N, pi, kappa, form)
    S = Strata(P.ugrp, P.y)
    rng = np.random.default_rng(seed + 3)
    nulls = {"unadj": null_unadj(P, n_draws, rng), "disease": null_disease(P, n_draws, rng),
             "drug": null_drug(P, S, Z, n_draws, rng)}
    return Setup(P, S, Z, zn, A, N, pi, kappa, nulls)


# ================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n_perm = n_boot = 100 if args.quick else common.N_BOOT
    n_sens = 100 if args.quick else 500
    n_bboot = 20 if args.quick else 200
    n_self = 100 if args.quick else 200
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    d = wdf.load()
    fp = pd.read_parquet(REPO / "data/features/fingerprints.parquet", columns=["candidate_id", "ecfp4"])
    dfp = d.merge(fp, on="candidate_id", how="left")
    fp_index, Tm = wdf.tanimoto(dfp[["mol", "ecfp4"]])
    np.fill_diagonal(Tm, np.nan)
    mols = list(fp_index)
    ik = {m: sc.inchikey_from_smiles(m) for m in mols}
    block = {m: (k[:14] if k else m) for m, k in ik.items()}
    codes = disease_codes(d, "dis")
    u_all, _ = wdf.units(d, "mol", "dis")
    log(f"{len(d)} rows, {len(mols)} molecules, {len(u_all)} units")

    # ---------------- primary
    st = pipeline(u_all, u_all, fp_index, Tm, codes, n_draws=n_perm, deciles=True)
    P, nulls = st.P, st.nulls
    yi, yj = P.y[P.i], P.y[P.j]
    assert P.nd == 727 and int((yi != yj).sum()) == 52336 and int((P.T >= HI).sum()) == 886, "cohort differs from similarity_concordance"
    log(f"primary: {P.nd} diseases, {len(P.T)} pairs; pi={st.pi:.3f} kappa={st.kappa:.2f}; beta={dict(zip(st.znames, nulls['drug'].beta.round(3)))}")

    # ---------------- propensity diagnostics
    eq_self, eq_icd = equivalence(codes, "self"), equivalence(codes, "icd")
    keys = pd.DataFrame(dict(drug=P.umol, dis=P.dis_names[P.ugrp]))
    A_self, N_self = history(u_all, keys, eq_self)
    r_s = (st.A + st.kappa * st.pi) / (st.N + st.kappa)
    hi_units = np.unique(np.r_[P.i[P.T >= HI], P.j[P.T >= HI]])
    prop = [
        dict(item="beta-binomial prior mean pi", value=st.pi), dict(item="beta-binomial prior strength kappa", value=st.kappa),
        dict(item="cohort units", value=len(P.y)),
        dict(item="units with N=0 (no non-equivalent history)", value=float((st.N == 0).mean())),
        dict(item="units with N>=1", value=float((st.N >= 1).mean())), dict(item="units with N>=3", value=float((st.N >= 3).mean())),
        dict(item="units in T>=0.4 pairs with N=0", value=float((st.N[hi_units] == 0).mean())),
        dict(item="units in T>=0.4 pairs with N>=3", value=float((st.N[hi_units] >= 3).mean())),
        dict(item="median N (units)", value=float(np.median(st.N))),
        dict(item="units losing >=1 indication to ICD equivalence", value=float((N_self > st.N).mean())),
        dict(item="indications removed by ICD equivalence (total)", value=float((N_self - st.N).sum())),
        dict(item="mean smoothed r | approved unit", value=float(r_s[P.y == 1].mean())),
        dict(item="mean smoothed r | failed unit", value=float(r_s[P.y == 0].mean())),
        dict(item="mean smoothed r | approved, N>=1", value=float(r_s[(P.y == 1) & (st.N > 0)].mean())),
        dict(item="mean smoothed r | failed, N>=1", value=float(r_s[(P.y == 0) & (st.N > 0)].mean())),
        dict(item="corr(r_i, r_j) T>=0.4 pairs", value=float(np.corrcoef(r_s[P.i[P.T >= HI]], r_s[P.j[P.T >= HI]])[0, 1])),
        dict(item="corr(r_i, r_j) T<0.3 pairs", value=float(np.corrcoef(r_s[P.i[P.T < LO]], r_s[P.j[P.T < LO]])[0, 1])),
    ]
    prop += [dict(item=f"beta[{n}]", value=float(b)) for n, b in zip(st.znames, nulls["drug"].beta)]
    prop += [dict(item=f"conditional loglik, beta=0 / fitted", value=f"{st.S.loglik(np.zeros(len(P.y)), P.y):.1f} / "
                                                                  f"{st.S.loglik(st.Z @ nulls['drug'].beta, P.y):.1f}")]
    pd.DataFrame(prop).to_csv(HERE / "propensity.csv", index=False)
    pd.DataFrame(dict(dis=P.dis_names[P.ugrp], mol=P.umol, label=P.y, A_other=st.A, N_other=st.N, r_smoothed=r_s,
                      p_disease=nulls["disease"].p, p_drug=nulls["drug"].p)).to_parquet(HERE / "units.parquet", index=False)

    # ---------------- beta bootstrap (re-fit beta on resampled diseases; propensity model uncertainty)
    rng = np.random.default_rng(SEED + 11)
    bb = []
    for b in range(n_bboot):
        dw = np.bincount(rng.integers(0, P.nd, P.nd), minlength=P.nd).astype(float)
        beta_b = fit_beta(st.S, st.Z, P.y, dw)
        nb_ = null_drug(P, st.S, st.Z, 0, rng, beta=beta_b, n_const=300)
        row = dict(rep=b, **{f"beta[{n}]": v for n, v in zip(st.znames, beta_b)})
        for wt, w in sc.base_weights(P).items():
            o = stats(P, [nb_], P.y, w * dw[P.dis], ("hl",), fe=False)
            row.update({f"{wt}.{k}": o[f"drug.{k}"] for k in ("phi_exc_hi", "pA_exc_hi", "rho_e_hi")})
        bb.append(row)
    bb = pd.DataFrame(bb)
    bb.to_csv(HERE / "beta_boot.csv", index=False)
    log(f"beta bootstrap done ({n_bboot})")

    # ---------------- primary evaluation
    nl_list = [nulls[k] for k in NULLS]
    res = evaluate(P, nl_list, n_perm, n_boot)
    for wt, r in res.items():  # disease null: permutation mean must match the analytic expectation
        nm_, sd = r["perm"]["disease.main.phi"].mean(0), r["perm"]["disease.main.phi"].std(0)
        rc = r["perm"]["disease.main.conc_exc"].mean(0)
        assert (np.abs(rc) <= 5 * r["perm"]["disease.main.conc_exc"].std(0) / np.sqrt(n_perm) + 1e-9).all(), wt
        rc = r["perm"]["drug.main.rho_e"]
        assert (np.abs(np.nanmean(rc, 0)) <= 5 * np.nanstd(rc, 0) / np.sqrt(n_perm) + 0.01).all(), f"drug-null rho_e not centred ({wt})"
    bins_table(P, res).to_csv(HERE / "bins.csv", index=False)
    pd.DataFrame(headline_rows(res, setting="primary", **counts(P))).to_csv(HERE / "headline.csv", index=False)
    log("primary done")

    # ---------------- cohort / counts
    hi = P.T >= HI
    cohort = [dict(item="rows", value=len(d)), dict(item="molecules (canonical SMILES)", value=len(mols)),
              dict(item="(molecule, disease) units, all diseases (history pool)", value=len(u_all)),
              dict(item="mixed-outcome diseases", value=P.nd), dict(item="cohort units", value=len(P.y)),
              dict(item="cohort molecules", value=P.nm), dict(item="pairs", value=len(P.T)),
              dict(item="pairs T>=0.4", value=int(hi.sum())), dict(item="diseases with a T>=0.4 pair", value=len(np.unique(P.dis[hi]))),
              dict(item="molecules in a T>=0.4 pair", value=len(np.unique(np.r_[P.mi[hi], P.mj[hi]]))),
              dict(item="AA / FF / AF pairs T>=0.4", value=f"{int((yi & yj)[hi].sum())} / {int(((1 - yi) & (1 - yj))[hi].sum())} / {int((yi != yj)[hi].sum())}")]
    pd.DataFrame(cohort).to_csv(HERE / "cohort.csv", index=False)

    # ---------------- sensitivity
    sens: list[dict] = []

    def run(name, Q, Qnulls, note="", **kw):
        Q = Q.add_default_schemes(deciles=False)
        r = evaluate(Q, Qnulls, n_sens, n_sens, schemes=("hl",))
        sens.extend(headline_rows(r, SENS, setting=name, note=note, **counts(Q), **kw))
        log(f"sensitivity: {name} ({len(Q.T)} pairs, {int((Q.T >= HI).sum())} hi)")

    def run_pairs(name, mask, note=""):
        run(name, P.subset(mask), [nl.subset(mask) for nl in nl_list], note)

    def run_rebuilt(name, u_pairs, u_hist=u_all, fpi=fp_index, cds=codes, note="", **kw):
        s2 = pipeline(u_pairs, u_hist, fpi, Tm, cds, n_draws=n_sens, **kw)
        run(name, s2.P, [s2.nulls[k] for k in NULLS], note,
            beta=";".join(f"{n}={b:.3f}" for n, b in zip(s2.znames, s2.nulls["drug"].beta)))

    bl = pd.Series(block)
    same_block = bl.reindex(P.mol_names[P.mi]).to_numpy() == bl.reindex(P.mol_names[P.mj]).to_numpy()
    Ni, Nj = st.N[P.i], st.N[P.j]
    run_pairs("primary", np.ones(len(P.T), bool))
    run_pairs("exclude T=1 pairs", P.T < 1 - 1e-9)
    run_pairs("exclude same-InChIKey-block pairs", ~same_block)
    run_pairs("exclude T=1 and same-block pairs", (P.T < 1 - 1e-9) & ~same_block)
    run_pairs("both molecules N_other>=1", (Ni >= 1) & (Nj >= 1), "drug null fitted on all units; pairs restricted")
    run_pairs("both molecules N_other>=3", (Ni >= 3) & (Nj >= 3), "drug null fitted on all units; pairs restricted")
    run_pairs("neither molecule approved elsewhere", (st.A[P.i] == 0) & (st.A[P.j] == 0),
              "A_other = 0 for both ends (ICD-equivalent diseases not counted as elsewhere)")
    run_rebuilt("specific diseases only", u_all[u_all.dis.map(sg.is_specific)])
    top = P.dis_names[np.argsort(-P.npairs())[:sc.N_TOP_EXCLUDE]]
    run_rebuilt(f"exclude {sc.N_TOP_EXCLUDE} largest diseases", u_all[~u_all.dis.isin(top)], note="; ".join(top))
    run_rebuilt("equivalence = same disease key only", u_all, eq_mode="self")
    run_rebuilt("equivalence = shared 3-char ICD category", u_all, eq_mode="icd3")
    run_rebuilt("propensity = raw-rate strata", u_all, form="strata")
    run_rebuilt("propensity = unsmoothed rate", u_all, form="unsmoothed")
    ub = u_all.assign(drug=u_all.drug.map(block)).groupby(["drug", "dis"], as_index=False)["label"].max()
    fp_block: dict = {}
    for m, i in fp_index.items():
        fp_block.setdefault(block[m], i)
    run_rebuilt("molecule = InChIKey block", ub, ub, fp_block)
    ut = wdf.units(d[d.split == "train"], "mol", "dis")[0]
    run_rebuilt("train split only", ut, ut)
    ui = wdf.units(d, "mol", "icdset")[0]
    run_rebuilt("disease = identical ICD set", ui, ui, cds={k: set(k.split("|")) for k in ui.dis.unique()})
    pd.DataFrame(sens).to_csv(HERE / "sensitivity.csv", index=False)

    # ---------------- mechanism (shared targets)
    tsets, psets = sc.mol_sets(d, "drug_targets"), sc.mol_sets(d, "reactome_pathway_ids")
    bt, stg, _ = sc.pair_set_features(P, tsets)
    bp, spw, _ = sc.pair_set_features(P, psets)
    cov = bt & bp
    Pm = P.subset(cov)
    mnulls = [nl.subset(cov) for nl in nl_list]
    hi_m = (Pm.T >= HI).astype(int)
    labs = [f"T<{HI}, no shared target", f"T<{HI}, shared target", f"T>={HI}, no shared target", f"T>={HI}, shared target"]
    Pm.schemes["mech"] = (2 * hi_m + stg[cov].astype(int), 4, labs)
    r0 = evaluate(Pm, mnulls, n_perm, n_boot, schemes=("mech", "hl"),
                  fe_extra={"shared_target": stg[cov], "shared_pathway": spw[cov]})
    mech = []
    b_, nb_, _ = Pm.schemes["mech"]
    for wt, r in r0.items():
        for nl in NULLS:
            for m in ("phi_exc", "pA_exc", "pA_lift", "rho_e"):
                sm = summarize(r, f"{nl}.mech.{m}")
                for c in range(nb_):
                    mech.append(dict(section="cells_target", item=labs[c], weighting=wt, null=nl, stat=m,
                                     n_pairs=int((b_ == c).sum()), n_diseases=len(np.unique(Pm.dis[b_ == c])),
                                     **{f: float(np.asarray(v)[c]) if np.ndim(v) else float(v) for f, v in sm.items()}))
    for row in headline_rows(r0, ["fe.T", "fe.shared_target", "fe.shared_pathway", "phi_exc_hi", "pA_exc_hi"]):
        mech.append(dict(section="fe_model", item="resid ~ T + shared_target + shared_pathway (disease FE)", **row))
    mech_df = pd.DataFrame(mech)
    mech_df.to_csv(HERE / "mechanism.csv", index=False)
    run_pairs("mechanism subset", cov)
    run_pairs("mechanism subset, no shared target", cov & (stg == 0))
    pd.DataFrame(sens).to_csv(HERE / "sensitivity.csv", index=False)
    log("mechanism done")

    selftest(st, u_all, fp_index, Tm, codes, mols, n_self, log)
    log("self-test passed; done")


# ================================================================ self-tests
def brute_check(rng) -> float:
    """Tiny exact check of the conditional sampler: n=6, a=2 vs enumeration."""
    from itertools import combinations

    grp = np.zeros(6, int)
    y = np.array([1, 1, 0, 0, 0, 0])
    lw = rng.normal(size=6)
    S = Strata(grp, y)
    combos = list(combinations(range(6), 2))
    pr = np.array([np.exp(lw[list(c)].sum()) for c in combos])
    pr /= pr.sum()
    incl = np.zeros(6)
    for c, p in zip(combos, pr):
        incl[list(c)] += p
    Y = S.sample(lw, 40000, rng)
    assert np.isclose(S.loglik(lw, y), lw[:2].sum() - np.log(sum(np.exp(lw[list(c)].sum()) for c in combos)))
    return float(np.abs(Y.mean(1) - incl).max())


def synth_labels(u_all: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    """Within every disease (all diseases, so histories are synthetic too) the a_d top-scoring units are approved."""
    u = u_all.copy()
    u["s"] = score
    rk = u.groupby("dis")["s"].rank(ascending=False, method="first")
    a = u.groupby("dis")["label"].transform("sum")
    u["label"] = (rk <= a).astype(int)
    return u.drop(columns="s")


def selftest(st: Setup, u_all, fp_index, Tm, codes, mols, n, log) -> None:
    rows = []
    rng = np.random.default_rng(SEED + 7)
    P = st.P
    # 1. sampler correctness and beta = 0 equals the disease permutation null
    err = brute_check(rng)
    rows.append(dict(setting="sampler vs enumeration (n=6,a=2)", stat="max |inclusion error|", value=err))
    assert err < 0.01, err
    n0 = null_drug(P, st.S, st.Z, 0, rng, beta=np.zeros(st.Z.shape[1]), n_const=N_CONST)
    nd = st.nulls["disease"]
    dev_p = float(np.abs(n0.p - nd.p).max())
    agg = lambda v: np.bincount(P.schemes["hl"][0], v, 3)  # noqa: E731
    dev_eaa = float(np.abs(agg(n0.eaa) / agg(np.ones_like(n0.eaa)) - agg(nd.eaa) / agg(np.ones_like(nd.eaa))).max())
    rows += [dict(setting="beta=0 sampler vs permutation null", stat="max |E[y] diff| per unit", value=dev_p),
             dict(setting="beta=0 sampler vs permutation null", stat="max |E[AA] share diff| per hl bin", value=dev_eaa)]
    assert dev_eaa < 0.005, dev_eaa

    # latent structures (molecule level, smoothed over T >= 0.4 analogues)
    idx = np.array([fp_index[m] for m in mols])
    K = sparse.csr_matrix((np.nan_to_num(Tm[np.ix_(idx, idx)], nan=1.0) >= HI).astype(float))
    deg = np.asarray(K.sum(1)).ravel()
    mpos = {m: k for k, m in enumerate(mols)}
    um = u_all.drug.map(mpos).to_numpy()
    q_mol = (K @ rng.normal(size=len(mols))) / deg  # drug quality: shared by analogues, same in every disease
    dcode, dnames = pd.factorize(u_all.dis)
    G = rng.normal(size=(len(mols), len(dnames)))      # indication-specific: per (molecule, disease)
    KG = (K @ G) / deg[:, None]
    chem_ind = KG[um, dcode]
    sq = q_mol[um].std()
    noise = rng.normal(size=len(u_all))
    designs = {
        "injected: indication-specific chemistry + drug quality": q_mol[um] / sq + chem_ind / chem_ind.std() + 0.5 * noise,
        "injected: drug quality only (no indication-specific term)": q_mol[um] / sq + 1.0 * noise,
        "shuffled real labels": None,
    }
    for name, score in designs.items():
        if score is None:
            us = u_all.copy()
            us["label"] = us.groupby("dis")["label"].transform(lambda s: s.sample(frac=1, random_state=SEED + 9).to_numpy())
        else:
            us = synth_labels(u_all, score)
        s2 = pipeline(us, us, fp_index, Tm, codes, n_draws=n, seed=SEED + 21)
        Q = s2.P
        r = evaluate(Q, [s2.nulls[k] for k in NULLS], n, n, schemes=("hl",))
        for row in headline_rows(r, ["phi_exc_hi", "pA_exc_hi", "rho_e_hi", "fe.T"], nulls=("disease", "drug"), setting=name):
            rows.append(row)
        log(f"self-test: {name}")
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "selftest.csv", index=False)
    calibration(st, u_all, fp_index, Tm, codes, q_mol, um, K, deg, rng, n, log)

    def get(setting, null, stat, col, wt="pair"):
        x = df[(df.setting == setting) & (df.null == null) & (df.stat == stat) & (df.weighting == wt)]
        return float(x[col].iloc[0])

    a, b, c = designs.keys()
    assert get(a, "drug", "rho_e_hi", "value") > 0 and get(a, "drug", "rho_e_hi", "p_perm") < 0.01, "indication signal missed"
    assert get(b, "disease", "rho_e_hi", "p_perm") < 0.01, "drug-quality signal should be flagged by the disease null"
    assert get(b, "drug", "rho_e_hi", "value") < get(b, "disease", "rho_e_hi", "value"), "drug null did not absorb drug quality"
    assert get(c, "drug", "rho_e_hi", "p_perm") > 0.01 and get(c, "disease", "rho_e_hi", "p_perm") > 0.01, "shuffled labels significant"


def history_summary(s: Setup) -> dict:
    """Two observable fingerprints of drug-level propensity: how strongly history predicts outcome (beta on logit r,
    conditional logit) and how alike close analogues' histories are (corr of smoothed r over T >= 0.4 pairs)."""
    P = s.P
    r = (s.A + s.kappa * s.pi) / (s.N + s.kappa)
    hi = P.T >= HI
    return dict(beta_logit_r=float(s.nulls["drug"].beta[0]), corr_r_hi=float(np.corrcoef(r[P.i[hi]], r[P.j[hi]])[0, 1]))


def calibration(st, u_all, fp_index, Tm, codes, q_mol, um, K, deg, rng, n, log) -> None:
    """Pure drug-propensity worlds (no indication-specific term) on a grid of history noise sigma and analogue sharing
    lambda. Each world: score_md = sqrt(lam) z(analogue-smoothed quality) + sqrt(1-lam) z(own quality) + sigma noise,
    top a_d per disease approved. Reports the history fingerprints next to the association each null leaves behind, so
    the real data can be compared with worlds whose history looks like it. The real data is the first row."""
    zs = lambda v: (v - v.mean()) / v.std()  # noqa: E731
    rows = []

    def measure(name, s2, **kw):
        Q = s2.P
        r = evaluate(Q, [s2.nulls[k] for k in ("disease", "drug")], n, 0, schemes=("hl",), fe=False)
        row = dict(world=name, **kw, **history_summary(s2))
        for nl in ("disease", "drug"):
            for stat in ("phi_exc_hi", "pA_lift_hi", "rho_e_hi"):
                sm = summarize(r["pair"], f"{nl}.{stat}")
                row[f"{nl}.{stat}"] = float(sm["value"])
                row[f"{nl}.{stat}.p"] = float(sm["p_perm"])
        rows.append(row)

    measure("real data", st)
    for rep in range(N_CAL_REP):
        q_an = (K @ rng.normal(size=K.shape[0])) / deg  # fresh analogue-smoothed and own quality per replicate
        own = rng.normal(size=K.shape[0])
        for lam in (1.0, 0.5):
            q = np.sqrt(lam) * zs(q_an) + np.sqrt(1 - lam) * zs(own)
            for sigma in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
                us = synth_labels(u_all, q[um] + sigma * rng.normal(size=len(u_all)))
                measure("drug quality only", pipeline(us, us, fp_index, Tm, codes, n_draws=n, seed=SEED + 31 + rep),
                        lam=lam, sigma=sigma, rep=rep)
        log(f"calibration replicate {rep} done")
    df = pd.DataFrame(rows)
    for stat in ("phi_exc_hi", "rho_e_hi"):
        df[f"absorbed.{stat}"] = 1 - df[f"drug.{stat}"] / df[f"disease.{stat}"]
    df.to_csv(HERE / "calibration.csv", index=False)


if __name__ == "__main__":
    main()
