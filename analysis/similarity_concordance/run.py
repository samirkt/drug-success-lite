#!/usr/bin/env python3
"""Do chemically similar molecules trialled for the same disease share approval outcomes beyond the disease base rate?

    uv run python analysis/similarity_concordance/run.py            # full (1000 permutations / bootstrap replicates)
    uv run python analysis/similarity_concordance/run.py --quick    # 100 / 100, for iteration
    uv run python analysis/similarity_concordance/plots.py          # figures from the CSVs

Retrospective association study. Read-only, no training. Inputs: data/datasets/ours_di.parquet (14,134 modeling rows),
data/features/fingerprints.parquet (ECFP4, radius 2, 2048 bits). Reuses load()/units()/tanimoto() from
analysis/within_disease_feasibility/run.py and is_specific() from its subgroups.py.

Units. Molecule = canonical SMILES (repo convention; InChIKey first block of the largest fragment as sensitivity).
Disease = example_id suffix. One unit per (molecule, disease), approved if any row is. Primary cohort = diseases with
>=1 approved and >=1 failed distinct molecule (727). In single-outcome diseases every pair is trivially concordant and
a within-disease permutation is degenerate, so they carry no information about similarity.

Pairs. Every unordered pair of distinct molecules within a disease: type AA / FF / AF, concordance c = 1[AA or FF],
ECFP4 Tanimoto T.

Null. Labels are permuted among the molecules of each disease (disease approval counts fixed). Under this null every
pair in disease d is concordant with probability p_d = [a(a-1) + f(f-1)] / [n(n-1)] whatever its similarity, so the
analytic expectation of any (weighted) bin concordance is the weighted mean of p_d. Excess = observed - expected.
Permutations give the null band and p-values (two-sided, (k+1)/(N+1)).

Weighting. "pair": every pair counts once. "disease": each pair weighs 1/(pairs in its disease), so every disease
contributes equal total weight and large indications (neoplasms, covid-19, T2D) do not dominate.

CIs. Pairs share diseases and molecules. Two cluster bootstraps: diseases resampled with replacement; molecules
resampled with replacement (pigeonhole: pair weight = product of its molecules' multiplicities). Excess is recomputed
against the analytic expectation inside every replicate. Primary CI = the wider (union) of the two.

Disease-FE slope. Linear probability model c ~ T with a disease fixed effect (within-disease demeaning, weighted
least squares). The fixed effect absorbs the disease base rate; the slope is the change in concordance probability per
unit Tanimoto. statsmodels is not in the environment and a linear FE model is exact under the permutation calibration,
so no logit is fitted.

Outputs (this directory): cohort.csv, bins.csv, headline.csv, sensitivity.csv, mechanism.csv, selftest.csv,
pairs.parquet. Association only: nothing here says similarity causes shared outcomes.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "analysis"))
import common  # noqa: E402  (N_BOOT, SEED, LEVEL)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


wdf = _load_module("wdf_run", REPO / "analysis/within_disease_feasibility/run.py")
sg = wdf.sg

# ---------------------------------------------------------------- config
MAIN_CUTS = (0.2, 0.3, 0.4, 0.55, 0.7)
MAIN_LABELS = ["[0,.2)", "[.2,.3)", "[.3,.4)", "[.4,.55)", "[.55,.7)", "[.7,1)", "=1"]
LO, HI = 0.3, 0.4  # headline contrast: T >= HI vs T < LO
N_TOP_EXCLUDE = 10
LEVEL = common.LEVEL
SEED = common.SEED


# ---------------------------------------------------------------- molecule identity
def inchikey_from_smiles(smiles) -> str | None:
    """InChIKey of the largest fragment; None if unparsable. Copied from scripts/build_rd_benchmark.py:143."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = max(Chem.GetMolFrags(mol, asMols=True), key=lambda m: m.GetNumHeavyAtoms())
    try:
        return Chem.MolToInchiKey(mol) or None
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------- pair structure
@dataclass
class Pairs:
    dis: np.ndarray      # disease code per pair
    i: np.ndarray        # unit index per pair (units sorted by disease)
    j: np.ndarray
    mi: np.ndarray       # global molecule code per pair end
    mj: np.ndarray
    T: np.ndarray
    y: np.ndarray        # unit labels (0/1, int)
    ugrp: np.ndarray     # disease code per unit
    umol: np.ndarray     # molecule name per unit
    dis_names: np.ndarray
    mol_names: np.ndarray
    Z: dict = field(default_factory=dict)       # extra pair covariates for the FE model
    schemes: dict = field(default_factory=dict)  # name -> (codes, n_bins, labels)

    @property
    def nd(self) -> int:
        return len(self.dis_names)

    @property
    def nm(self) -> int:
        return len(self.mol_names)

    def disease_counts(self):
        n = np.bincount(self.ugrp, minlength=self.nd).astype(float)
        a = np.bincount(self.ugrp, weights=self.y, minlength=self.nd)
        return a, n

    def consts(self) -> dict:
        """Per-pair null constants from disease composition (fixed under within-disease permutation)."""
        a, n = self.disease_counts()
        f = n - a
        nn = n * (n - 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            k = dict(pc=(a * (a - 1) + f * (f - 1)) / nn, eA2=2 * a * (a - 1) / nn, eAa=2 * a / n,
                     eF2=2 * f * (f - 1) / nn, eFa=2 * f / n)
        return {key: v[self.dis] for key, v in k.items()}

    def npairs(self) -> np.ndarray:
        return np.bincount(self.dis, minlength=self.nd).astype(float)

    def subset(self, mask: np.ndarray) -> "Pairs":
        return replace(self, dis=self.dis[mask], i=self.i[mask], j=self.j[mask], mi=self.mi[mask], mj=self.mj[mask],
                       T=self.T[mask], Z={k: v[mask] for k, v in self.Z.items()},
                       schemes={k: (c[mask], nb, lab) for k, (c, nb, lab) in self.schemes.items()})

    def add_default_schemes(self, deciles: bool = True) -> "Pairs":
        b = np.digitize(self.T, MAIN_CUTS)
        b[self.T >= 1 - 1e-9] = len(MAIN_CUTS) + 1
        s = dict(self.schemes)
        s["main"] = (b, len(MAIN_LABELS), MAIN_LABELS)
        s["hl"] = (np.where(self.T >= HI, 2, np.where(self.T < LO, 0, 1)), 3, [f"T<{LO}", "mid", f"T>={HI}"])
        if deciles:
            edges = np.unique(np.quantile(self.T, np.linspace(0, 1, 11)))
            inner = edges[1:-1]
            codes = np.searchsorted(inner, self.T, side="right")
            labs = [f"[{lo:.3f},{hi:.3f}{']' if k == len(edges) - 2 else ')'}" for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]))]
            s["dec"] = (codes, len(labs), labs)
        return replace(self, schemes=s)


def build_pairs(u: pd.DataFrame, fp_index: dict, Tm: np.ndarray, deciles: bool = True) -> Pairs:
    """u: columns drug (molecule id), dis, label. Keeps mixed-outcome diseases; all unordered distinct-molecule pairs."""
    g = u.groupby("dis")["label"].agg(["sum", "size"])
    keep = g.index[(g["sum"] > 0) & (g["sum"] < g["size"])]
    u = u[u.dis.isin(keep)].sort_values(["dis", "drug"]).reset_index(drop=True)
    dcode, dnames = pd.factorize(u.dis, sort=True)
    mcode, mnames = pd.factorize(u.drug, sort=True)
    fpi = u.drug.map(fp_index).to_numpy()
    assert not pd.isna(fpi).any(), "molecule without fingerprint"
    fpi = fpi.astype(int)
    starts = np.flatnonzero(np.r_[True, dcode[1:] != dcode[:-1]])
    ends = np.r_[starts[1:], len(u)]
    I, J = [], []
    for s, e in zip(starts, ends):
        a, b = np.triu_indices(e - s, 1)
        I.append(a + s)
        J.append(b + s)
    i, j = np.concatenate(I), np.concatenate(J)
    assert (mcode[i] != mcode[j]).all(), "pair of identical molecules"
    T = Tm[fpi[i], fpi[j]].astype(float)
    assert np.isfinite(T).all() and (T >= 0).all() and (T <= 1 + 1e-9).all()
    P = Pairs(dis=dcode[i], i=i, j=j, mi=mcode[i], mj=mcode[j], T=np.clip(T, 0, 1), y=u.label.to_numpy().astype(int),
              ugrp=dcode, umol=u.drug.to_numpy(), dis_names=np.asarray(dnames), mol_names=np.asarray(mnames))
    return P.add_default_schemes(deciles)


# ---------------------------------------------------------------- statistics
def fe_ols(dis: np.ndarray, w: np.ndarray, X: list[np.ndarray], yv: np.ndarray, nd: int) -> np.ndarray:
    """Weighted least squares of yv on X with a disease fixed effect (within-disease demeaning)."""
    W = np.bincount(dis, w, nd)
    Ws = np.where(W > 0, W, 1.0)

    def dm(v):
        return v - (np.bincount(dis, w * v, nd) / Ws)[dis]

    sw = np.sqrt(w)
    Xd = np.column_stack([dm(x) for x in X]) * sw[:, None]
    yd = dm(yv) * sw
    beta, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
    return beta


def stats(P: Pairs, k: dict, y: np.ndarray, w: np.ndarray, schemes=("main", "hl", "dec"), fe: bool = True) -> dict:
    yi, yj = y[P.i].astype(float), y[P.j].astype(float)
    aa = yi * yj
    ff = (1 - yi) * (1 - yj)
    c = aa + ff
    out: dict = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for s in schemes:
            b, nb, _ = P.schemes[s]

            def S(v=None):
                return np.bincount(b, w if v is None else w * v, nb)

            W = S()
            obs, exp = S(c) / W, S(k["pc"]) / W
            out[f"{s}.w"] = W
            out[f"{s}.obs"] = obs
            out[f"{s}.exp"] = exp
            out[f"{s}.exc"] = obs - exp
            out[f"{s}.ratio"] = obs / exp
            out[f"{s}.sAA"] = S(aa) / W
            out[f"{s}.sFF"] = S(ff) / W
            out[f"{s}.sAF"] = 1 - out[f"{s}.sAA"] - out[f"{s}.sFF"]
            # P(partner approved | approved anchor) over ordered pairs, and the failed-anchor analogue
            out[f"{s}.pA_obs"] = S(2 * aa) / S(yi + yj)
            out[f"{s}.pA_exp"] = S(k["eA2"]) / S(k["eAa"])
            out[f"{s}.pA_exc"] = out[f"{s}.pA_obs"] - out[f"{s}.pA_exp"]
            out[f"{s}.pF_obs"] = S(2 * ff) / S(2 - yi - yj)
            out[f"{s}.pF_exp"] = S(k["eF2"]) / S(k["eFa"])
            out[f"{s}.pF_exc"] = out[f"{s}.pF_obs"] - out[f"{s}.pF_exp"]
            # Decomposition. Concordance = 1 - AF share, and AF share depends on (i) how many approved ends the bin
            # holds and (ii) whether the two ends' outcomes are associated. (i) "app": approved-end share vs null.
            # (ii) "phi": label correlation over ordered pairs in the bin, (4 AA FF - AF^2) / ((2AA+AF)(2FF+AF)).
            # It is 0 under independence whatever the approved share; its null (pooling across diseases) comes from
            # the permutations.
            out[f"{s}.app_obs"] = S((yi + yj) / 2) / W
            out[f"{s}.app_exp"] = S(k["eAa"] / 2) / W
            out[f"{s}.app_exc"] = out[f"{s}.app_obs"] - out[f"{s}.app_exp"]
            AA, FF = S(aa), S(ff)
            AF = W - AA - FF
            out[f"{s}.phi"] = (4 * AA * FF - AF ** 2) / ((2 * AA + AF) * (2 * FF + AF))
        if "hl" in schemes:
            for m in ("exc", "pA_exc", "pF_exc", "app_exc", "phi"):
                v = out[f"hl.{m}"]
                out[f"{m}_hi"] = v[2]
                out[f"{m}_lo"] = v[0]
                out[f"{m}_hi_minus_lo"] = v[2] - v[0]
            out["pA_lift_hi"] = out["hl.pA_obs"][2] / out["hl.pA_exp"][2]
    if fe:
        beta = fe_ols(P.dis, w, [P.T, *P.Z.values()], c, P.nd)
        for name, bval in zip(["T", *P.Z], beta):
            out[f"fe.{name}"] = bval
    return out


def base_weights(P: Pairs) -> dict:
    return {"pair": np.ones(len(P.T)), "disease": 1.0 / P.npairs()[P.dis]}


def permute_within(P: Pairs, rng) -> np.ndarray:
    """Shuffle unit labels within each disease (units are sorted by disease, so lexsort keeps groups in place)."""
    order = np.lexsort((rng.random(len(P.y)), P.ugrp))
    return P.y[order]


def evaluate(P: Pairs, n_perm: int, n_boot: int, schemes=("main", "hl", "dec"), fe: bool = True, seed: int = SEED) -> dict:
    k = P.consts()
    bw = base_weights(P)
    res = {wt: {"obs": stats(P, k, P.y, w, schemes, fe), "perm": [], "bd": [], "bm": []} for wt, w in bw.items()}
    rng = np.random.default_rng(seed)
    for _ in range(n_perm):
        yp = permute_within(P, rng)
        for wt, w in bw.items():
            res[wt]["perm"].append(stats(P, k, yp, w, schemes, fe))
    rng = np.random.default_rng(seed + 1)
    for _ in range(n_boot):
        md = np.bincount(rng.integers(0, P.nd, P.nd), minlength=P.nd).astype(float)[P.dis]
        mm = np.bincount(rng.integers(0, P.nm, P.nm), minlength=P.nm).astype(float)
        mm = mm[P.mi] * mm[P.mj]
        for wt, w in bw.items():
            res[wt]["bd"].append(stats(P, k, P.y, w * md, schemes, fe))
            res[wt]["bm"].append(stats(P, k, P.y, w * mm, schemes, fe))
    for wt in res:
        for part in ("perm", "bd", "bm"):
            lst = res[wt][part]
            res[wt][part] = {key: np.array([d[key] for d in lst], dtype=float) for key in lst[0]} if lst else {}
    return res


def _q(a: np.ndarray):
    lo = (1 - LEVEL) / 2
    if a is None or len(a) == 0:
        return np.nan, np.nan
    return np.nanquantile(a, lo, axis=0), np.nanquantile(a, 1 - lo, axis=0)


def _p_two_sided(obs, null):
    if len(null) == 0:
        return np.nan
    mu = np.nanmean(null, axis=0)
    return (1 + np.sum(np.abs(null - mu) >= np.abs(obs - mu) - 1e-12, axis=0)) / (1 + len(null))


def summarize(r: dict, key: str) -> dict:
    """Point, null mean/band, permutation p, and the two cluster-bootstrap CIs (+ their union) for one statistic."""
    obs = r["obs"][key]
    null = r["perm"].get(key)
    dlo, dhi = _q(r["bd"].get(key))
    mlo, mhi = _q(r["bm"].get(key))
    nlo, nhi = _q(null)
    mu = np.nanmean(null, axis=0) if null is not None and len(null) else np.nan
    ci_lo, ci_hi = np.fmin(dlo, mlo), np.fmax(dhi, mhi)
    # vs_null: value and CI shifted by the full-sample permutation mean (the null is ~0 for exc/fe stats by
    # construction; for phi it is the pooled-across-diseases baseline).
    return dict(value=obs, null_mean=mu, null_lo=nlo, null_hi=nhi, p_perm=_p_two_sided(obs, null) if null is not None else np.nan,
                ci_disease_lo=dlo, ci_disease_hi=dhi, ci_molecule_lo=mlo, ci_molecule_hi=mhi, ci_lo=ci_lo, ci_hi=ci_hi,
                vs_null=obs - mu, vs_null_ci_lo=ci_lo - mu, vs_null_ci_hi=ci_hi - mu)


# ---------------------------------------------------------------- tables
HEADLINE_STATS = ["fe.T", "exc_hi", "exc_lo", "exc_hi_minus_lo", "phi_hi", "phi_lo", "phi_hi_minus_lo", "app_exc_hi",
                  "app_exc_hi_minus_lo", "pA_exc_hi", "pA_exc_hi_minus_lo", "pF_exc_hi_minus_lo", "pA_lift_hi"]


def bins_table(P: Pairs, res: dict) -> pd.DataFrame:
    rows = []
    for s in ("main", "dec", "hl"):
        b, nb, labs = P.schemes[s]
        npairs = np.bincount(b, minlength=nb)
        ndis = np.array([len(np.unique(P.dis[b == q])) for q in range(nb)])
        for wt, r in res.items():
            per = {m: summarize(r, f"{s}.{m}") for m in ("obs", "exc", "pA_obs", "pA_exc", "pF_obs", "pF_exc", "app_exc", "phi")}
            for q in range(nb):
                row = dict(scheme=s, weighting=wt, bin=q, label=labs[q], n_pairs=int(npairs[q]), n_diseases=int(ndis[q]),
                           share_AA=r["obs"][f"{s}.sAA"][q], share_FF=r["obs"][f"{s}.sFF"][q], share_AF=r["obs"][f"{s}.sAF"][q],
                           expected=r["obs"][f"{s}.exp"][q], ratio=r["obs"][f"{s}.ratio"][q],
                           pA_expected=r["obs"][f"{s}.pA_exp"][q], pF_expected=r["obs"][f"{s}.pF_exp"][q],
                           app_obs=r["obs"][f"{s}.app_obs"][q], app_expected=r["obs"][f"{s}.app_exp"][q])
                for m, sm in per.items():
                    row[m] = sm["value"][q]
                    fields = ["null_lo", "null_hi", "ci_lo", "ci_hi", "ci_disease_lo", "ci_disease_hi", "ci_molecule_lo", "ci_molecule_hi"]
                    if m.endswith("exc") or m == "phi":
                        fields += ["p_perm", "null_mean"]
                    for f_ in fields:
                        row[f"{m}_{f_}"] = np.asarray(sm[f_])[q] if np.ndim(sm[f_]) else sm[f_]
                rows.append(row)
    return pd.DataFrame(rows)


def headline_rows(res: dict, keys=HEADLINE_STATS, **extra) -> list[dict]:
    rows = []
    for wt, r in res.items():
        for key in keys:
            if key not in r["obs"]:
                continue
            sm = summarize(r, key)
            rows.append(dict(**extra, weighting=wt, stat=key, **{k: float(v) for k, v in sm.items()}))
    return rows


# ---------------------------------------------------------------- variants
def propensity(u_all: pd.DataFrame, P: Pairs) -> tuple[np.ndarray, np.ndarray]:
    """Leave-this-disease-out approval rate of each pair end's molecule (from all units, every disease). NaN if the
    molecule has no other disease. Returns (r_i, r_j)."""
    agg = u_all.groupby("drug")["label"].agg(["sum", "size"])
    A = pd.Series(P.umol).map(agg["sum"]).to_numpy(float)
    N = pd.Series(P.umol).map(agg["size"]).to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(N > 1, (A - P.y) / (N - 1), np.nan)
    return r[P.i], r[P.j]


def approved_elsewhere(u_all: pd.DataFrame) -> pd.Series:
    """Per unit: molecule approved for at least one OTHER disease."""
    tot = u_all.groupby("drug")["label"].transform("sum")
    return (tot - u_all["label"]) > 0


def mol_sets(d: pd.DataFrame, col: str) -> dict:
    out: dict = {}
    for m, v in zip(d["mol"], d[col]):
        if v is not None and len(v):
            out.setdefault(m, set()).update(map(str, v))
    return out


def pair_set_features(P: Pairs, sets: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(both covered, shared >=1 element, Jaccard) per pair, cached over unique molecule pairs."""
    names = P.mol_names
    cache: dict = {}
    both = np.zeros(len(P.T), bool)
    shared = np.zeros(len(P.T), float)
    jac = np.zeros(len(P.T), float)
    for n, (a, b) in enumerate(zip(P.mi, P.mj)):
        key = (a, b) if a < b else (b, a)
        v = cache.get(key)
        if v is None:
            sa, sb = sets.get(names[a]), sets.get(names[b])
            if sa and sb:
                inter = len(sa & sb)
                v = (True, float(inter > 0), inter / len(sa | sb))
            else:
                v = (False, 0.0, 0.0)
            cache[key] = v
        both[n], shared[n], jac[n] = v
    return both, shared, jac


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="100 permutations / bootstrap replicates everywhere")
    args = ap.parse_args()
    n_perm = n_boot = 100 if args.quick else common.N_BOOT
    n_sens = 100 if args.quick else 500
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    d = wdf.load()
    fp = pd.read_parquet(REPO / "data/features/fingerprints.parquet", columns=["candidate_id", "ecfp4"])
    dfp = d.merge(fp, on="candidate_id", how="left")
    assert dfp.ecfp4.notna().all()
    fp_index, Tm = wdf.tanimoto(dfp[["mol", "ecfp4"]])
    np.fill_diagonal(Tm, np.nan)  # self-similarity never enters a pair
    mols = list(fp_index)
    log(f"{len(d)} rows, {len(mols)} molecules, Tanimoto {Tm.shape}")

    # InChIKey first block of the largest fragment (falls back to the SMILES itself if RDKit cannot parse it)
    ik = {m: inchikey_from_smiles(m) for m in mols}
    block = {m: (k[:14] if k else m) for m, k in ik.items()}
    log(f"InChIKey blocks: {len(set(block.values()))} distinct from {len(mols)} SMILES ({sum(v is None for v in ik.values())} unparsable)")

    u_all, conflicts = wdf.units(d, "mol", "dis")
    P = build_pairs(u_all, fp_index, Tm)
    bl = pd.Series(block)
    same_block = (bl.reindex(P.mol_names[P.mi]).to_numpy() == bl.reindex(P.mol_names[P.mj]).to_numpy())
    specific = np.array([sg.is_specific(x) for x in P.dis_names])
    a, n = P.disease_counts()
    log(f"primary: {P.nd} diseases, {len(P.T)} pairs, {P.nm} molecules, {conflicts} conflicting units")

    # ---- cohort
    g = u_all.groupby("dis")["label"].agg(a="sum", n="size")
    yi, yj = P.y[P.i], P.y[P.j]
    cohort = [
        dict(item="rows", value=len(d)), dict(item="molecules (canonical SMILES)", value=len(mols)),
        dict(item="molecules (InChIKey block)", value=len(set(block.values()))),
        dict(item="diseases", value=len(g)), dict(item="(molecule, disease) units", value=len(u_all)),
        dict(item="units with conflicting labels (resolved approved)", value=conflicts),
        dict(item="diseases with >=2 molecules", value=int((g.n >= 2).sum())),
        dict(item="single-outcome diseases with >=2 molecules (excluded)", value=int(((g.n >= 2) & ((g.a == 0) | (g.a == g.n))).sum())),
        dict(item="pairs in single-outcome diseases (excluded)", value=int(((g.n * (g.n - 1) // 2)[(g.a == 0) | (g.a == g.n)]).sum())),
        dict(item="mixed-outcome diseases (primary cohort)", value=P.nd),
        dict(item="  of which specific (not NON_SPECIFIC)", value=int(specific.sum())),
        dict(item="units in primary cohort", value=len(P.y)), dict(item="molecules in primary cohort", value=P.nm),
        dict(item="pairs", value=len(P.T)), dict(item="AA pairs", value=int((yi & yj).sum())),
        dict(item="FF pairs", value=int(((1 - yi) & (1 - yj)).sum())), dict(item="AF pairs", value=int((yi != yj).sum())),
        dict(item="pairs T=1 (identical ECFP4, distinct SMILES)", value=int((P.T >= 1 - 1e-9).sum())),
        dict(item="pairs same InChIKey block", value=int(same_block.sum())),
        dict(item=f"pairs T>={HI}", value=int((P.T >= HI).sum())), dict(item=f"pairs T<{LO}", value=int((P.T < LO).sum())),
        dict(item="largest disease share of pairs", value=float(P.npairs().max() / len(P.T))),
        dict(item="largest disease", value=str(P.dis_names[P.npairs().argmax()])),
    ]
    pd.DataFrame(cohort).to_csv(HERE / "cohort.csv", index=False)
    assert P.nd == 727 and int((yi != yj).sum()) == 52336, "cohort differs from within_disease_feasibility/RESULTS.md"

    pd.DataFrame(dict(dis=P.dis_names[P.dis], mol_i=P.mol_names[P.mi], mol_j=P.mol_names[P.mj], T=P.T,
                      type=np.where(yi & yj, "AA", np.where(yi | yj, "AF", "FF")), c=(yi == yj).astype(np.int8),
                      n_mol_dis=n[P.dis].astype(int), p_dis=P.consts()["pc"], specific=specific[P.dis],
                      same_inchikey_block=same_block)).to_parquet(HERE / "pairs.parquet", index=False)

    # ---- primary
    log(f"primary: {n_perm} permutations, {n_boot} x2 bootstrap")
    res = evaluate(P, n_perm, n_boot)
    for wt, r in res.items():  # sanity: permutation mean matches the analytic expectation
        nm_, sd = r["perm"]["main.obs"].mean(0), r["perm"]["main.obs"].std(0)
        ok = np.abs(nm_ - r["obs"]["main.exp"]) <= 5 * sd / np.sqrt(n_perm) + 1e-9
        assert ok.all(), f"permutation mean != analytic expectation ({wt}): {nm_} vs {r['obs']['main.exp']}"
    bins = bins_table(P, res)
    bins.to_csv(HERE / "bins.csv", index=False)
    pd.DataFrame(headline_rows(res, setting="primary", n_pairs=len(P.T), n_diseases=P.nd)).to_csv(HERE / "headline.csv", index=False)
    log("primary done")

    # ---- sensitivity
    sens: list[dict] = []
    SENS_KEYS = ["exc_hi_minus_lo", "exc_hi", "phi_hi", "phi_hi_minus_lo", "app_exc_hi", "pA_exc_hi_minus_lo", "fe.T"]

    def run_variant(name: str, Q: Pairs, keys=SENS_KEYS, note: str = ""):
        Q = Q.add_default_schemes(deciles=False)
        r = evaluate(Q, n_sens, n_sens, schemes=("hl",))
        sens.extend(headline_rows(r, keys, setting=name, note=note, n_pairs=len(Q.T), n_diseases=len(np.unique(Q.dis)),
                                  n_hi_pairs=int((Q.T >= HI).sum())))
        log(f"sensitivity: {name} ({len(Q.T)} pairs)")

    run_variant("primary", P)
    run_variant("exclude T=1 pairs", P.subset(P.T < 1 - 1e-9))
    run_variant("exclude same-InChIKey-block pairs", P.subset(~same_block))
    run_variant("exclude T=1 and same-block pairs", P.subset((P.T < 1 - 1e-9) & ~same_block))
    ub = u_all.assign(drug=u_all.drug.map(block)).groupby(["drug", "dis"], as_index=False)["label"].max()
    fp_block = {}
    for m, i in fp_index.items():
        fp_block.setdefault(block[m], i)  # representative fingerprint: first SMILES of the block
    run_variant("molecule = InChIKey block", build_pairs(ub, fp_block, Tm, deciles=False))
    run_variant("specific diseases only", build_pairs(u_all[u_all.dis.map(sg.is_specific)], fp_index, Tm, deciles=False))
    top = P.dis_names[np.argsort(-P.npairs())[:N_TOP_EXCLUDE]]
    run_variant(f"exclude {N_TOP_EXCLUDE} largest diseases", build_pairs(u_all[~u_all.dis.isin(top)], fp_index, Tm, deciles=False),
                note="; ".join(top))
    run_variant("train split only", build_pairs(wdf.units(d[d.split == "train"], "mol", "dis")[0], fp_index, Tm, deciles=False))
    run_variant("disease = identical ICD set", build_pairs(wdf.units(d, "mol", "icdset")[0], fp_index, Tm, deciles=False))
    run_variant("exclude molecules approved for another disease",
                build_pairs(u_all[~approved_elsewhere(u_all)], fp_index, Tm, deciles=False))
    ri, rj = propensity(u_all, P)
    has = np.isfinite(ri) & np.isfinite(rj)
    q = ri * rj + (1 - ri) * (1 - rj)
    Pq = P.subset(has)
    run_variant("propensity subset (both molecules in another disease), unadjusted", Pq, keys=["fe.T"])
    run_variant("propensity subset, FE slope adjusted for drug propensity", replace(Pq, Z={"q_propensity": q[has]}),
                keys=["fe.T", "fe.q_propensity"],
                note="q = r_i r_j + (1-r_i)(1-r_j), r = molecule's leave-this-disease-out approval rate; q held fixed under permutation")
    pd.DataFrame(sens).to_csv(HERE / "sensitivity.csv", index=False)

    # ---- mechanism
    tsets, psets = mol_sets(d, "drug_targets"), mol_sets(d, "reactome_pathway_ids")
    bt, st, jt = pair_set_features(P, tsets)
    bp, sp, jp = pair_set_features(P, psets)
    cov = bt & bp
    unit_has_t = np.array([m in tsets for m in P.umol])
    mech: list[dict] = [
        dict(section="coverage", item="pairs with targets for both molecules", value=float(bt.mean())),
        dict(section="coverage", item="pairs with Reactome pathways for both", value=float(bp.mean())),
        dict(section="coverage", item="pairs with both (mechanism subset)", value=float(cov.mean())),
        dict(section="coverage", item="pairs in mechanism subset (n)", value=float(cov.sum())),
        dict(section="coverage", item="approved units with target data", value=float(unit_has_t[P.y == 1].mean())),
        dict(section="coverage", item="failed units with target data", value=float(unit_has_t[P.y == 0].mean())),
        dict(section="coverage", item="shared-target share among covered pairs", value=float(st[cov].mean())),
        dict(section="coverage", item="shared-pathway share among covered pairs", value=float(sp[cov].mean())),
        dict(section="coverage", item=f"corr(T, target Jaccard) covered pairs", value=float(np.corrcoef(P.T[cov], jt[cov])[0, 1])),
    ]
    Pm = P.subset(cov)
    hi = (Pm.T >= HI).astype(int)
    cell_labels = [f"T<{HI}, no shared target", f"T<{HI}, shared target", f"T>={HI}, no shared target", f"T>={HI}, shared target"]
    Pm.schemes["mech"] = (2 * hi + st[cov].astype(int), 4, cell_labels)
    Pm.schemes["mechp"] = (2 * hi + sp[cov].astype(int), 4, [s.replace("target", "pathway") for s in cell_labels])
    log(f"mechanism subset {len(Pm.T)} pairs")
    r0 = evaluate(Pm, n_perm, n_boot, schemes=("mech", "mechp", "hl"))
    for s in ("mech", "mechp"):
        b, nb, labs = Pm.schemes[s]
        for wt, r in r0.items():
            sm = {m: summarize(r, f"{s}.{m}") for m in ("obs", "exc", "pA_exc", "app_exc", "phi")}
            for cidx in range(nb):
                mech.append(dict(section=f"cells_{'target' if s == 'mech' else 'pathway'}", item=labs[cidx], weighting=wt,
                                 n_pairs=int((b == cidx).sum()), expected=float(r["obs"][f"{s}.exp"][cidx]),
                                 **{f"{m}_{f_}": float(np.asarray(v[f_])[cidx]) for m, v in sm.items()
                                    for f_ in ("value", "null_mean", "ci_lo", "ci_hi", "p_perm")}))
    for row in headline_rows(r0, ["fe.T"]):
        mech.append(dict(section="fe_model", item="M0: c ~ T", **row))
    Pz = replace(Pm, Z={"shared_target": st[cov], "shared_pathway": sp[cov]})
    r1 = evaluate(Pz, n_perm, n_boot, schemes=("hl",))
    for row in headline_rows(r1, ["fe.T", "fe.shared_target", "fe.shared_pathway"]):
        mech.append(dict(section="fe_model", item="M1: c ~ T + shared_target + shared_pathway", **row))
    pd.DataFrame(mech).to_csv(HERE / "mechanism.csv", index=False)
    log("mechanism done")

    selftest(P, Tm, mols)
    log("self-test passed; done")


def selftest(P: Pairs, Tm: np.ndarray, mols: list, n: int = 200) -> pd.DataFrame:
    """Injected similarity-structured labels must be detected; within-disease shuffled labels must not.
    Latent score = mean random noise over each molecule's T >= 0.4 neighbourhood (itself included), so close analogues
    share scores. Within each disease the a_d highest-scoring units are labelled approved (disease counts preserved)."""
    rng = np.random.default_rng(SEED + 7)
    K = (np.nan_to_num(Tm, nan=1.0) >= HI).astype(float)
    z_mol = (K @ rng.normal(size=len(mols))) / K.sum(1)
    z = pd.Series(P.umol).map(dict(zip(mols, z_mol))).to_numpy() + rng.normal(scale=z_mol.std() * 0.25, size=len(P.y))
    a_int = P.disease_counts()[0].astype(int)
    y_syn = np.zeros_like(P.y)
    for gi in range(P.nd):
        idx = np.flatnonzero(P.ugrp == gi)
        y_syn[idx[np.argsort(-z[idx])[:a_int[gi]]]] = 1
    rows = []
    for name, yv in [("injected", y_syn), ("shuffled", permute_within(P, np.random.default_rng(SEED + 9)))]:
        r = evaluate(replace(P, y=yv), n, n, schemes=("hl",))
        rows.extend(headline_rows(r, ["exc_hi_minus_lo", "phi_hi", "fe.T"], setting=name))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "selftest.csv", index=False)
    inj = df[(df.setting == "injected") & (df.weighting == "pair")]
    assert (inj.vs_null > 0).all() and (inj.p_perm < 0.01).all(), f"self-test failed to detect injected signal:\n{inj}"
    shf = df[(df.setting == "shuffled") & (df.weighting == "pair")]
    assert (shf.p_perm > 0.01).all(), f"self-test: shuffled labels look significant:\n{shf}"
    return df


if __name__ == "__main__":
    main()
