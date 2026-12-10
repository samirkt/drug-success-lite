#!/usr/bin/env python3
"""Brier score (mean squared error of the probability; lower is better): calibrated models vs baselines.

Temporal holdout (2,637 programs starting >= 2020) and its 2020-2021 subset. Methods:
  full, md     Platt-calibrated released models. md uses its saved calibrator. full ships none, so one is fitted with
               the same repro/src/calibration.py:fit_calibrator call that made md's (train + validation only, seed 0).
  disease, drug_rate, combined   historical approval rates (baseline_incremental_value/core.py, M = 1); combined is a
               fitted logistic regression, turned into a probability with the sigmoid.
  txgnn        TxGNN, the pair's own KG edges removed, Platt-calibrated on training-period pairs. Covers fewer
               programs, so it is compared on the covered groups only, with every method rescored there.
  constant     training approval rate (reference only).
Difference = model - baseline (negative = model better). Paired drug-cluster bootstrap, 100,000 resamples, seed 0;
Holm correction over the primary tests in each time window.

    PYTHONDONTWRITEBYTECODE=1 uv run python analysis/brier_comparison/run.py --fit-calibrator   # once, 10 model fits
    PYTHONDONTWRITEBYTECODE=1 uv run python analysis/brier_comparison/run.py [--no-txgnn]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
REPRO = REPO / "repro"
CAL = HERE / "cache" / "full_calibrator.joblib"
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "baseline_incremental_value"), str(REPRO / "src")]
import core as C  # noqa: E402
from calibration import PlattCalibrator, fit_calibrator  # noqa: E402
from common import ci_from_draws  # noqa: E402
from config import PCA_COMPONENTS, SEED, TEST_PATH, TRAIN_PATH, VALIDATION_PATH  # noqa: E402
from data import load_split  # noqa: E402
from train import _provenance, load_artifact  # noqa: E402

N_BOOT = 100_000
MODELS = ["full", "md"]
RATES = ["disease", "drug_rate", "combined"]
M_SENS = [5, 10]
WINDOWS = {"full holdout": None, "2020-2021": (2020, 2021)}
EXPECT = {("all", "full holdout"): (2637, 1137, 624), ("all", "2020-2021"): (1486, 798, 210),
          ("txgnn_covered", "full holdout"): (1564, 723, 374), ("txgnn_covered", "2020-2021"): (878, 512, 126)}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


def artifact(name: str) -> dict:
    a = load_artifact(REPRO / "models" / f"{name}.pkl")
    assert a["provenance"] == _provenance(), f"library versions differ from {name}.pkl: {a['provenance']}"
    return a


def fit_full_calibrator() -> None:
    """Repeat train.train()'s calibration step; prove it on md before using it for full."""
    tr, va = load_split(TRAIN_PATH), load_split(VALIDATION_PATH)
    md, full = artifact("molecule_disease"), artifact("full")
    pred = pd.read_parquet(REPRO / "results" / "molecule_disease_predictions.parquet")
    fit = lambda a: fit_calibrator(tr, va, a["features"], seed=SEED, n_components=PCA_COMPONENTS)  # noqa: E731
    got = fit(md).predict(pred["y_proba"])
    err = float(np.abs(got - pred["y_proba_calibrated"]).max())
    print(f"md check: refitted vs saved calibrated test probabilities, max difference {err:.2e}", flush=True)
    assert err <= 1e-6, "refit does not reproduce the saved md calibrator; full would not be comparable"
    CAL.parent.mkdir(exist_ok=True)
    joblib.dump(fit(full), CAL)
    print(f"wrote {CAL}")


def oof_rates(train: pd.DataFrame, M: float) -> pd.DataFrame:
    """Out-of-fold training rates: the folds core.baselines uses."""
    y, out = train["label"].to_numpy(), pd.DataFrame(0.0, index=train.index, columns=["disease", "drug_rate"])
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(train, y):
        for col, key in (("disease", "cat"), ("drug_rate", "drug")):
            out.iloc[b, out.columns.get_loc(col)] = C.smooth_rate(train[key].iloc[a], y[a], train[key].iloc[b], M)[0]
    return out


def load_scores() -> pd.DataFrame:
    train, t = load_module("biv_run", HERE.parent / "baseline_incremental_value" / "run.py").load()
    t = t.rename(columns={"full": "full_raw", "md": "md_raw"})
    p = pd.read_parquet(REPRO / "results" / "molecule_disease_predictions.parquet")
    assert (p["candidate_id"].to_numpy() == t["candidate_id"].to_numpy()).all()
    assert CAL.exists(), "run with --fit-calibrator first"
    artifact("full")
    t["start_year"] = p["start_year"].to_numpy()
    t["md"] = p["y_proba_calibrated"].to_numpy()
    t["full"] = joblib.load(CAL).predict(t["full_raw"])
    for M in [1, *M_SENS]:
        b, lr = C.baselines(train, t, M, grouped=False, seed=0)  # training labels only
        for r in RATES:
            t[r if M == 1 else f"{r}_M{M}"] = sigmoid(b[r]) if r == "combined" else b[r]
        if M == 1:
            oof = oof_rates(train, M)
            ref = type(lr)(C=1e6, max_iter=2000).fit(C.logit(oof.to_numpy()), train["label"])
            assert np.allclose(ref.coef_, lr.coef_), "out-of-fold rates differ from core.baselines"
            for r in ("disease", "drug_rate"):
                t[f"{r}_platt"] = PlattCalibrator.fit(oof[r], train["label"]).predict(b[r])
    t["constant"] = float(train["label"].mean())
    return t


def add_txgnn(t: pd.DataFrame) -> pd.DataFrame:
    """Join weak-mask TxGNN scores to the test rows and Platt-calibrate them on training-period pairs."""
    txf = load_module("txgnn_by_frequency_run", HERE.parent / "txgnn_by_frequency" / "run.py")
    cov = txf.load().query("covered")
    auc = txf.auc(txf.per_drug(cov), "txgnn")
    assert abs(auc - txf.EXPECT["txgnn_auc"]) < 1e-9, f"TxGNN within-drug AUROC {auc} not reproduced"

    cache = HERE.parent / "txgnn_cv" / "cache"
    pairs = pd.read_parquet(cache / "pairs.parquet").query("covered and not conflict")
    pairs = pairs[pairs["orig_split"] == "train"].reset_index(drop=True)  # 'both' dropped: labels include test rows
    w = pd.read_csv(cache / "txgnn_weak.csv", dtype={"tx_drug": str, "tx_node": str}).query("design == 'drug' and repeat == 0")
    ex = pairs.assign(pid=pairs.index, tx_node=pairs["tx_nodes"].str.split("|")).explode("tx_node")
    ex = ex.merge(w[["tx_drug", "tx_node", "weak"]], on=["tx_drug", "tx_node"], how="left", validate="many_to_one")
    assert ex["weak"].notna().all(), "missing training-period TxGNN scores"
    cal = PlattCalibrator.fit(ex.groupby("pid")["weak"].mean().reindex(pairs.index), pairs["label"])
    print(f"TxGNN Platt fit on {len(pairs)} training pairs (approved {pairs['label'].mean():.3f}); slope {cal._lr.coef_[0][0]:.4f}")

    key = cov.set_index(["d", "icd_key"])["txgnn"]
    assert key.index.is_unique
    raw = key.reindex(pd.MultiIndex.from_frame(t[["drug", "exact"]])).to_numpy()
    t["txgnn"] = np.nan
    ok = ~np.isnan(raw)
    t.loc[ok, "txgnn"] = cal.predict(raw[ok])
    return t


def analyze(u: pd.DataFrame, cols: list[str], pairs: list[tuple[str, str]]):
    """Brier levels, paired differences and their bootstrap draws for one group."""
    y = u["label"].to_numpy(dtype=float)
    P = u[cols].to_numpy(dtype=float)
    assert np.isfinite(P).all() and (P >= 0).all() and (P <= 1).all()
    code, drugs = pd.factorize(u["drug"])
    nd = len(drugs)
    S = np.column_stack([np.bincount(code, (P[:, j] - y) ** 2, nd) for j in range(len(cols))])
    n = np.bincount(code, minlength=nd).astype(float)
    rng = np.random.default_rng(0)
    draws = np.empty((N_BOOT, len(cols)))
    for b in range(N_BOOT):
        w = np.bincount(rng.integers(0, nd, nd), minlength=nd).astype(float)
        draws[b] = w @ S / (w @ n)
    pt = dict(zip(cols, S.sum(0) / n.sum()))
    for c in cols:
        assert abs(pt[c] - brier_score_loss(y, u[c])) < 1e-12
    D = dict(zip(cols, draws.T))
    ci = ci_from_draws(D)
    dd = {(a, b): D[a] - D[b] for a, b in pairs}
    dci, dp = ci_from_draws(dd), {k: boot_p(v) for k, v in dd.items()}
    lv = pd.DataFrame([{"method": c, "brier": pt[c], "lo": ci[c][0], "hi": ci[c][1], "mean_pred": P[:, j].mean(),
                        "observed_rate": y.mean()} for j, c in enumerate(cols)])
    cm = pd.DataFrame([{"model": a, "baseline": b, "model_brier": pt[a], "baseline_brier": pt[b], "diff": pt[a] - pt[b],
                        "lo": dci[a, b][0], "hi": dci[a, b][1], "skill_pct": 100 * (1 - pt[a] / pt[b]), "p": dp[a, b]}
                       for a, b in pairs])
    return lv, cm


def boot_p(v: np.ndarray) -> float:
    """Two-sided bootstrap p as common.p_from_draws, but with the +1 correction, so it is never 0."""
    return float(min(1.0, 2 * (1 + min((v <= 0).sum(), (v >= 0).sum())) / (len(v) + 1)))


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit-calibrator", action="store_true")
    ap.add_argument("--no-txgnn", action="store_true")
    args = ap.parse_args()
    if args.fit_calibrator:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
        return fit_full_calibrator()

    t = load_scores()
    if not args.no_txgnn:
        t = add_txgnn(t)
    sens = ([f"{m}_raw" for m in MODELS] + ["disease_platt", "drug_rate_platt"]
            + [f"{r}_M{M}" for M in M_SENS for r in RATES])
    levels, comps = [], []
    for win, years in WINDOWS.items():
        inwin = np.ones(len(t), bool) if years is None else t["start_year"].between(*years).to_numpy()
        for cohort in ["all"] if args.no_txgnn else ["all", "txgnn_covered"]:
            u = t[inwin if cohort == "all" else inwin & t["txgnn"].notna().to_numpy()].reset_index(drop=True)
            size = (len(u), u["drug"].nunique(), int(u["label"].sum()))
            assert size == EXPECT[cohort, win], (cohort, win, size)
            base = RATES + ([] if cohort == "all" else ["txgnn"])
            cols = MODELS + base + ["constant"] + sens
            pairs = [(m, b) for m in MODELS for b in base] + [("full", "md")] + [(m, "constant") for m in MODELS]
            pairs += [(m, f"{m}_raw") for m in MODELS] + [(m, b) for m in MODELS for b in sens[2:]]
            lv, cm = analyze(u, cols, pairs)
            tag = {"cohort": cohort, "window": win, "n_programs": size[0], "n_drugs": size[1], "n_approved": size[2]}
            primary_base = RATES if cohort == "all" else ["txgnn"]
            cm["primary"] = cm["baseline"].isin(primary_base)
            levels.append(lv.assign(**tag))
            comps.append(cm.assign(**tag))
    L, K = pd.concat(levels, ignore_index=True), pd.concat(comps, ignore_index=True)
    K["p_holm"] = np.nan
    for win in WINDOWS:
        m = K["primary"] & (K["window"] == win)
        assert m.sum() == (6 if args.no_txgnn else 8)
        K.loc[m, "p_holm"] = holm(K.loc[m, "p"].to_numpy())

    js = json.loads((REPRO / "results" / "molecule_disease_metrics.json").read_text())["calibration"]
    get = lambda w, c: L.query("cohort == 'all' and window == @w and method == @c")["brier"].iloc[0]  # noqa: E731
    assert abs(get("full holdout", "md") - js["full_test"]["brier_calibrated"]) < 1e-9
    assert abs(get("2020-2021", "md") - js["mature"]["brier_calibrated"]) < 1e-9
    fj = json.loads((REPRO / "results" / "full_metrics.json").read_text())["overall"]["brier"]
    assert abs(get("full holdout", "full_raw") - fj) < 1e-9

    is_s = L["method"].isin(sens)
    ks = K["baseline"].isin(sens)
    L[~is_s].to_csv(HERE / "results.csv", index=False)
    K[~ks].to_csv(HERE / "comparisons.csv", index=False)
    pd.concat([L[is_s].assign(kind="level"), K[ks].assign(kind="difference")]).to_csv(HERE / "sensitivity.csv", index=False)
    t.drop(columns=["icd_codes"]).to_parquet(HERE / "scores.parquet", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
    ff = lambda x: f"{x:.4f}"  # noqa: E731
    print(L[["cohort", "window", "method", "brier", "lo", "hi", "mean_pred", "observed_rate"]].to_string(index=False, float_format=ff))
    print(K[["cohort", "window", "model", "baseline", "diff", "lo", "hi", "skill_pct", "p", "p_holm"]].to_string(index=False, float_format=ff))


if __name__ == "__main__":
    main()
