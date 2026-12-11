#!/usr/bin/env python3
"""E1 step 3-4: evaluate restricted-training models against size-matched subsample models (PROTOCOL 2, E1).

For each buffer T and model (md primary, full):
  * restricted model R_T: harness.ranking on [model_R_T, model_fulldata, combined_R_T] (B = 2,000, seed 0), paired
    differences restricted - full-data and restricted - combined_R_T (combined rate refit on R_T's programs);
  * subsample band: point estimates of the 20 S_T,s models (top-10%, AUROC): mean and 2.5-97.5 percentile range;
  * primary readout: delta_T = top10(md_R_T) - mean_s top10(md_S_T,s), and whether md_R_T falls inside the band.
Holm family (per model): restricted - combined_R_T, top-10%, test cohort, T = 2, 3, 5.
Cohorts: test (2,637) and mature test (2020-21, 1,486; re-ranked within it).

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/e1/run.py
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "validation"))
import harness as H  # noqa: E402

C = H.C
PRED, RES = HERE / "predictions", HERE / "results"
TS = (2, 3, 5)
N_SUB = 20
MODELS = ("md", "full")
COHORTS = {"test": None, "mature": (2020, 2021)}


def load():
    e2 = pd.read_parquet(REPO / "validation" / "e2" / "predictions" / "scores_test.parquet",
                         columns=["candidate_id", "label", "drug", "start_year", "md", "full"])
    t = e2.rename(columns={"md": "md_fulldata", "full": "full_fulldata"})
    mem = pd.read_parquet(HERE / "sets" / "membership.parquet")
    d = REPO / "repro" / "data"
    pool = pd.concat([pd.read_parquet(d / f"{s}.parquet", columns=["candidate_id", "label", "icd_codes"])
                      for s in ("train", "validation")], ignore_index=True)
    assert (pool["candidate_id"].to_numpy() == mem["candidate_id"].to_numpy()).all()
    pool["drug"] = pool["candidate_id"].str.split("__").str[0]
    pool["cat"] = pool["icd_codes"].map(C.flat).map(C.cat_key)
    pool["label"] = pool["label"].astype(int)
    test = pd.read_parquet(d / "test.parquet", columns=["candidate_id", "icd_codes"])
    assert (test["candidate_id"].to_numpy() == t["candidate_id"].to_numpy()).all()
    test["drug"] = test["candidate_id"].str.split("__").str[0]
    test["cat"] = test["icd_codes"].map(C.flat).map(C.cat_key)

    sets = [f"R{T}" for T in TS] + [f"S{T}_{s}" for T in TS for s in range(N_SUB)]
    for sid in sets:
        for m in MODELS:
            p = pd.read_parquet(PRED / f"{sid}_{m}.parquet")
            assert (p["candidate_id"].to_numpy() == t["candidate_id"].to_numpy()).all()
            t[f"{m}_{sid}"] = p["score"].to_numpy()
        if sid.startswith("R"):
            tr = pool[mem[sid].to_numpy()].reset_index(drop=True)
            assert not tr["candidate_id"].isin(t["candidate_id"]).any()
            b, _ = C.baselines(tr, test, 1, grouped=False, seed=0)  # rates from R_T's labels only
            t[f"combined_{sid}"] = b["combined"].to_numpy()
    return t


def point_metrics(u: pd.DataFrame, col: str) -> tuple[float, float]:
    y = u["label"].to_numpy(dtype=float)
    order, ys, starts = C.prep(y, u[col].to_numpy(dtype=float))
    top10 = H.curve(ys, starts, np.ones(len(y)))[9]
    auroc = C.metrics_weighted(ys, starts, np.ones(len(y)))[0]
    return float(top10), float(auroc)


def main() -> None:
    t = load()
    lev_all, dif_all, band_rows = [], [], []
    for cname, years in COHORTS.items():
        u = t if years is None else t[t["start_year"].between(*years)]
        u = u.reset_index(drop=True)
        for T in TS:
            for m in MODELS:
                r, fd, cb = f"{m}_R{T}", f"{m}_fulldata", f"combined_R{T}"
                _, lev, dif = H.ranking(u, [r, fd, cb], None, pairs=[(r, fd), (r, cb)], B=2000, seed=0,
                                        include_random=False)
                tag = dict(cohort=cname, T=T, model=m)
                lev_all.append(lev.assign(**tag))
                dif_all.append(dif.assign(**tag))
                sub = np.array([point_metrics(u, f"{m}_S{T}_{s}") for s in range(N_SUB)])
                rt, ra = point_metrics(u, r)
                for j, met in enumerate(("top10", "auroc")):
                    lo, hi = np.percentile(sub[:, j], [2.5, 97.5])
                    val = (rt, ra)[j]
                    band_rows.append({**tag, "metric": met, "restricted": val, "sub_mean": sub[:, j].mean(),
                                      "sub_sd": sub[:, j].std(ddof=1), "sub_lo": lo, "sub_hi": hi,
                                      "sub_min": sub[:, j].min(), "sub_max": sub[:, j].max(),
                                      "delta_vs_sub_mean": val - sub[:, j].mean(),
                                      "restricted_rank_among_sub": int((sub[:, j] < val).sum()),
                                      "position": "below" if val < lo else ("above" if val > hi else "within"),
                                      **{f"sub_{s}": sub[s, j] for s in range(N_SUB)}})
    lev = pd.concat(lev_all, ignore_index=True)
    dif = pd.concat(dif_all, ignore_index=True)
    band = pd.DataFrame(band_rows)

    dif["holm_family"] = False
    dif["p_holm"] = np.nan
    for m in MODELS:
        fam = (dif.cohort == "test") & (dif.model == m) & (dif.metric == "top10") & dif.b.str.startswith("combined")
        dif.loc[fam, "holm_family"] = True
        dif.loc[fam, "p_holm"] = H.holm(dif.loc[fam, "p"].to_numpy())

    RES.mkdir(exist_ok=True)
    lev.to_csv(RES / "levels.csv", index=False)
    dif.to_csv(RES / "differences.csv", index=False)
    band.to_csv(RES / "subsample_band.csv", index=False)

    show = band[["cohort", "model", "T", "metric", "restricted", "sub_mean", "sub_lo", "sub_hi", "delta_vs_sub_mean",
                 "position"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    d = dif[(dif.metric == "top10")][["cohort", "model", "T", "a", "b", "diff", "lo", "hi", "p", "p_holm"]]
    print(d.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
