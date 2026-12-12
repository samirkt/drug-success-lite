#!/usr/bin/env python3
"""Re-bootstrap every supplementary statistic at B = 1,000 (seed 0) on saved scores. Nothing is refit or re-predicted.

    PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/supplementary/extract/bootstrap_b1000.py [OUT_DIR]

The draws are those of the primary analysis (fig3 run_selection.py, baseline_incremental_value/core.py):
numpy default_rng(0), counts = bincount(integers(0, n_drugs, n_drugs)), drugs coded in row order. Every table below
keeps the row order of validation/e2/predictions/scores_test.parquet (the order validation/e2/run.py:gate proves
reproduces Fig 3 exactly at B = 1,000), so within a cohort every method and every analysis sees the same resamples.

Blocks (internal outputs in OUT_DIR/_work/b1000/, read by build.py):
- e2_*        test and mature cohorts, the Fig 3 methods + the learned comparators (validation/e2 definitions);
- abl_*       test cohort, the 11 released feature-ablation models + HINT and ChemAP (runs_repro predictions);
- brier_*     mature cohort, Brier / slope / ECE / mean prediction of the saved E2 probabilities and raw scores;
- e1_*        test cohort, restricted-training models vs the refit combined rate (validation/e1 definitions);
- e3_*        resolved and expanded 2020-21 cohorts (validation/e3 saved scores);
- e4_*        the 10 subgroups (validation/e4 definitions, saved program strata).
Holm families are those of the original experiments, recomputed on these p-values.
"""
from __future__ import annotations

import importlib.util
import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "validation"))
import harness as H  # noqa: E402

B, SEED = 1000, 0
E2P = REPO / "validation" / "e2" / "predictions" / "scores_test.parquet"
E2_METHODS = ["full", "md", "combined", "drug_rate", "disease", "logreg", "molecule", "disease_xgb"]
ABLATIONS = {  # run dir -> label
    "abl_mdtpa": "full", "abl_md": "molecule_disease", "abl_mdt": "molecule_disease_target",
    "abl_mdtp": "molecule_disease_target_pathway", "abl_mda": "molecule_disease_admet",
    "abl_mdp": "molecule_disease_pathway", "abl_molecule": "molecule", "abl_admet": "admet",
    "abl_disease": "disease", "abl_pathway": "pathway", "abl_target": "target",
    "hint_di_2019": "HINT (adapted)", "chemap_di_2019": "ChemAP (transfer)",
}


def train_rate() -> float:
    """Constant-probability reference of analysis/brier_comparison: training-period approval rate."""
    d = REPO / "repro" / "data"
    y = pd.concat([pd.read_parquet(d / f"{s}.parquet", columns=["label"]) for s in ("train", "validation")])
    return float(y["label"].astype(int).mean())


def module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ranking(u: pd.DataFrame, methods, ref=None, pairs=(), include_random=True):
    return H.ranking(u.reset_index(drop=True), list(methods), ref, pairs=list(pairs), B=B, seed=SEED,
                     include_random=include_random)


def e2_tables():
    t = pd.read_parquet(E2P)
    cohorts = {"test": t, "mature": t[t["start_year"].between(2020, 2021)]}
    pairs = [("full", m) for m in E2_METHODS if m != "full"] + [("md", m) for m in E2_METHODS if m not in ("md", "full")]
    levs, difs = [], []
    for name, u in cohorts.items():
        _, lev, dif = ranking(u, E2_METHODS, None, pairs)
        levs.append(lev.assign(cohort=name)), difs.append(dif.assign(cohort=name))
    lev, dif = pd.concat(levs, ignore_index=True), pd.concat(difs, ignore_index=True)
    fam = (dif.cohort == "test") & (dif.a == "full") & (dif.metric == "top10")  # validation/e2/run.py family
    assert fam.sum() == 7
    dif["holm_family"] = fam
    dif["p_holm"] = np.nan
    dif.loc[fam, "p_holm"] = H.holm(dif.loc[fam, "p"].to_numpy())
    return t, lev, dif


def abl_tables(t: pd.DataFrame):
    u = t[["candidate_id", "label", "drug"]].copy()
    for run, label in ABLATIONS.items():
        p = pd.read_parquet(REPO / "runs_repro" / run / "predictions.parquet")
        # positional alignment with the canonical order: same labels and same indication text per row
        assert len(p) == len(u) and (p["label"].to_numpy() == u["label"].to_numpy()).all(), run
        assert (p["example_id"].str.split("__", n=1).str[1].to_numpy()
                == u["candidate_id"].str.split("__", n=1).str[1].to_numpy()).all(), run
        u[label] = p["y_proba"].to_numpy()
    assert np.array_equal(u["full"], t["full"]) and np.array_equal(u["molecule_disease"], t["md"])
    _, lev, _ = ranking(u, list(ABLATIONS.values()), include_random=False)
    return lev[lev.metric.isin(["auroc", "pr_auc"])].assign(cohort="test")


def brier_tables(t: pd.DataFrame):
    m = t[t["start_year"].between(2020, 2021)].reset_index(drop=True).copy()
    cols = {"full": "full_prob", "md": "md_prob", "drug_rate": "drug_rate_prob", "disease": "disease_prob",
            "combined": "combined_prob", "full_raw": "full", "md_raw": "md"}
    u = m[["candidate_id", "label", "drug"]].copy()
    for k, c in cols.items():
        u[k] = m[c].to_numpy()
    u["constant"] = train_rate()
    names = list(cols) + ["constant"]
    lev, _ = H.calibration(u, [n for n in names if n != "constant"], None, B=B, seed=SEED)
    # Brier for every column (incl. constant) and paired Brier differences, on the same draws
    y = u["label"].to_numpy(float)
    codes, nd, gen = H.draws(u, B, SEED)
    sq = np.column_stack([(u[n].to_numpy(float) - y) ** 2 for n in names])
    S = np.column_stack([np.bincount(codes, sq[:, j], nd) for j in range(len(names))])
    n_d = np.bincount(codes, minlength=nd).astype(float)
    pt = sq.mean(axis=0)
    bt = np.stack([(c @ S) / (c @ n_d) for c in gen])
    lo, hi = np.percentile(bt, H.Q, axis=0)
    brier = pd.DataFrame({"method": names, "brier": pt, "lo": lo, "hi": hi,
                          "mean_pred": [u[n].mean() for n in names]})
    chk = lev[lev.metric == "brier"].set_index("method")["estimate"]
    assert np.allclose(brier.set_index("method").loc[chk.index, "brier"], chk, atol=1e-12, rtol=0)
    idx = {n: j for j, n in enumerate(names)}
    rows = []
    for a, b, fam in ([(m_, b_, True) for m_ in ("full", "md") for b_ in ("drug_rate", "disease", "combined")]
                      + [("full", "full_raw", False), ("md", "md_raw", False), ("full", "md", False),
                         ("full", "constant", False), ("md", "constant", False)]):
        d = bt[:, idx[a]] - bt[:, idx[b]]
        dlo, dhi = np.percentile(d, H.Q)
        rows.append({"model": a, "baseline": b, "model_brier": pt[idx[a]], "baseline_brier": pt[idx[b]],
                     "diff": pt[idx[a]] - pt[idx[b]], "lo": dlo, "hi": dhi,
                     "skill_pct": 100 * (1 - pt[idx[a]] / pt[idx[b]]), "p": H.p_two_sided(d), "holm_family": fam})
    comp = pd.DataFrame(rows)
    comp["p_holm"] = np.nan
    comp.loc[comp.holm_family, "p_holm"] = H.holm(comp.loc[comp.holm_family, "p"].to_numpy())
    meta = {"n_programs": len(u), "n_drugs": nd, "n_approved": int(y.sum()), "observed_rate": float(y.mean()),
            "B": B, "cohort": "mature"}
    return brier.assign(**meta), comp.assign(**meta), lev.assign(cohort="mature")


def e1_tables():
    e1 = module("e1run", REPO / "validation" / "e1" / "run.py")
    t = e1.load()  # E2 order; refit combined_R_T = historical rates from R_T's training labels (no model)
    assert (t["candidate_id"].to_numpy() == pd.read_parquet(E2P, columns=["candidate_id"])["candidate_id"]).all()
    levs, difs = [], []
    for T in e1.TS:
        for m in e1.MODELS:
            r, fd, cb = f"{m}_R{T}", f"{m}_fulldata", f"combined_R{T}"
            _, lev, dif = ranking(t, [r, fd, cb], None, [(r, fd), (r, cb)], include_random=False)
            tag = dict(cohort="test", T=T, model=m)
            levs.append(lev.assign(**tag)), difs.append(dif.assign(**tag))
    lev, dif = pd.concat(levs, ignore_index=True), pd.concat(difs, ignore_index=True)
    dif["holm_family"] = False
    dif["p_holm"] = np.nan
    for m in e1.MODELS:  # validation/e1/run.py family: per model, R_T - combined_R_T, top 10%, test, across T
        fam = (dif.model == m) & (dif.metric == "top10") & dif.b.str.startswith("combined")
        dif.loc[fam, "holm_family"] = True
        dif.loc[fam, "p_holm"] = H.holm(dif.loc[fam, "p"].to_numpy())
    return lev, dif


def e3_tables():
    e3 = module("e3run", REPO / "validation" / "e3" / "run.py")
    t = pd.read_parquet(REPO / "validation" / "e3" / "predictions" / "scores_test_with_ongoing.parquet")
    mat = t[t.start_year.between(2020, 2021)]
    cohorts = {"resolved": mat[mat.resolved], "expanded": mat}
    e2m = pd.read_parquet(E2P).query("start_year >= 2020 and start_year <= 2021")
    assert (cohorts["resolved"]["candidate_id"].to_numpy() == e2m["candidate_id"].to_numpy()).all()
    levs, difs, desc = [], [], []
    for name, u in cohorts.items():
        _, lev, dif = ranking(u, e3.METHODS, e3.REF, [("full", "md")])
        levs.append(lev.assign(cohort=name)), difs.append(dif.assign(cohort=name))
        desc.append({"cohort": name, "n": len(u), "n_drugs": u.drug.nunique(), "n_approved": int(u.label.sum()),
                     "prevalence": u.label.mean(), "n_unresolved": int((~u.resolved).sum())})
    lev, dif = pd.concat(levs, ignore_index=True), pd.concat(difs, ignore_index=True)
    dif["holm_family"] = ((dif.cohort == "expanded") & (dif.metric == "top10") & (dif.a == "full")
                          & dif.b.isin(["combined", "md"]))  # validation/e3/run.py family
    dif["p_holm"] = np.nan
    dif.loc[dif.holm_family, "p_holm"] = H.holm(dif.loc[dif.holm_family, "p"].to_numpy())
    return lev, dif, pd.DataFrame(desc)


def e4_tables(t: pd.DataFrame):
    e4 = module("e4run", REPO / "validation" / "e4" / "run.py")
    ps = pd.read_csv(REPO / "validation" / "e4" / "results" / "program_strata.csv")
    assert (ps["candidate_id"].to_numpy() == t["candidate_id"].to_numpy()).all()
    u = t.copy()
    for c in ("seen_molecule", "seen_drug", "initial_phase"):
        u[c] = ps[c].to_numpy()
    u["seen_molecule"] = u["seen_molecule"].astype(bool)
    u["seen_drug"] = u["seen_drug"].astype(bool)
    levs, difs, desc = [], [], []
    for key, (dim, lvl, mask) in e4.subgroups(u).items():
        s = u[mask].reset_index(drop=True)
        _, lev, dif = ranking(s, e4.METHODS, e4.REF)
        tag = dict(subgroup=key, dimension=dim, level=lvl)
        levs.append(lev.assign(**tag)), difs.append(dif.assign(**tag))
        desc.append({**tag, "n": len(s), "n_drugs": s.drug.nunique(), "n_approved": int(s.label.sum()),
                     "prevalence": s.label.mean()})
    lev, dif = pd.concat(levs, ignore_index=True), pd.concat(difs, ignore_index=True)
    dif["holm_family"] = ((dif.a == "full") & (dif.b == e4.REF) & (dif.metric == "top10")
                          & (dif.dimension != "Exploratory"))  # validation/e4/run.py family
    dif["p_holm"] = np.nan
    dif.loc[dif.holm_family, "p_holm"] = H.holm(dif.loc[dif.holm_family, "p"].to_numpy())
    return lev, dif, pd.DataFrame(desc)


def main(out: Path) -> None:
    w = out / "_work" / "b1000"
    w.mkdir(parents=True, exist_ok=True)
    t, lev, dif = e2_tables()
    lev.to_csv(w / "e2_levels.csv", index=False), dif.to_csv(w / "e2_differences.csv", index=False)
    print("e2 done")
    abl_tables(t).to_csv(w / "abl_levels.csv", index=False)
    print("ablations done")
    br, comp, cal = brier_tables(t)
    br.to_csv(w / "brier_levels.csv", index=False), comp.to_csv(w / "brier_comparisons.csv", index=False)
    cal.to_csv(w / "calibration_levels.csv", index=False)
    print("brier done")
    lev, dif = e1_tables()
    lev.to_csv(w / "e1_levels.csv", index=False), dif.to_csv(w / "e1_differences.csv", index=False)
    print("e1 done")
    lev, dif, desc = e3_tables()
    lev.to_csv(w / "e3_levels.csv", index=False), dif.to_csv(w / "e3_differences.csv", index=False)
    desc.to_csv(w / "e3_cohorts.csv", index=False)
    print("e3 done")
    lev, dif, desc = e4_tables(t)
    lev.to_csv(w / "e4_levels.csv", index=False), dif.to_csv(w / "e4_differences.csv", index=False)
    desc.to_csv(w / "e4_subgroups.csv", index=False)
    print("e4 done")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
