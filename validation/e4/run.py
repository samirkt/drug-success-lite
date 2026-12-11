#!/usr/bin/env python3
"""E4: generalization by seen/unseen drug and initial trial phase (PROTOCOL 2, E4; plans/E4_generalization.md).

Frozen test scores (e2/predictions/scores_test.parquet); no training.
  1. Subgroups: seen/unseen molecule (molecule_fp in train+validation; primary), seen/unseen drug ID, initial phase
     (trial_phase of the earliest-starting linked trial; ties -> lowest phase; Other = N/A/Unknown only).
     Protocol merge rule (< 100 programs or < 10 approvals -> merge into the lower phase) applied in code.
  2. Within each subgroup (re-ranked within it): harness.ranking, all methods, ref = combined, B = 2,000, seed 0.
     Holm family: full - combined, top 10%, across all subgroups.
  3. Composition of the global top 10% (full, md, combined) vs the whole test set.
  4. Exploratory: difference-in-differences (full - combined | unseen) - (full - combined | seen), for molecule and
     drug-ID definitions, top 10% and AUROC, one shared drug-cluster bootstrap over the whole test set.
     Also exploratory (added after seeing the molecule vs drug-ID contrast, not in Holm): the subgroup of programs
     with a new drug ID but a molecule already in training.

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/e4/run.py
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
RES = HERE / "results"
METHODS = ["full", "md", "combined", "drug_rate", "disease", "logreg", "molecule", "disease_xgb"]
REF = "combined"
TRIALS = REPO.parent / "drug-success-report" / "outputs" / "trial_detail.parquet"
PHASE = {"Phase 1": 1, "Phase 2": 2, "Phase 3": 3, "Phase 4": 4}


def initial_phase(trial_ids, td: pd.DataFrame) -> str:
    ids = list(dict.fromkeys(trial_ids))
    s = td["start"].reindex(ids)
    first = s.index[s == s.min()] if s.notna().any() else pd.Index(ids)
    v = [PHASE[p] for p in td["trial_phase"].reindex(first) if p in PHASE]
    return f"Phase {min(v)}" if v else "Other"


def load() -> pd.DataFrame:
    t = pd.read_parquet(REPO / "validation" / "e2" / "predictions" / "scores_test.parquet",
                        columns=["candidate_id", "label", "drug", "start_year", *METHODS])
    d = REPO / "repro" / "data"
    pool = pd.concat([pd.read_parquet(d / f"{s}.parquet", columns=["candidate_id", "molecule_fp"])
                      for s in ("train", "validation")], ignore_index=True)
    te = pd.read_parquet(d / "test.parquet", columns=["candidate_id", "molecule_fp", "trial_ids"])
    assert (te["candidate_id"].to_numpy() == t["candidate_id"].to_numpy()).all()
    t["seen_molecule"] = te["molecule_fp"].isin(set(pool["molecule_fp"])).to_numpy()
    t["seen_drug"] = t["drug"].isin(set(pool["candidate_id"].str.split("__").str[0])).to_numpy()
    td = pd.read_parquet(TRIALS, columns=["nct_id", "trial_phase", "trial_start_date"]).set_index("nct_id")
    td["start"] = pd.to_datetime(td["trial_start_date"], errors="coerce")
    assert te["trial_ids"].map(lambda x: all(i in td.index for i in x)).all()
    t["initial_phase"] = te["trial_ids"].map(lambda x: initial_phase(x, td)).to_numpy()
    # protocol merge rule (sparse level -> next lower phase); Other never merged
    for lvl in ("Phase 4", "Phase 3", "Phase 2"):
        u = t[t.initial_phase == lvl]
        if len(u) < 100 or u.label.sum() < 10:
            lower = f"Phase {int(lvl[-1]) - 1}"
            t.loc[t.initial_phase.isin([lvl]), "initial_phase"] = lower
            print(f"merged {lvl} into {lower}")
    return t


def subgroups(t: pd.DataFrame) -> dict[str, tuple[str, str, np.ndarray]]:
    g = {"seen_molecule": ("Molecule", "Seen", t.seen_molecule.to_numpy()),
         "unseen_molecule": ("Molecule", "Unseen", ~t.seen_molecule.to_numpy()),
         "seen_drug": ("Drug ID", "Seen", t.seen_drug.to_numpy()),
         "unseen_drug": ("Drug ID", "Unseen", ~t.seen_drug.to_numpy())}
    for lvl in sorted(t.initial_phase.unique(), key=lambda s: (s == "Other", s)):
        g[lvl.lower().replace(" ", "_")] = ("Initial phase", lvl, (t.initial_phase == lvl).to_numpy())
    # exploratory, not in the Holm family: new drug ID but a molecule already in training (duplicate molecules)
    g["new_id_known_molecule"] = ("Exploratory", "New drug ID, known molecule",
                                  (~t.seen_drug & t.seen_molecule).to_numpy())
    return g


def did(t: pd.DataFrame, flag: str, B: int = 2000, seed: int = 0) -> list[dict]:
    """(full - combined | unseen) - (full - combined | seen); shared drug-cluster bootstrap over all test rows."""
    t = t.reset_index(drop=True)
    y = t["label"].to_numpy(dtype=float)
    groups = {"unseen": ~t[flag].to_numpy(), "seen": t[flag].to_numpy()}
    pre = {(g, m): C.prep(y[mask], t.loc[mask, m].to_numpy(dtype=float)) for g, mask in groups.items()
           for m in ("full", "combined")}
    codes, nd, gen = H.draws(t, B, seed)

    def once(counts):
        w = counts[codes].astype(float)
        out = {}
        for g, mask in groups.items():
            wg = w[mask]
            for m in ("full", "combined"):
                order, ys, starts = pre[(g, m)]
                out[(g, m)] = (H.curve(ys, starts, wg[order])[9], C.metrics_weighted(ys, starts, wg[order])[0])
        return np.array([[(out[("unseen", "full")][j] - out[("unseen", "combined")][j])
                          - (out[("seen", "full")][j] - out[("seen", "combined")][j]) for j in (0, 1)]])[0]

    pt = once(np.ones(nd, dtype=int))
    bt = np.stack([once(c) for c in gen])
    lo, hi = np.percentile(bt, H.Q, axis=0)
    return [{"definition": flag, "metric": mt, "did": pt[j], "lo": lo[j], "hi": hi[j],
             "p": H.p_two_sided(bt[:, j])} for j, mt in enumerate(("top10", "auroc"))]


def composition(t: pd.DataFrame) -> pd.DataFrame:
    k = int(np.ceil(0.10 * len(t)))
    rows = []
    sets = {"Whole test set": t, **{f"Top 10%: {m}": t.nlargest(k, m) for m in ("full", "md", "combined")}}
    for name, u in sets.items():
        for dim, col in (("Molecule", "seen_molecule"), ("Drug ID", "seen_drug")):
            for v, lab in ((True, "Seen"), (False, "Unseen")):
                rows.append({"set": name, "dimension": dim, "level": lab, "n": int((u[col] == v).sum()),
                             "share": float((u[col] == v).mean())})
        for lvl in sorted(t.initial_phase.unique(), key=lambda s: (s == "Other", s)):
            rows.append({"set": name, "dimension": "Initial phase", "level": lvl,
                         "n": int((u.initial_phase == lvl).sum()), "share": float((u.initial_phase == lvl).mean())})
    return pd.DataFrame(rows)


def main() -> None:
    t = load()
    lev_all, dif_all, desc = [], [], []
    for key, (dim, lvl, mask) in subgroups(t).items():
        u = t[mask].reset_index(drop=True)
        _, lev, dif = H.ranking(u, METHODS, REF, B=2000, seed=0)
        tag = dict(subgroup=key, dimension=dim, level=lvl)
        lev_all.append(lev.assign(**tag)), dif_all.append(dif.assign(**tag))
        desc.append({**tag, "n": len(u), "n_drugs": u.drug.nunique(), "n_approved": int(u.label.sum()),
                     "prevalence": u.label.mean()})
    lev, dif = pd.concat(lev_all, ignore_index=True), pd.concat(dif_all, ignore_index=True)
    dif["holm_family"] = (dif.a == "full") & (dif.b == REF) & (dif.metric == "top10") & (dif.dimension != "Exploratory")
    dif["p_holm"] = np.nan
    dif.loc[dif.holm_family, "p_holm"] = H.holm(dif.loc[dif.holm_family, "p"].to_numpy())
    dd = pd.DataFrame(did(t, "seen_molecule") + did(t, "seen_drug"))
    comp = composition(t)

    RES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(desc).to_csv(RES / "subgroups.csv", index=False)
    lev.to_csv(RES / "levels.csv", index=False)
    dif.to_csv(RES / "differences.csv", index=False)
    dd.to_csv(RES / "did.csv", index=False)
    comp.to_csv(RES / "composition.csv", index=False)
    t[["candidate_id", "seen_molecule", "seen_drug", "initial_phase"]].to_csv(RES / "program_strata.csv", index=False)

    f = lambda x: f"{x:.4f}"  # noqa: E731
    print(pd.DataFrame(desc).to_string(index=False, float_format=f))
    print(lev[lev.metric.isin(["top10", "auroc"]) & lev.method.isin(["full", "md", "combined", "random"])]
          .pivot_table(index="subgroup", columns=["metric", "method"], values="estimate", sort=False)
          .to_string(float_format=f))
    print(dif[dif.a.isin(["full", "md"]) & dif.metric.isin(["top10", "auroc"])]
          [["subgroup", "a", "metric", "diff", "lo", "hi", "p", "p_holm"]].to_string(index=False, float_format=f))
    print(dd.to_string(index=False, float_format=f))
    print(comp.pivot_table(index=["dimension", "level"], columns="set", values="share", sort=False)
          .to_string(float_format=f))


if __name__ == "__main__":
    main()
