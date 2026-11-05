#!/usr/bin/env python3
"""Feasibility counts for within-disease drug comparison: cohort size, molecular precedent, subgroups.

    uv run python analysis/within_disease_feasibility/run.py

Read-only, no training. Inputs: data/datasets/ours_di.parquet (the 14,134 modeling rows; "test" is its 2,637
temporal-test rows), data/features/fingerprints.parquet, data/candidate_detail.parquet (sensitivity only).
Primary units: disease = example_id suffix (repo convention); drug = canonical SMILES (molecule), since 426 molecules
sit under more than one drug key and a comparison between them would compare a drug to itself.
Outputs: cohort.csv, cv_folds.csv, top_diseases.csv, precedent.csv, subgroups.csv, disease_subgroups.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import subgroups as sg  # noqa: E402

REPO = HERE.parents[1]
MATURITY_CUT_YEAR = 2021  # repro/src/config.py
N_FOLDS, N_REPEATS = 5, 10
SIM_CUTS = (0.2, 0.3, 0.4, 0.5, 0.7)


def load() -> pd.DataFrame:
    d = pd.read_parquet(REPO / "data/datasets/ours_di.parquet")
    d["drug_key"] = d["example_id"].str.split("__").str[0]
    d["dis"] = d["example_id"].str.split("__", n=1).str[1]
    d["mol"] = d["smiles_canonical"]
    d["start"] = pd.to_datetime(d["earliest_start_date"])
    d["end"] = pd.to_datetime(d["latest_completion_date"], errors="coerce")
    d["icdset"] = d["icd_codes"].map(lambda v: "|".join(sorted(v)))
    return d


def units(df: pd.DataFrame, drug: str, dis: str) -> tuple[pd.DataFrame, int]:
    """One row per (drug, disease); approved if any row is. Also returns how many units had conflicting labels."""
    g = df.groupby([drug, dis], sort=False)["label"]
    u = g.agg(a="max", b="min").reset_index()
    return u.rename(columns={drug: "drug", dis: "dis", "a": "label"}).drop(columns="b"), int((g.nunique() > 1).sum())


def cohort(u: pd.DataFrame) -> dict:
    """Disease eligible = >=1 approved and >=1 failed distinct drug. Comparisons = sum over diseases of approved x failed."""
    c = u.groupby("dis")["label"].agg(a="sum", n="size")
    c["f"] = c["n"] - c["a"]
    e = c[(c.a > 0) & (c.f > 0)].copy()
    e["comps"] = e.a * e.f
    s = e.comps.sort_values(ascending=False)
    keep = u[u.dis.isin(e.index)]
    return dict(diseases=len(c), eligible_diseases=len(e), comparisons=int(s.sum()), units_in_eligible=int(e.n.sum()),
                approved_units=int(e.a.sum()), failed_units=int(e.f.sum()), drugs_in_eligible=keep.drug.nunique(),
                diseases_2by2=int(((e.a >= 2) & (e.f >= 2)).sum()), diseases_ge10_comps=int((e.comps >= 10).sum()),
                top1_share=float(s.iloc[0] / s.sum()) if len(s) else np.nan, top10_share=float(s.iloc[:10].sum() / s.sum()) if len(s) else np.nan,
                perdisease_independent=int(np.minimum(e.a, e.f).sum()))


def global_matching(u: pd.DataFrame) -> int:
    """Largest set of comparisons in which no drug appears twice, across all diseases."""
    G = nx.Graph()
    for _, g in u.groupby("dis"):
        pos, neg = g.drug[g.label == 1].to_numpy(), g.drug[g.label == 0].to_numpy()
        G.add_edges_from((p, n) for p in pos for n in neg if p != n)
    return len(nx.max_weight_matching(G, maxcardinality=True))


def q1(d: pd.DataFrame, ext: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, cv = [], []

    def add(scope, disease_def, unit, view, u, conflicts=None, match=False, **kw):
        rows.append(dict(scope=scope, disease_def=disease_def, unit=unit, view=view, conflicting_units=conflicts, **cohort(u),
                         global_independent=global_matching(u) if match else None, **kw))

    keep_spec = d.dis.map(sg.is_specific)
    defs = {"key": (d, "dis"), "specific": (d[keep_spec], "dis"), "icdset": (d, "icdset")}
    for dname, (frame, dcol) in defs.items():
        # Seen = in ANY training row, even when this disease definition drops that row.
        seen_mol = set(d.loc[d.split == "train", "mol"])
        seen_key = set(d.loc[d.split == "train", "drug_key"])
        for unit, ucol, seen in [("molecule", "mol", seen_mol), ("drug_key", "drug_key", seen_key)]:
            ua, ca = units(frame, ucol, dcol)
            add("full", dname, unit, "all", ua, ca, match=(dname == "key" and unit == "molecule"))
            add("train", dname, unit, "all", units(frame[frame.split == "train"], ucol, dcol)[0])
            t = frame[frame.split == "test"]
            ut, ct = units(t, ucol, dcol)
            add("test", dname, unit, "all", ut, ct, match=(dname == "key" and unit == "molecule"))
            un = ut[~ut.drug.isin(seen)]
            add("test", dname, unit, "drug_disjoint_both_unseen", un, match=(dname == "key" and unit == "molecule"))
            sn = ut[ut.drug.isin(seen)]
            rows.append(dict(scope="test", disease_def=dname, unit=unit, view="at_least_one_unseen",
                             comparisons=cohort(ut)["comparisons"] - cohort(sn)["comparisons"]))
            mt = t[t.start.dt.year <= MATURITY_CUT_YEAR]
            add("test_mature", dname, unit, "all", units(mt, ucol, dcol)[0])
            add("test_mature", dname, unit, "drug_disjoint_both_unseen", units(mt[~mt[ucol].isin(seen)], ucol, dcol)[0])
            if dname in ("key", "specific"):
                _cv(ua, dname, unit, cv)

    # Labeled candidates dropped from ours_di only for lacking an ICD code. Not scoreable by the current model,
    # but a within-disease comparison does not need ICD codes.
    ux, cx = units(ext, "mol", "dis")
    add("all_labeled_candidates", "key", "molecule", "all", ux, cx)
    t = ext[ext.start.dt.year > 2019]
    seen = set(ext.loc[ext.start.dt.year <= 2019, "mol"])
    ut = units(t, "mol", "dis")[0]
    add("all_labeled_candidates_test", "key", "molecule", "all", ut)
    add("all_labeled_candidates_test", "key", "molecule", "drug_disjoint_both_unseen", ut[~ut.drug.isin(seen)])

    fr = pd.DataFrame(cv)
    agg = fr.groupby(["disease_def", "unit", "repeat"]).agg(comparisons=("comparisons", "sum"), mean_eligible_per_fold=("eligible_diseases", "mean"),
                                             mean_comps_per_fold=("comparisons", "mean"), min_comps_fold=("comparisons", "min"),
                                             max_comps_fold=("comparisons", "max")).reset_index()
    for (dname, unit), g in agg.groupby(["disease_def", "unit"]):
        frame = defs[dname][0]
        total = cohort(units(frame, "mol" if unit == "molecule" else "drug_key", "dis")[0])["comparisons"]
        rows.append(dict(scope="full", disease_def=dname, unit=unit, view=f"grouped_{N_FOLDS}fold_both_in_same_heldout_fold",
                         comparisons=float(g.comparisons.mean()), comparisons_min=int(g.comparisons.min()), comparisons_max=int(g.comparisons.max()),
                         eligible_diseases=float(g.mean_eligible_per_fold.mean()), share_of_full=float(g.comparisons.mean() / total)))

    # Reference
    uk = units(d[d.split == "test"], "mol", "dis")[0]
    c = uk.groupby("dis")["label"].agg(a="sum", n="size")
    c["f"] = c.n - c.a
    c = c[(c.a > 0) & (c.f > 0)].assign(comps=lambda x: x.a * x.f).sort_values("comps", ascending=False)
    top = c.reset_index().assign(specific=lambda x: x.dis.map(sg.is_specific))
    return pd.DataFrame(rows), agg, top


def _cv(u: pd.DataFrame, dname: str, unit: str, out: list) -> None:
    per = u.groupby("drug")["label"].agg(lambda s: int(s.nunique() > 1))
    y = u.drug.map(per).to_numpy()
    for rep in range(N_REPEATS):
        sgkf = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=rep)
        for f, (_, te) in enumerate(sgkf.split(u, y, groups=u.drug)):
            s = cohort(u.iloc[te])
            out.append(dict(disease_def=dname, unit=unit, repeat=rep, fold=f, comparisons=s["comparisons"], eligible_diseases=s["eligible_diseases"]))


def tanimoto(ext_fp: pd.DataFrame):
    mols = ext_fp.drop_duplicates("mol").reset_index(drop=True)
    X = np.stack(mols.ecfp4.to_numpy()).astype(np.float32)
    inter = X @ X.T
    n = X.sum(1)
    T = inter / (n[:, None] + n[None, :] - inter)
    return {m: i for i, m in enumerate(mols.mol)}, T


def precedent_table(d: pd.DataFrame, pool: pd.DataFrame, disease_col: str, idx: dict, T: np.ndarray) -> pd.DataFrame:
    """Per target row: nearest earlier different molecule in the same disease, by precedent tier."""
    groups = {k: g for k, g in pool.groupby(disease_col)}
    out = []
    for r in d.itertuples():
        g = groups.get(getattr(r, disease_col))
        rec = dict(example_id=r.example_id)
        if g is None:
            out.append(rec)
            continue
        i = idx[r.mol]
        mask = (g.start.to_numpy() < np.datetime64(r.start)) & (g.mol.to_numpy() != r.mol)
        if mask.any():
            sims = T[i, g.imol.to_numpy()]
            lab = g.label.to_numpy()
            tr = g.is_train.to_numpy()
            done = g.end.to_numpy() < np.datetime64(r.start)
            def best(m):
                m = mask & m
                return float(sims[m].max()) if m.any() else np.nan
            everyone = np.ones(len(g), bool)
            rec.update(any=best(everyone), train=best(tr), completed=best(done), approved=best(lab == 1), failed=best(lab == 0),
                       approved_completed=best((lab == 1) & done), failed_completed=best((lab == 0) & done),
                       nonidentical=best(sims < 1.0), train_approved=best(tr & (lab == 1)))
        out.append(rec)
    res = pd.DataFrame(out).set_index("example_id")
    return res.reindex(columns=["any", "train", "completed", "approved", "failed", "approved_completed", "failed_completed", "nonidentical", "train_approved"])


def summarize_precedent(p: pd.DataFrame, pops: dict, pool_name: str, dname: str) -> list[dict]:
    rows = []
    for pop, ids in pops.items():
        s = p.loc[ids]
        rec = dict(pool=pool_name, disease_def=dname, population=pop, n=len(s))
        for tier in s.columns:
            rec[f"pct_{tier}"] = 100 * s[tier].notna().mean()
        rec["pct_both_approved_failed"] = 100 * (s.approved.notna() & s.failed.notna()).mean()
        rec["median_max_sim"] = round(float(s["any"].median()), 3)
        for c in SIM_CUTS:
            rec[f"pct_sim_ge_{c}"] = 100 * (s["any"] >= c).mean()
            rec[f"pct_nonidentical_sim_ge_{c}"] = 100 * (s["nonidentical"] >= c).mean()
        rows.append(rec)
    return rows


def q2(d: pd.DataFrame, cand: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fp = pd.read_parquet(REPO / "data/features/fingerprints.parquet")
    cand = cand.merge(fp[["candidate_id", "ecfp4"]], on="candidate_id", how="inner").dropna(subset=["mol"])
    idx, T = tanimoto(cand[["mol", "ecfp4"]])
    dd = d.copy()
    for f in (dd, cand):
        f["imol"] = f.mol.map(idx)
    dd["is_train"] = dd.split == "train"
    cand["is_train"] = cand.start.dt.year <= 2019

    # Populations
    test = dd[dd.split == "test"]
    ut = units(test, "mol", "dis")[0].groupby("dis")["label"].agg(lambda s: s.nunique() > 1)
    train_mol = set(dd.loc[dd.is_train, "mol"])
    mixed = test.groupby("mol")["label"].transform(lambda s: s.nunique() > 1)
    pops = {"test_all": test.example_id, "test_approved": test.example_id[test.label == 1], "test_failed": test.example_id[test.label == 0],
            "test_unseen_molecule": test.example_id[~test.mol.isin(train_mol)], "test_within_disease_eligible": test.example_id[test.dis.map(ut)],
            "test_within_drug_eligible": test.example_id[mixed], "full_all": dd.example_id, "train_all": dd.example_id[dd.is_train]}
    rows, cover = [], None
    dd["dis_spec"] = dd.dis.where(dd.dis.map(sg.is_specific))
    for dname, dcol in [("key", "dis"), ("specific", "dis_spec"), ("icdset", "icdset")]:
        target = dd if dcol != "dis_spec" else dd
        p = precedent_table(target.assign(**{dcol: target[dcol].fillna("__none__")}) if dcol == "dis_spec" else target,
                            dd.dropna(subset=[dcol]), dcol, idx, T)
        if dname == "key":
            cover = p
        if dname == "specific":
            # Denominator here is rows with a specific key; a generic-key row cannot have a same-disease precedent.
            spec_pops = {k: v[v.isin(dd.example_id[dd.dis_spec.notna()])] for k, v in pops.items()}
            rows += summarize_precedent(p, spec_pops, "modeling", "specific_denominator_specific")
        rows += summarize_precedent(p, pops, "modeling", dname)
    # Extended pool: every candidate with a fingerprint and a registered start, incl. Ongoing and ICD-less programs.
    cand["dis"] = cand.candidate_id.str.split("__", n=1).str[1]
    cand["label"] = (cand.outcome == "Approved").astype(int).where(cand.outcome.ne("Ongoing"), -1)
    cand["is_train"] = cand.start.dt.year <= 2019
    p = precedent_table(dd, cand, "dis", idx, T)
    rows += summarize_precedent(p, pops, "all_candidates", "key")
    return pd.DataFrame(rows), cover


def q3_extended(ext: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    """Subgroup counts over every labeled candidate, including those dropped from ours_di for lacking an ICD code."""
    m = sg.build(ext)
    e = ext.merge(m[["dis"] + groups], on="dis", how="left")
    rows = []
    for g in groups:
        s = e[e[g]]
        for scope, f in [("all_labeled_test", s[s.start.dt.year > 2019]), ("all_labeled_full", s)]:
            c = cohort(units(f, "mol", "dis")[0])
            rows.append(dict(subgroup=g, scope=scope, rows=len(f), approved=int(f.label.sum()), failed=int((1 - f.label).sum()), molecules=f.mol.nunique(),
                             diseases=f.dis.nunique(), wd_eligible_diseases=c["eligible_diseases"], wd_comparisons=c["comparisons"]))
    return pd.DataFrame(rows)


def q3(d: pd.DataFrame, m: pd.DataFrame, cover: pd.DataFrame) -> pd.DataFrame:
    d = d.merge(m.drop(columns=["rows", "own_trees", "specific"]), on="dis", how="left")
    d["antibacterial_drug"] = (d.opentargets_moa.map(lambda v: " ".join(v) if v is not None else "") + " " +
                               d.target_names.map(lambda v: " ".join(v) if v is not None else "") + " " + d.drug_name).str.lower().pipe(
                                   lambda t: t.str.contains(sg.ANTIBACTERIAL_DRUG_RE) & ~t.str.contains(sg.NOT_ANTIBACTERIAL_DRUG_RE))
    d["ot_targets"] = d.opentargets_targets.map(lambda v: v is not None and len(v) > 0)
    admet = [c for c in d.columns if c.startswith("admet_")]
    d["admet_ok"] = d[admet].notna().all(axis=1)
    d["prec_any"] = d.example_id.map(cover["any"])
    d["prec_train"] = d.example_id.map(cover["train"])
    train_mol = set(d.loc[d.split == "train", "mol"])
    d["unseen"] = ~d.mol.isin(train_mol)

    d["antibacterial_broad_abdrug"] = d.antibacterial_broad & d.antibacterial_drug
    groups = ["cns", "solid_onc", "heme_onc", "onc_unspecified", "rare_curated", "rare_nononc", "rare_orphanet_raw", "antibacterial_strict", "antibacterial_broad",
              "antibacterial_broad_abdrug"]
    rows = []
    for g in groups:
        for scope, frame in [("test", d[d.split == "test"]), ("full", d)]:
            s = frame[frame[g]]
            u = units(s, "mol", "dis")[0]
            c = cohort(u)
            md = u.groupby("drug")["label"].agg(a="sum", n="size")
            md = md[(md.a > 0) & (md.a < md.n)]
            rec = dict(subgroup=g, scope=scope, rows=len(s), approved=int(s.label.sum()), failed=int((1 - s.label).sum()), molecules=s.mol.nunique(), diseases=s.dis.nunique(),
                       wd_eligible_diseases=c["eligible_diseases"], wd_comparisons=c["comparisons"],
                       wd_comparisons_specific=cohort(u[u.dis.map(sg.is_specific)])["comparisons"], wd_units=c["units_in_eligible"], wd_drugs=c["drugs_in_eligible"],
                       wd_diseases_2by2=c["diseases_2by2"], wd_top1_share=c["top1_share"], withindrug_drugs=len(md), withindrug_comparisons=int((md.a * (md.n - md.a)).sum()))
            if scope == "test":
                un = u[~u.drug.isin(train_mol)]
                rec.update(wd_comparisons_both_unseen=cohort(un)["comparisons"], unseen_rows=int(s.unseen.sum()))
            for col, name in [("admet_ok", "pct_admet"), ("has_target_data", "pct_target_any"), ("ot_targets", "pct_ot_target"), ("reactome_has_data", "pct_reactome"),
                              ("has_loeuf_data", "pct_loeuf"), ("has_genetic_support", "pct_genetic_support"), ("antibacterial_drug", "pct_antibacterial_drug")]:
                rec[name] = 100 * s[col].astype(bool).mean() if len(s) else np.nan
            rec["pct_bbb_pred_ge_0.5"] = 100 * (s.admet_BBB_Martins >= 0.5).mean() if len(s) else np.nan
            rec["pct_precedent"] = 100 * s.prec_any.notna().mean() if len(s) else np.nan
            rec["pct_precedent_sim_ge_0.3"] = 100 * (s.prec_any >= 0.3).mean() if len(s) else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    d = load()
    # Validate against the repo's published bases before reporting anything.
    t = d[d.split == "test"]
    g = t.groupby("drug_key")["label"].agg(a="sum", n="size")
    g = g[(g.a > 0) & (g.a < g.n)]
    assert (len(d), len(t), len(g), int((g.a * (g.n - g.a)).sum())) == (14134, 2637, 212, 1721), "within-drug reference basis changed"
    print(f"validated: {len(g)} mixed test drugs / {int((g.a * (g.n - g.a)).sum())} within-drug comparisons (analysis/README basis)")

    cols = ["candidate_id", "outcome", "earliest_start_date", "latest_completion_date", "smiles_canonical", "mesh_condition_tree_numbers"]
    c = pd.read_parquet(REPO / "data/candidate_detail.parquet", columns=cols)
    c["mol"], c["start"] = c.smiles_canonical, pd.to_datetime(c.earliest_start_date)
    c["end"] = pd.to_datetime(c.latest_completion_date, errors="coerce")
    ext = c[c.outcome.ne("Ongoing") & c.mol.notna()].copy()
    ext["dis"] = ext.candidate_id.str.split("__", n=1).str[1]
    ext["label"] = (ext.outcome == "Approved").astype(int)

    m = sg.build(d)
    m.to_csv(HERE / "disease_subgroups.csv", index=False)
    ch, cv, top = q1(d, ext)
    ch.to_csv(HERE / "cohort.csv", index=False)
    cv.to_csv(HERE / "cv_folds.csv", index=False)
    top.to_csv(HERE / "top_diseases.csv", index=False)
    prec, cover = q2(d, c.copy())
    prec.to_csv(HERE / "precedent.csv", index=False)
    groups = ["cns", "solid_onc", "heme_onc", "onc_unspecified", "rare_curated", "rare_nononc", "rare_orphanet_raw", "antibacterial_strict", "antibacterial_broad"]
    pd.concat([q3(d, m, cover), q3_extended(ext, groups)]).to_csv(HERE / "subgroups.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
