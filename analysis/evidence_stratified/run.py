#!/usr/bin/env python3
"""Does the ours-vs-masked-TxGNN gap in within-drug AUROC change with historical disease evidence?

Post-hoc and read-only over analysis/txgnn_comparison/: no model is retrained.

    uv run python analysis/evidence_stratified/run.py

Evidence of a row = distinct drugs with an `indication` edge in TxGNN's KG to any TxGNN node the row's
ICD set maps to, excluding edges from every evaluated drug (the strong-mask set). See README.md.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
sys.path.insert(0, str(ANALYSIS))
from common import N_BOOT, SEED, eligible, per_drug_stats  # noqa: E402

TXDIR = ANALYSIS / "txgnn_comparison"
KG = ANALYSIS.parent / "txgnn" / "data" / "kg_directed.csv"
N_BOOT_TEST = 10_000
LEVELS = ["low", "medium", "high"]
OURS, TX, PRIOR = "ours", "txgnn_strong", "prior"


def load_txgnn_module():
    """Import txgnn_comparison/run.py under another name (this file is also called run.py)."""
    spec = importlib.util.spec_from_file_location("txgnn_comparison_run", TXDIR / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def indication_edges(norm) -> pd.DataFrame:
    kg = pd.read_csv(KG, usecols=["x_type", "x_id", "relation", "y_type", "y_id"], dtype=str)
    e = kg[(kg.relation == "indication") & (kg.x_type == "drug") & (kg.y_type == "disease")]
    return pd.DataFrame({"drug": e.x_id.to_numpy(), "node": e.y_id.map(norm).to_numpy()}).drop_duplicates()


def add_evidence(df: pd.DataFrame, edges: pd.DataFrame, exclude: set, suffix: str) -> None:
    """Union across a row's nodes counts a drug once; the per-node mean is the sensitivity variant."""
    by_node = edges[~edges.drug.isin(exclude)].groupby("node").drug.apply(set).to_dict()
    union, mean = [], []
    for s in df.tx_nodes:
        sets = [by_node.get(n, set()) for n in s.split("|")]
        union.append(len(set().union(*sets)))
        mean.append(float(np.mean([len(x) for x in sets])))
    df[f"evidence{suffix}"] = union
    df[f"evidence_mean_node{suffix}"] = mean


def cut_rule(values: pd.Series) -> float:
    """Upper bound of Medium: the median of the positive counts. Uses the counts only, never outcomes."""
    return float(values[values > 0].median())


def assign_levels(values: pd.Series, med_hi: float) -> pd.Series:
    return pd.Series(np.select([values <= 0, values <= med_hi], ["low", "medium"], "high"), index=values.index)


# ---- joint drug-level bootstrap -----------------------------------------------------------------------

def to_arrays(stats: dict, models: list):
    """One row per drug over all groups, so a drug spanning groups is resampled jointly.
    Returns score[drug, group, model] (concordant + ties/2) and pairs[drug, group]."""
    groups = list(stats)
    drugs = sorted({d for s in stats.values() if len(s) for d in s["drug"]})
    pos = {d: i for i, d in enumerate(drugs)}
    score = np.zeros((len(drugs), len(groups), len(models)))
    pairs = np.zeros((len(drugs), len(groups)))
    for g, name in enumerate(groups):
        s = stats[name]
        if not len(s):
            continue
        ix = s["drug"].map(pos).to_numpy()
        pairs[ix, g] = s["pairs"].to_numpy()
        for m, model in enumerate(models):
            score[ix, g, m] = s[f"conc:{model}"].to_numpy() + 0.5 * s[f"tie:{model}"].to_numpy()
    return score, pairs


def auc_of(score: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return score.sum(0) / pairs.sum(0)[:, None]


def bootstrap(score, pairs, n_boot, seed=SEED) -> np.ndarray:
    """AUC replicates [boot, group, model]. Same draw sequence as common.cluster_bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(score)
    out = np.empty((n_boot, score.shape[1], score.shape[2]))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        out[b] = auc_of(score[idx], pairs[idx])
    return out


def ci(samples: np.ndarray) -> tuple:
    return float(np.nanquantile(samples, 0.025)), float(np.nanquantile(samples, 0.975))


def boot_p(samples: np.ndarray) -> tuple:
    """(one-sided for H1 > 0, two-sided), from bootstrap tail shares with an add-one correction."""
    v = samples[~np.isnan(samples)]
    upper = (1 + (v <= 0).sum()) / (len(v) + 1)
    lower = (1 + (v >= 0).sum()) / (len(v) + 1)
    return float(upper), float(min(1.0, 2 * min(upper, lower)))


# ---- group tables and tests ---------------------------------------------------------------------------

def group_rows(analysis, stats, models, tx, row_info) -> list:
    """AUROC and paired differences per group."""
    score, pairs = to_arrays(stats, models)
    if not len(score):
        return []
    pt, bt = auc_of(score, pairs), bootstrap(score, pairs, N_BOOT)
    mi = {m: i for i, m in enumerate(models)}
    metrics = {"ours": ((OURS, None)), "txgnn": ((tx, None)), "prior": ((PRIOR, None)),
               "ours-txgnn": (OURS, tx), "ours-prior": (OURS, PRIOR), "txgnn-prior": (tx, PRIOR)}
    rows = []
    for g, name in enumerate(stats):
        s = stats[name]
        info = {"analysis": analysis, "level": name, "n_drugs": len(s),
                "n_comparisons": int(s["pairs"].sum()) if len(s) else 0, **row_info.get(name, {})}
        for metric, (a, b) in metrics.items():
            est = pt[g, mi[a]] - (pt[g, mi[b]] if b else 0)
            lo, hi = ci(bt[:, g, mi[a]] - (bt[:, g, mi[b]] if b else 0))
            rows.append({**info, "metric": metric, "est": est, "lo": lo, "hi": hi})
    return rows


def gap_tests(analysis, stats, models, tx, order) -> list:
    """Does G = ours - txgnn differ across ordered groups? order = (lowest evidence ... highest)."""
    score, pairs = to_arrays({k: stats[k] for k in order}, models)
    if not len(score) or (pairs.sum(0) == 0).any():
        return []
    a, b = models.index(OURS), models.index(tx)
    pt, bt = auc_of(score, pairs), bootstrap(score, pairs, N_BOOT_TEST)
    G, Gb = pt[:, a] - pt[:, b], bt[:, :, a] - bt[:, :, b]
    ok = ~np.isnan(Gb).any(1)
    base = {"analysis": analysis, "n_boot_valid": int(ok.sum())}
    rows = []
    for g, name in enumerate(order):
        rows.append({**base, "test": f"gap_{name}", "est": G[g], "lo": ci(Gb[ok, g])[0], "hi": ci(Gb[ok, g])[1]})
    c = Gb[:, 0] - Gb[:, -1]
    p1, p2 = boot_p(c[ok])
    rows.append({**base, "test": f"contrast_{order[0]}_minus_{order[-1]}", "est": G[0] - G[-1],
                 "lo": ci(c[ok])[0], "hi": ci(c[ok])[1], "p_one_sided": p1, "p_two_sided": p2})
    C = np.stack([Gb[ok, 0] - Gb[ok, 1], Gb[ok, 1] - Gb[ok, 2]], 1)
    obs = np.array([G[0] - G[1], G[1] - G[2]])
    W = float(obs @ np.linalg.solve(np.cov(C, rowvar=False), obs))
    rows.append({**base, "test": "omnibus_wald_df2", "est": W, "p_two_sided": float(chi2.sf(W, 2))})
    mono = (Gb[ok, 0] > Gb[ok, 1]) & (Gb[ok, 1] > Gb[ok, 2])
    rows.append({**base, "test": "share_replicates_monotonic", "est": float(mono.mean())})
    return rows


def stratified(analysis, df, ev_col, med_hi, tx=TX) -> tuple:
    """Within-level eligibility: a drug counts in a level only with approved AND failed rows in that level."""
    models = [OURS, tx, PRIOR]
    d = eligible(df).copy()
    d["level"] = assign_levels(d[ev_col], med_hi)
    stats, info = {}, {}
    for lvl in LEVELS:
        g = d[d.level == lvl]
        stats[lvl] = per_drug_stats(g, models) if len(g) else pd.DataFrame()
        rng = {"low": "0", "medium": f"(0, {med_hi:g}]", "high": f">{med_hi:g}"}[lvl]
        used = g[g.drug.isin(stats[lvl]["drug"])] if len(stats[lvl]) else g.iloc[:0]
        info[lvl] = {"evidence_range": rng, "n_rows": len(g), "n_rows_in_eligible_drugs": len(used),
                     "n_disease_sets": g.icd_key.nunique(), "approval_rate": g.label.mean() if len(g) else np.nan}
    rows = group_rows(analysis, stats, models, tx, info)
    return rows, gap_tests(analysis, stats, models, tx, LEVELS), d


# ---- all-comparison analysis (no within-level eligibility loss) ----------------------------------------

def comparisons(df: pd.DataFrame, models: list, ev_col: str) -> pd.DataFrame:
    out = []
    for drug, g in eligible(df).groupby("drug"):
        p, n = g[g.label == 1], g[g.label == 0]
        ep, en = np.repeat(p[ev_col].to_numpy(), len(n)), np.tile(n[ev_col].to_numpy(), len(p))
        row = {"drug": drug, "ev_pos": ep, "ev_neg": en}
        for m in models:
            diff = (p[m].to_numpy()[:, None] - n[m].to_numpy()[None, :]).ravel()
            row[f"conc:{m}"], row[f"tie:{m}"] = (diff > 0).astype(int), (diff == 0).astype(int)
        out.append(pd.DataFrame(row))
    return pd.concat(out, ignore_index=True)


def comparison_stats(c: pd.DataFrame, models: list) -> pd.DataFrame:
    if c.empty:
        return pd.DataFrame()
    cols = [f"{k}:{m}" for m in models for k in ("conc", "tie")]
    s = c.groupby("drug")[cols].sum().reset_index()
    s["pairs"] = c.groupby("drug").size().to_numpy()
    return s


def slope_test(c: pd.DataFrame, tx: str, adjust: bool, n_boot=N_BOOT_TEST) -> dict:
    """OLS of the per-comparison concordance difference on mean log1p evidence, drugs resampled jointly."""
    y = (c[f"conc:{OURS}"] + 0.5 * c[f"tie:{OURS}"] - c[f"conc:{tx}"] - 0.5 * c[f"tie:{tx}"]).to_numpy(float)
    lp, ln = np.log1p(c.ev_pos.to_numpy(float)), np.log1p(c.ev_neg.to_numpy(float))
    cols = [np.ones(len(y)), (lp + ln) / 2]
    if adjust:
        cols.append(lp - ln)
    X = np.stack(cols, 1)
    drugs, inv = np.unique(c.drug.to_numpy(), return_inverse=True)
    k = X.shape[1]
    XtX, Xty = np.zeros((len(drugs), k, k)), np.zeros((len(drugs), k))
    np.add.at(XtX, inv, X[:, :, None] * X[:, None, :])
    np.add.at(Xty, inv, X * y[:, None])
    beta = np.linalg.solve(XtX.sum(0), Xty.sum(0))
    rng = np.random.default_rng(SEED)
    slopes = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(drugs), len(drugs))
        slopes[b] = np.linalg.lstsq(XtX[idx].sum(0), Xty[idx].sum(0), rcond=None)[0][1]
    p1, p2 = boot_p(-slopes)                     # hypothesis: slope < 0
    lo, hi = ci(slopes)
    return {"est": float(beta[1]), "lo": lo, "hi": hi, "p_one_sided": p1, "p_two_sided": p2,
            "adjust_coef": float(beta[2]) if adjust else np.nan}


def all_comparison(analysis, df, ev_col, tx=TX) -> tuple:
    models = [OURS, tx, PRIOR]
    c = comparisons(df, models, ev_col)
    zp, zn = c.ev_pos == 0, c.ev_neg == 0
    three = {"both_zero": zp & zn, "one_zero": zp ^ zn, "neither_zero": ~zp & ~zn}
    four = {"both_zero": zp & zn, "approved_side_only": ~zp & zn, "failed_side_only": zp & ~zn, "neither_zero": ~zp & ~zn}
    assert sum(int(v.sum()) for v in three.values()) == len(c)
    stats3 = {k: comparison_stats(c[v], models) for k, v in three.items()}
    stats4 = {k: comparison_stats(c[v], models) for k, v in four.items()}
    rows = group_rows(f"{analysis}_3group", stats3, models, tx, {}) + group_rows(f"{analysis}_4group", stats4, models, tx, {})
    tests = gap_tests(f"{analysis}_3group", stats3, models, tx, list(three))
    tests.append({"analysis": analysis, "test": "slope_gap_per_log1p_evidence", **slope_test(c, tx, False)})
    tests.append({"analysis": analysis, "test": "slope_gap_per_log1p_evidence_adjusted", **slope_test(c, tx, True)})
    direction = {"approved_higher": float((c.ev_pos > c.ev_neg).mean()), "failed_higher": float((c.ev_neg > c.ev_pos).mean())}
    return rows, tests, c, direction


# ---- influence: pooling weights drugs by comparisons, so check whether single drugs drive the levels ----

def influence(d: pd.DataFrame, models: list) -> pd.DataFrame:
    """Per level and drug: its own AUROCs, and the level's pooled gap with that drug left out."""
    names = d.drop_duplicates("drug").set_index("drug").drug_name
    out = []
    for lvl in LEVELS:
        s = per_drug_stats(d[d.level == lvl], models)
        hits = {m: s[f"conc:{m}"] + 0.5 * s[f"tie:{m}"] for m in models}
        pool = lambda keep: (hits[OURS][keep].sum() - hits[TX][keep].sum()) / s.pairs[keep].sum()
        for i in s.index:
            out.append({"level": lvl, "drug": s.drug[i], "drug_name": names[s.drug[i]], "n_comparisons": s.pairs[i],
                        "share_of_level": s.pairs[i] / s.pairs.sum(), "ours": hits[OURS][i] / s.pairs[i],
                        "txgnn": hits[TX][i] / s.pairs[i], "level_gap": pool(s.index),
                        "level_gap_without_drug": pool(s.index.drop(i))})
    return pd.DataFrame(out).sort_values(["level", "n_comparisons"], ascending=[True, False])


def macro_tests(analysis, d: pd.DataFrame, models: list) -> list:
    """Equal weight per drug instead of per comparison: mean of per-drug AUROC differences, same joint resampling."""
    score, pairs = to_arrays({lvl: per_drug_stats(d[d.level == lvl], models) for lvl in LEVELS}, models)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_drug = (score[:, :, models.index(OURS)] - score[:, :, models.index(TX)]) / pairs
    rng = np.random.default_rng(SEED)
    boot = np.empty((N_BOOT_TEST, len(LEVELS)))
    for b in range(N_BOOT_TEST):
        boot[b] = np.nanmean(per_drug[rng.integers(0, len(per_drug), len(per_drug))], axis=0)
    pt = np.nanmean(per_drug, axis=0)
    rows = [{"analysis": analysis, "test": f"gap_{lvl}", "est": pt[i], "lo": ci(boot[:, i])[0], "hi": ci(boot[:, i])[1]}
            for i, lvl in enumerate(LEVELS)]
    c = boot[:, 0] - boot[:, 2]
    p1, p2 = boot_p(c)
    rows.append({"analysis": analysis, "test": "contrast_low_minus_high", "est": pt[0] - pt[2], "lo": ci(c)[0],
                 "hi": ci(c)[1], "p_one_sided": p1, "p_two_sided": p2})
    return rows


# ---- output -------------------------------------------------------------------------------------------

def fmt(est, lo, hi, signed=False):
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"{f.format(est)} [{f.format(lo)}, {f.format(hi)}]"


def markdown_table(rows: list) -> str:
    r = pd.DataFrame(rows)
    head = ["Evidence", "Range", "Rows", "Disease sets", "Eligible drugs", "Comparisons", "Approval rate", "Ours",
            "Masked TxGNN", "Prior", "Ours - TxGNN", "Ours - prior", "TxGNN - prior"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for lvl, g in r.groupby("level", sort=False):
        m = g.set_index("metric")
        one = m.iloc[0]
        cells = [lvl, one.evidence_range, f"{one.n_rows:.0f}", f"{one.n_disease_sets:.0f}", f"{one.n_drugs:.0f}",
                 f"{one.n_comparisons:.0f}", f"{one.approval_rate:.2f}"]
        for k in ("ours", "txgnn", "prior"):
            cells.append(fmt(m.est[k], m.lo[k], m.hi[k]))
        for k in ("ours-txgnn", "ours-prior", "txgnn-prior"):
            cells.append(fmt(m.est[k], m.lo[k], m.hi[k], signed=True))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    tx_mod = load_txgnn_module()
    df = tx_mod.load()
    cov = df[df["covered"]].copy()
    edges = indication_edges(tx_mod.norm)
    evaluated = set(cov.tx_drug)
    elig_drugs = set(eligible(cov).drug)
    print(f"indication edges {len(edges)}; from {len(evaluated)} evaluated drugs "
          f"{edges.drug.isin(evaluated).sum()}; {len(elig_drugs)} eligible drugs")
    add_evidence(cov, edges, evaluated, "")
    add_evidence(cov, edges, elig_drugs, "_ex_eligible")
    add_evidence(cov, edges, set(), "_all_edges")
    cov["single_node"] = cov["tx_nodes"].str.count(r"\|").eq(0)

    # baseline must reproduce txgnn_comparison/results.csv, points and CIs, before any stratifying
    models = [OURS, TX, PRIOR]
    overall = per_drug_stats(cov, models)
    ref = pd.read_csv(TXDIR / "results.csv").query("subset == 'covered'").set_index("metric")
    score, pairs = to_arrays({"all": overall}, models)
    pt, bt = auc_of(score, pairs), bootstrap(score, pairs, N_BOOT)
    for i, m in enumerate(models):
        got = (pt[0, i], *ci(bt[:, 0, i]))
        want = (ref.auc[m], ref.ci_lo[m], ref.ci_hi[m])
        assert np.allclose(got, want, atol=1e-9), f"{m}: {got} != {want}"
    assert (len(overall), int(overall.pairs.sum())) == (146, 785)
    print("baseline reproduces results.csv: 146 drugs, 785 comparisons, points and CIs match")

    # primary
    el = eligible(cov)
    med_hi = cut_rule(el.evidence)
    rows, tests, assigned = stratified("primary", cov, "evidence", med_hi)
    assert len(assigned) == len(el) == 623
    info_all = {"all": {"evidence_range": "all", "n_rows": len(el), "n_rows_in_eligible_drugs": len(el),
                        "n_disease_sets": el.icd_key.nunique(), "approval_rate": el.label.mean()}}
    rows += group_rows("primary", {"all": overall}, models, TX, info_all)
    print(f"primary cut: low=0, medium=(0,{med_hi:g}], high>{med_hi:g}")

    # sensitivities (cuts recomputed by the same rule when the count itself changes)
    sens_r, sens_t = [], []

    def add(name, data, ev, cut, tx=TX):
        r, t, _ = stratified(name, data, ev, cut, tx)
        sens_r.extend(r)
        sens_t.extend(t)

    add("cut_0_1-3_4+", cov, "evidence", 3)
    add("cut_0_1-7_8+", cov, "evidence", 7)
    add("evidence_mean_per_node", cov, "evidence_mean_node", cut_rule(el.evidence_mean_node))
    add("single_node_rows", cov[cov.single_node], "evidence", med_hi)
    add("exact_icd_tier", cov[cov.map_tier == "exact"], "evidence", med_hi)
    add("exclude_eligible_drugs_only", cov, "evidence_ex_eligible", cut_rule(el.evidence_ex_eligible))
    add("txgnn_max_over_nodes", cov, "evidence", med_hi, "txgnn_strong_max")
    r, t, comp, direction = all_comparison("all_comparisons", cov, "evidence")
    sens_r += r
    sens_t += t
    assert len(comp) == 785
    check = comparison_stats(comp, models).sort_values("drug")
    assert (check["pairs"].to_numpy() == overall.sort_values("drug")["pairs"].to_numpy()).all()
    for m in models:
        assert (check[f"conc:{m}"].to_numpy() == overall.sort_values("drug")[f"conc:{m}"].to_numpy()).all()

    infl = influence(assigned, models)
    top = infl[infl.level == "low"].iloc[0]
    print(f"largest Low drug: {top.drug_name} ({top.drug}), {top.share_of_level:.0%} of Low comparisons")
    add("drop_largest_low_drug", cov[cov.drug != top.drug], "evidence", med_hi)
    sens_t += macro_tests("macro_per_drug", assigned, models)

    # writes
    infl.to_csv(HERE / "influence.csv", index=False)
    keep = ["drug", "drug_name", "indication", "icd_key", "label", "tx_nodes", "map_tier", "single_node", "evidence",
            "evidence_mean_node", "evidence_ex_eligible", "evidence_all_edges", "level", OURS, TX, PRIOR]
    assigned[keep].to_csv(HERE / "evidence_by_pair.csv", index=False)
    pd.DataFrame(rows).to_csv(HERE / "results.csv", index=False)
    pd.DataFrame(tests).to_csv(HERE / "tests.csv", index=False)
    pd.concat([pd.DataFrame(sens_r).assign(kind="group"), pd.DataFrame(sens_t).assign(kind="test")]) \
        .to_csv(HERE / "sensitivity.csv", index=False)

    table = markdown_table(rows)
    (HERE / "results_table.md").write_text(table + "\n")
    pd.set_option("display.width", 220, "display.max_rows", 500, "display.max_columns", 30)
    print(table)
    print("\nPRIMARY TESTS\n", pd.DataFrame(tests).drop(columns="analysis").round(4).to_string(index=False))
    print("\nSENSITIVITY GAPS")
    sr = pd.DataFrame(sens_r)
    print(sr[sr.metric == "ours-txgnn"][["analysis", "level", "n_drugs", "n_comparisons", "est", "lo", "hi"]].round(3).to_string(index=False))
    print("\nSENSITIVITY TESTS")
    st = pd.DataFrame(sens_t)
    print(st[(~st.test.str.startswith("gap_")) | (st.analysis == "macro_per_drug")].drop(columns="n_boot_valid").round(4).to_string(index=False))
    print("\ncomparison direction:", direction, "| valid replicates min:", pd.DataFrame(tests).n_boot_valid.min())
    print("approval by level:", assigned.groupby("level").label.mean().round(3).to_dict())
    print("spearman evidence vs prior:", round(assigned[["evidence", PRIOR]].corr("spearman").iloc[0, 1], 3))


if __name__ == "__main__":
    main()
