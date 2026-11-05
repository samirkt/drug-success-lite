#!/usr/bin/env python3
"""Stage 5 — compatibility supervision (Model A) vs FDA-approval supervision (Model B), same frozen TxGNN embeddings.

    uv run python analysis/txgnn_comparison/compat_vs_approval.py      # after export_head.py, before run.py

Both models are the linear DistMult head of finetune_head.py (logit = (h_drug ⊙ mean z_disease)·w + b,
class-weighted BCE + λ/2·||w||², scratch init w_ref = 0, λ by 3-fold drug-grouped CV on the model's own labels) on
the strong-masked embeddings (cache/head_strong.npz). Same 1,542 covered training drugs. Only the labels differ:

  B  head_approval     covered train rows of xgb_rows.csv: FDA approved (1) vs not (0). Reproduces head_scratch_strong.
  A  head_compat_k     TxGNN's indication task: KG `indication` edges of those drugs = 1; for each positive one
                       sampled unknown pair of the same drug = 0, drawn uniformly from TxGNN's 'fix_dst' pool (every
                       disease with >= 1 indication edge) minus every disease the drug has ANY known KG edge to.
                       K = 10 negative draws (seed k), each its own fitted model; never averaged.
  A  head_compat_matched_k   A subsampled per drug toward B's row count and positive rate (see match()).

Leakage exclusion: for every test row of a TxGNN drug d, the pair's mapped nodes, their disease_disease
neighbours, and every node any of its ICD codes reaches at any mapping tier (exact / 5-char / 3-char) are removed
from d's positives and from d's negative pool, whatever the KG relation. The strong mask (export_head.py) keeps
all of these drugs' drug-disease edges out of message passing. Not removable: the encoder weights, input embeddings
and the prototype step's degree counts were fit on the full KG.

Validation of A (before any FDA comparison): 20% of A's drugs held out (fixed split), λ by CV on the rest;
pooled within-drug AUROC on held-out compatibility labels with drug-cluster bootstrap CI, per draw; TxGNN's w0 on the
same labels for reference. Requirement: CI lower bound > 0.5 in every draw, else the script stops.

Writes compat_scores.csv (test scores), compat_validation.csv, compat_labels_summary.csv, compat_matching.csv,
compat_cv.csv. B − A with paired CIs is computed by run.py (-> results.csv, compat_draws.csv).
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import cluster_bootstrap, per_drug_stats, pooled_auc  # noqa: E402
from finetune_head import LAMBDAS, MIN_ELIGIBLE, features, fit, norm, wd_auc  # noqa: E402

TXGNN = HERE.parent.parent / "txgnn"
KG = TXGNN / "data" / "kg_directed.csv"
MONDO_REF = TXGNN / "vendor" / "TxGNN" / "txgnn" / "data_splits" / "mondo_references.csv"
NODES = TXGNN / "data" / "node.csv"
CACHE = HERE / "cache"
K = 10
RELS = ("indication", "contraindication", "off-label use")


# ---------------------------------------------------------------- mappings (same rules as build_pairs.txgnn_maps)
def icd_maps():
    node = pd.read_csv(NODES, sep="\t", quotechar='"', dtype=str)
    dis = node.loc[node.node_type == "disease", "node_id"]
    mondo2nodes = collections.defaultdict(set)
    for nid in dis:
        for m in nid.split("_"):
            mondo2nodes[m.lstrip("0") or "0"].add(norm(nid))
    ref = pd.read_csv(MONDO_REF, dtype=str)
    ref = ref[ref.ontology == "ICD10"]
    code2nodes, node2letters = collections.defaultdict(set), collections.defaultdict(set)
    for code, m in zip(ref.ontology_id, ref.mondo_id):
        ns = mondo2nodes.get(m.lstrip("0") or "0", set())
        code2nodes[code.upper()] |= ns
        for n in ns:
            node2letters[n].add(code.upper()[0])
    return code2nodes, node2letters


def equivalent_nodes(icd_key: str, nodes: list, code2nodes, adj) -> set:
    out = set(nodes)
    for n in nodes:
        out |= adj.get(n, set())
    for c in icd_key.split(";"):
        c = c.upper()
        for cut in (None, 5, 3):
            out |= code2nodes.get(c if cut is None else c[:cut], set())
    return out


def letters_of_key(icd_key: str) -> set:
    return {c.strip().upper()[0] for c in icd_key.split(";") if c.strip()}


# ---------------------------------------------------------------- labels
def build_labels(rows, train_drugs, graph_pool):
    kg = pd.read_csv(KG, usecols=["x_type", "x_id", "relation", "y_type", "y_id"], dtype=str)
    dd = kg[kg.relation == "disease_disease"]
    adj = collections.defaultdict(set)
    for a, b in zip(dd.x_id.map(norm), dd.y_id.map(norm)):
        adj[a].add(b)
        adj[b].add(a)
    de = kg[(kg.x_type == "drug") & (kg.y_type == "disease") & kg.relation.isin(RELS)].copy()
    de["node"] = de.y_id.map(norm)
    pool = np.asarray(graph_pool)                  # diseases with >= 1 indication edge in TxGNN's graph ('fix_dst')
    kg_pool = set(de.loc[de.relation == "indication", "node"])
    known = de.groupby("x_id").node.agg(set).to_dict()

    code2nodes, node2letters = icd_maps()
    excl = collections.defaultdict(set)                        # drug -> excluded nodes (test relationships)
    test = rows[(rows.split == "test") & (rows.tx_drug != "")]
    for d, key, ns in zip(test.tx_drug, test.icd_key, test.tx_nodes):
        excl[d] |= equivalent_nodes(key, ns.split("|") if ns else [], code2nodes, adj)

    ind = de[(de.relation == "indication") & de.x_id.isin(train_drugs)][["x_id", "node"]].drop_duplicates()
    n_before = len(ind)
    in_graph = ind.node.isin(set(pool)).to_numpy()
    keep = np.array([n not in excl.get(d, ()) for d, n in zip(ind.x_id, ind.node)]) & in_graph
    pos = ind[keep].rename(columns={"x_id": "drug"}).reset_index(drop=True)
    neg_pool = {d: np.array(sorted(set(pool) - known.get(d, set()) - excl.get(d, set()))) for d in pos.drug.unique()}
    info = {"indication_edges": n_before, "excluded_positives": int((~keep & in_graph).sum()),
            "not_in_graph": int((~in_graph).sum()), "kg_pool": len(kg_pool), "pool": len(pool),
            "excl_pairs": sum(len(v) for v in excl.values()), "excl_drugs": len(excl)}
    return pos, neg_pool, excl, known, pool, node2letters, info


def sample_negatives(pos, neg_pool, seed):
    """One uniform negative per positive, same drug, with replacement (TxGNN 'fix_dst', k=1)."""
    rng = np.random.default_rng(seed)
    negs = []
    for d, g in pos.groupby("drug", sort=True):
        p = neg_pool[d]
        negs.append(pd.DataFrame({"drug": d, "node": p[rng.integers(0, len(p), len(g))]}))
    neg = pd.concat(negs, ignore_index=True)
    return pd.concat([pos.assign(label=1), neg.assign(label=0)], ignore_index=True)


def match(pos, neg_pool, b_train, node2letters, seed):
    """A subsample per drug toward B: positives = min(B's positives, available), drawn preferring KG indications whose
    ICD letter matches one of B's positive rows; negatives = B's negative count, each drawn from the drug's pool
    preferring a node whose ICD letter matches the corresponding B negative row (fallback: uniform). Every B drug is
    kept (even with no A positives) and reported."""
    rng = np.random.default_rng(1000 + seed)
    pos_by = {d: g.node.to_numpy() for d, g in pos.groupby("drug")}
    out, report = [], []
    letter_hit = {"pos": [0, 0], "neg": [0, 0]}

    def pick(cands, target_letters, used):
        ok = [c for c in cands if c not in used and node2letters.get(c, set()) & target_letters]
        if ok:
            return ok[rng.integers(len(ok))], True
        free = [c for c in cands if c not in used]
        return (free[rng.integers(len(free))] if free else None), False

    for d, g in b_train.groupby("drug", sort=True):
        tp, tn = int(g.label.sum()), int((g.label == 0).sum())
        avail = pos_by.get(d, np.array([]))
        npool = neg_pool.get(d)
        if npool is None:                                     # drug with no A positives: pool still defined
            npool = neg_pool["__all__"][d]
        rows, used = [], set()
        for key in g.loc[g.label == 1, "icd_key"]:
            if len(used & set(avail)) >= len(avail):
                break
            c, hit = pick(avail, letters_of_key(key), used)
            if c is None:
                break
            used.add(c)
            rows.append((c, 1))
            letter_hit["pos"][0] += hit
            letter_hit["pos"][1] += 1
        ap = len(rows)
        by_letter = collections.defaultdict(list)
        for c in npool:
            for lt in node2letters.get(c, ()):
                by_letter[lt].append(c)
        for key in g.loc[g.label == 0, "icd_key"]:            # with replacement, like the primary sampler
            ok = sorted({c for lt in letters_of_key(key) for c in by_letter.get(lt, ())})
            hit = bool(ok)
            c = ok[rng.integers(len(ok))] if ok else npool[rng.integers(len(npool))]
            rows.append((c, 0))
            letter_hit["neg"][0] += hit
            letter_hit["neg"][1] += 1
        an = len(rows) - ap
        status = ("matched" if ap == tp else "unmatchable_no_A_positives" if ap == 0 else "partial_positives")
        report.append({"drug": d, "draw": seed, "target_rows": tp + tn, "target_pos": tp, "available_A_pos": len(avail),
                       "achieved_rows": ap + an, "achieved_pos": ap, "status": status})
        out += [{"drug": d, "node": c, "label": y} for c, y in rows]
    lh = {k: v[0] / max(1, v[1]) for k, v in letter_hit.items()}
    return pd.DataFrame(out), pd.DataFrame(report), lh


# ---------------------------------------------------------------- fitting
def cv_fit(X, y, groups, log, name):
    folds = list(GroupKFold(3).split(X, y, groups))
    for k, (_, va) in enumerate(folds):
        st = per_drug_stats(pd.DataFrame({"drug": groups[va], "label": y[va], "s": 0.0}), ["s"])
        assert len(st) >= MIN_ELIGIBLE, f"{name}: fold {k} has only {len(st)} eligible drugs"
    w0 = np.zeros(X.shape[1])
    cv = {}
    for lam in LAMBDAS:
        oof = np.zeros(len(y))
        per = []
        for tr, va in folds:
            w, b = fit(X[tr], y[tr], w0, lam)
            oof[va] = X[va] @ w + b
            per.append(wd_auc(groups[va], y[va], oof[va]))
        cv[lam] = float(np.mean(per))
        log.append({"model": name, "lambda": lam, "cv_within_drug_auc": cv[lam]})
    lam = max(cv, key=cv.get)
    w, b = fit(X, y, w0, lam)
    log.append({"model": name, "lambda": lam, "chosen": True})
    return w, b, lam


def as_rows(df):
    return df.assign(tx_drug=df.drug, tx_nodes=df.node)


def boot_auc(drugs, y, s, w0s=None):
    d = pd.DataFrame({"drug": drugs, "label": y, "s": s})
    cols = ["s"]
    if w0s is not None:
        d["w0"] = w0s
        cols.append("w0")
    st = per_drug_stats(d, cols)
    fn = lambda x: {c: pooled_auc(x, c) for c in cols}  # noqa: E731
    pt, ci = fn(st), cluster_bootstrap(st, fn)
    return pt, ci, len(st), int(st.pairs.sum())


# ---------------------------------------------------------------- main
def main() -> None:
    rows = pd.read_csv(HERE / "xgb_rows.csv", keep_default_na=False)
    pairs = pd.read_csv(HERE / "pairs.csv", keep_default_na=False)
    z = np.load(CACHE / "head_strong.npz")
    zw0 = z["w0"].astype(np.float64)
    cov = (rows.tx_drug != "") & (rows.tx_nodes != "")
    b_train = rows[cov & (rows.split != "test")].reset_index(drop=True)
    test = pairs[(pairs.tx_drug != "") & (pairs.tx_nodes != "")].reset_index(drop=True)
    train_drugs = set(b_train.tx_drug)
    Xte, _ = features(test, z)

    pos, neg_pool, excl, known, pool, node2letters, info = build_labels(rows, train_drugs, z["pool_ids"])
    neg_pool["__all__"] = {d: np.array(sorted(set(pool) - known.get(d, set()) - excl.get(d, set())))
                           for d in train_drugs}
    print(f"A positives: {info['indication_edges']} indication edges of train drugs, "
          f"{info['excluded_positives']} removed as test relationships, {info['not_in_graph']} not in TxGNN's graph -> "
          f"{len(pos)} on {pos.drug.nunique()} drugs; negative pool {info['pool']} diseases (KG csv lists "
          f"{info['kg_pool']}); exclusion set {info['excl_pairs']} (drug, node) on "
          f"{info['excl_drugs']} drugs", flush=True)

    # leakage asserts: no excluded relationship among positives or in any negative pool
    for d, n in zip(pos.drug, pos.node):
        assert n not in excl.get(d, ()), (d, n)
    for d, p in neg_pool["__all__"].items():
        assert not (set(p) & excl.get(d, set())) and not (set(p) & known.get(d, set())), d
    zi = set(z["dis_ids"])
    assert set(pos.node) <= zi and set(pool) <= zi, "exported z misses A nodes (rerun export_head.py)"

    log, val, scores, summary, matching = [], [], test[["drug", "icd_key"]].copy(), [], []

    # ---- Model B (approval)
    Xb, _ = features(b_train, z)
    yb, gb = b_train.label.values.astype(float), b_train.drug.values
    w, b, lam = cv_fit(Xb, yb, gb, log, "head_approval")
    scores["head_approval"] = Xte @ w + b
    ref = pd.read_csv(HERE / "head_scores.csv", keep_default_na=False)
    err = np.abs(scores.merge(ref, on=["drug", "icd_key"]).eval("head_approval - head_scratch_strong")).max()
    assert err < 1e-6, f"head_approval does not reproduce head_scratch_strong ({err})"
    print(f"B head_approval: λ={lam:g}, test {wd_auc(test.drug.values, test.label.values, scores.head_approval.values):.3f}"
          f"  (== head_scratch_strong, max diff {err:.1e})", flush=True)

    def describe(name, df):
        st = per_drug_stats(df.assign(s=0.0), ["s"])
        nodes = df.tx_nodes.str.split("|").explode()
        lets = [l for ns in df.tx_nodes for l in sorted({x for n in ns.split("|") for x in node2letters.get(n, ())})[:1]]
        return {"model": name, "rows": len(df), "drugs": df.drug.nunique(), "positives": int(df.label.sum()),
                "pos_rate": df.label.mean(), "drugs_with_both_classes": len(st),
                "within_drug_comparisons": int(st.pairs.sum()) if len(st) else 0,
                "median_rows_per_drug": df.groupby("drug").size().median(),
                "distinct_disease_nodes": nodes.nunique(), "_letters": pd.Series(lets).value_counts(normalize=True)}

    summary.append(describe("B_approval", b_train))

    # ---- held-out drug split for A validation (same split for every draw)
    a_drugs = np.array(sorted(pos.drug.unique()))
    tr_d, va_d = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0).split(a_drugs, groups=a_drugs))
    va_set = set(a_drugs[va_d])

    for k in range(K):
        a = as_rows(sample_negatives(pos, neg_pool, k))
        if k == 0:
            summary.append(describe("A_compat (draw 0)", a))
        ya, ga = a.label.values.astype(float), a.drug.values
        Xa, _ = features(a, z)

        # validation on held-out compatibility labels
        h = a.drug.isin(va_set).values
        wv, bv, lv = cv_fit(Xa[~h], ya[~h], ga[~h], log, f"val_compat_{k}")
        sv = Xa[h] @ wv + bv
        pt, ci, nd, npairs = boot_auc(ga[h], ya[h], sv, Xa[h] @ zw0)
        val.append({"draw": k, "lambda": lv, "heldout_drugs": nd, "comparisons": npairs,
                    "within_drug_auc": pt["s"], "ci_lo": ci["s"][0], "ci_hi": ci["s"][1],
                    "all_pairs_auc": roc_auc_score(ya[h], sv),
                    "w0_within_drug_auc": pt["w0"], "w0_ci_lo": ci["w0"][0], "w0_ci_hi": ci["w0"][1],
                    "w0_all_pairs_auc": roc_auc_score(ya[h], Xa[h] @ zw0)})
        v = val[-1]
        print(f"A draw {k}: held-out compat within-drug {v['within_drug_auc']:.3f} [{v['ci_lo']:.3f}, {v['ci_hi']:.3f}]"
              f" all-pairs {v['all_pairs_auc']:.3f} | w0 {v['w0_within_drug_auc']:.3f} | λ={lv:g}", flush=True)

        # primary model on all A rows
        wa, ba, la = cv_fit(Xa, ya, ga, log, f"head_compat_{k}")
        scores[f"head_compat_{k}"] = Xte @ wa + ba

        # matched-sample control
        m, rep, lh = match(pos, neg_pool, b_train, node2letters, k)
        m = as_rows(m)
        matching.append(rep.assign(letter_match_pos=lh["pos"], letter_match_neg=lh["neg"]))
        if k == 0:
            summary.append(describe("A_matched (draw 0)", m))
        Xm, _ = features(m, z)
        wm, bm, lm = cv_fit(Xm, m.label.values.astype(float), m.drug.values, log, f"head_compat_matched_{k}")
        scores[f"head_compat_matched_{k}"] = Xte @ wm + bm
        ty = test.label.values
        print(f"   test: A {wd_auc(test.drug.values, ty, scores[f'head_compat_{k}'].values):.3f} (λ={la:g})  "
              f"A_matched {wd_auc(test.drug.values, ty, scores[f'head_compat_matched_{k}'].values):.3f} (λ={lm:g}, "
              f"{len(m)} rows, pos {m.label.mean():.3f}, ICD-letter match pos {lh['pos']:.2f} neg {lh['neg']:.2f})",
              flush=True)

    val = pd.DataFrame(val)
    val.to_csv(HERE / "compat_validation.csv", index=False)
    fails = val[val.ci_lo <= 0.5]
    if len(fails):
        raise SystemExit(f"A validation failed (CI lower bound <= 0.5) in draws {fails.draw.tolist()}: investigate "
                         "label construction / node mapping / feature alignment before comparing on FDA approval.")
    print(f"A validation ok: CI lower bound > 0.5 in all {K} draws", flush=True)

    # training-data table (+ ICD-letter total-variation distance to B)
    lb = summary[0]["_letters"]
    for s in summary:
        l = s.pop("_letters")
        s["icd_letter_tvd_vs_B"] = 0.5 * float((l.reindex(lb.index.union(l.index), fill_value=0)
                                                - lb.reindex(lb.index.union(l.index), fill_value=0)).abs().sum())
    test_nodes = {n for ns in test.tx_nodes for n in ns.split("|")}
    pd.DataFrame(summary).to_csv(HERE / "compat_labels_summary.csv", index=False)
    mt = pd.concat(matching, ignore_index=True)
    mt.to_csv(HERE / "compat_matching.csv", index=False)
    st = mt.groupby(["draw", "status"]).drug.size().unstack(fill_value=0)
    tot = mt.groupby("draw")[["target_rows", "target_pos", "achieved_rows", "achieved_pos"]].sum()
    print("\nmatching status by draw:\n", st.to_string(), "\n", tot.to_string())
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"A positive nodes that are also mapped test nodes (any drug): "
          f"{pos.node.isin(test_nodes).mean():.3f} of rows (same-drug pairs excluded)")
    scores.to_csv(HERE / "compat_scores.csv", index=False)
    pd.DataFrame(log).to_csv(HERE / "compat_cv.csv", index=False)
    print("wrote compat_scores.csv, compat_validation.csv, compat_labels_summary.csv, compat_matching.csv, compat_cv.csv")


if __name__ == "__main__":
    main()
