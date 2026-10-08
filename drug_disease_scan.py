#!/usr/bin/env python3
"""Scan one molecule against every known disease in our dataset and rank them by the served model —
i.e. propose the indications the drug is most likely to win approval in. When the molecule is a
dataset drug, overlay its ACTUAL approvals/failures so you can eyeball whether real approvals land
high. Works for any molecule (a SMILES with no known outcomes still gets a ranked proposal list).

Ranking modes (--rank):
  prob  (default) — by the calibrated approval probability. Top proposals are dominated by
                    generally-high-approval diseases (the disease prior).
  lift            — by prob / disease base rate, surfacing molecule-SPECIFIC signal (lift > 1 =
                    the model rates this molecule above the disease's historical average).

Default run scans the top-50 unseen test-set drugs (molecule never trained on), ranked by #approvals,
and draws a compact "fingerprint wall". Small runs (<=12 molecules) get a detailed two-panel view.

Alongside every figure it also writes the raw numbers behind it: <fig>_predictions.csv.gz (every
scanned drug x every disease — prob, score, rank, within-drug percentile, and the real label where
known) and <fig>_actuals.csv (only the ground-truth outcomes, with a `hit` flag — the file to mine
for paper case studies).

Standalone — reuses the served abl_md model + the ours_di dataset; changes nothing else.

    uv run python drug_disease_scan.py                          # top-50 unseen test drugs
    uv run python drug_disease_scan.py --rank lift --n 50
    uv run python drug_disease_scan.py --drug imatinib --smiles "CC(=O)Oc1ccccc1C(=O)O"
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from dsm.datasets import materialize
from dsm.experiments import DATASETS
from dsm.serve import load_predictor

OUT = "figures/drug_disease_scan.png"
C_APPR, C_FAIL, C_GRID = "#2e7d32", "#c0504d", "#b9c2cc"
BASE_PRIOR = 10     # pseudocount shrinking each disease's base rate toward global (for lift)
DEFAULT_N = 100     # default # drugs to scan
DETAIL_MAX = 12     # <= this many molecules -> detailed 2-panel; else compact wall


def _key(codes) -> tuple:
    return tuple(sorted({str(c) for c in codes}))


def _score(pred, base, mode):
    """Ranking score: raw calibrated probability, or lift = prob / (smoothed) disease base rate."""
    pred = np.asarray(pred, dtype=float)
    return pred if mode == "prob" else pred / np.asarray(base, dtype=float)


def build_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Distinct diseases keyed by ICD-code set (the model's input space), with a representative
    indication label, historical approval rate, and a smoothed `base` rate (shrunk toward the global
    rate so small-n diseases don't give extreme lift / divide-by-zero)."""
    global_base = float(df["label"].mean())
    g = df.assign(_key=df["icd_codes"].map(_key))
    g = g[g["_key"].map(len) > 0]
    rows = []
    for key, sub in g.groupby("_key"):
        ind = sub["indication"].mode()
        n, appr = len(sub), float(sub["label"].sum())
        rows.append({"key": key, "icd_codes": list(key),
                     "indication": (ind.iloc[0] if len(ind) else key[0]),
                     "hist_rate": appr / n, "hist_n": int(n),
                     "base": (appr + BASE_PRIOR * global_base) / (n + BASE_PRIOR)})
    return pd.DataFrame(rows)


def make_scorer(art: dict, grid: pd.DataFrame):
    """Return f(smiles_list) -> calibrated prob over the whole grid. The disease block is
    molecule-independent, so precompute it ONCE; per molecule only the (tiled) molecule block is
    recomputed. Falls back to full per-row transforms if the model isn't molecule+ICD-disease.
    Bypasses predict_one's exact-match override by construction."""
    pipe, clf, cal = art["pipeline"], art["clf"], art.get("calibrator")
    encs = pipe.encoders
    # dsm/ pipelines call the per-group reducers `pcas`; repro/ pipelines call them `reducers`
    reds = pipe.reducers if hasattr(pipe, "reducers") else pipe.pcas
    n = len(grid)
    mol_i = next((i for i, e in enumerate(encs) if e.__class__.__name__ == "MoleculeFP"), None)
    others = [i for i in range(len(encs)) if i != mol_i]
    fast = mol_i is not None and all(getattr(encs[i], "column", None) == "icd_codes" for i in others)

    def _cal(raw):
        return cal.predict(raw) if cal is not None else raw

    if not fast:  # safe fallback (e.g. a served model with target/pathway groups)
        return lambda smiles: _cal(clf.predict_proba(
            pipe.transform(pd.DataFrame({"smiles": [smiles] * n,
                                         "icd_codes": list(grid["icd_codes"])})))[:, 1])

    gdf = pd.DataFrame({"icd_codes": list(grid["icd_codes"])})
    dblocks = {i: (reds[i].transform(encs[i].transform(gdf)) if reds is not None
                   else encs[i].transform(gdf)) for i in others}

    def score(smiles):
        mb = encs[mol_i].transform(pd.DataFrame({"smiles": [smiles]}))
        mb = reds[mol_i].transform(mb) if reds is not None else mb
        parts = [None] * len(encs)
        parts[mol_i] = np.repeat(mb, n, axis=0)
        for i in others:
            parts[i] = dblocks[i]
        return _cal(clf.predict_proba(np.hstack(parts).astype(np.float32))[:, 1])

    return score


def select_default(df: pd.DataFrame, n: int) -> list[str]:
    """Unseen test-set drugs (molecule never in train), balanced between failure-rich and
    approval-rich so both outcomes are well represented. Interleaves the two rankings (failures
    first) and dedupes up to n."""
    train_drugs = set(df[df["split"].isin(["train", "valid"])]["drugbank_id"])
    test = df[(df["split"] == "test") & (~df["drugbank_id"].isin(train_drugs))]
    by_fail = list(test[test["label"] == 0].groupby("drugbank_id").size().sort_values(ascending=False).index)
    by_appr = list(test[test["label"] == 1].groupby("drugbank_id").size().sort_values(ascending=False).index)
    out, seen = [], set()
    f_it, a_it = iter(by_fail), iter(by_appr)
    while len(out) < n:
        progressed = False
        for it in (f_it, a_it):  # one failure-rich, then one approval-rich, alternating
            for d in it:
                if d not in seen:
                    seen.add(d)
                    out.append(d)
                    progressed = True
                    break
        if not progressed:
            break
    return out[:n]


def molecule_from_drug(df: pd.DataFrame, query: str, train_drugs: set):
    """Resolve a drug name / drugbank_id to (display name, smiles list, unseen?, actuals df)."""
    q = query.strip().lower()
    sub = df[df["drug_name"].astype(str).str.lower() == q]
    if sub.empty:
        sub = df[df["drugbank_id"].astype(str).str.lower() == q]
    if sub.empty:
        sub = df[df["drug_name"].astype(str).str.lower().str.contains(q, regex=False)]
    if sub.empty:
        print(f"  ! '{query}' not found in dataset — skipping")
        return None
    smiles = list(sub.iloc[0]["smiles"])
    name = str(sub.iloc[0]["drug_name"]) or query
    unseen = sub.iloc[0]["drugbank_id"] not in train_drugs
    actuals = pd.DataFrame({
        "indication": sub["indication"].astype(str).values,
        "key": sub["icd_codes"].map(_key).values,
        "label": sub["label"].astype(int).values,
    }).drop_duplicates("key")
    return name, smiles, unseen, actuals


def report(name, grid, pred, score, mode, actuals, top: int) -> None:
    lbl = "prob" if mode == "prob" else "lift"
    sfmt = (lambda v: f"{v:6.3f}") if mode == "prob" else (lambda v: f"{v:6.2f}")
    order = np.argsort(-score)
    print(f"\n=== {name} — top {top} proposed diseases (by {lbl}) ===")
    for i in order[:top]:
        r = grid.iloc[i]
        print(f"  {r['indication'][:40]:40s} {lbl}={sfmt(score[i])} prob={pred[i]:.3f} base={r['base']:.2f}")
    if actuals is None or actuals.empty:
        return
    k2s, k2p = dict(zip(grid["key"], score)), dict(zip(grid["key"], pred))
    for _, a in actuals.iterrows():
        s = k2s.get(a["key"])
        if s is None:
            continue
        pct = float((score <= s).mean())
        print(f"  actual: {a['indication'][:34]:34s} {lbl}={sfmt(s)} prob={k2p[a['key']]:.3f} "
              f"pctile={pct*100:3.0f}%  {'APPROVED' if a['label'] == 1 else 'failed'}")


def _aggregate(mols, grid):
    """Across all molecules with actuals: percentile lists for approvals and failures."""
    appr, fail = [], []
    for m in mols:
        if m["actuals"] is None or m["actuals"].empty:
            continue
        k2s = dict(zip(grid["key"], m["score"]))
        for _, a in m["actuals"].iterrows():
            s = k2s.get(a["key"])
            if s is None:
                continue
            pct = float((m["score"] <= s).mean())
            (appr if a["label"] == 1 else fail).append(pct)
    return np.array(appr), np.array(fail)


def _hinge_acc(pcts, positive):
    """Given each outcome's percentile within its reference distribution, return
    (directional accuracy, mean wrong-side percentile-hinge cost). Approvals should sit above the
    median (pct>0.5), failures below. Cost penalizes only wrong-side outcomes, by distance past 0.5."""
    pcts = np.asarray(pcts, dtype=float)
    if len(pcts) == 0:
        return float("nan"), float("nan")
    if positive:
        return float((pcts > 0.5).mean()), float(np.maximum(0.0, 0.5 - pcts).mean())
    return float((pcts < 0.5).mean()), float(np.maximum(0.0, pcts - 0.5).mean())


def directional_metrics(mols, grid):
    """For each real outcome, its percentile vs (a) the drug's own disease distribution [per-drug
    median] and (b) the disease's distribution across the scanned drugs [per-disease median]."""
    key2idx = {k: i for i, k in enumerate(grid["key"])}
    smat = np.vstack([m["score"] for m in mols])              # (n_mols, n_grid)
    multi = len(mols) >= 5                                     # per-disease needs several drugs
    out = {"per_drug": {"appr": [], "fail": []}, "per_disease": {"appr": [], "fail": []}}
    for m in mols:
        if m["actuals"] is None or m["actuals"].empty:
            continue
        sc = m["score"]
        for _, a in m["actuals"].iterrows():
            j = key2idx.get(a["key"])
            if j is None:
                continue
            s = sc[j]
            cls = "appr" if a["label"] == 1 else "fail"
            out["per_drug"][cls].append(float((sc <= s).mean()))
            if multi:
                out["per_disease"][cls].append(float((smat[:, j] <= s).mean()))
    return out


def report_directional(metrics) -> str:
    """Print per-drug & per-disease directional accuracy + wrong-side cost; return a compact note
    for the figure (the figure shows exactly these headline numbers)."""
    print("\n=== directional metric: real outcomes vs disease-probability median ===")
    print("  (approval should be ABOVE the median, failure BELOW; accuracy chance=50%, cost 0=clean)")
    refs = [("per_drug", "per-drug median (vs the drug's own diseases)"),
            ("per_disease", "per-disease median (vs other scanned drugs)")]
    fig_lines = ["directional (approve>median, fail<median)"]
    for ref, label in refs:
        d = metrics[ref]
        if not d["appr"] and not d["fail"]:
            continue
        aa, ac = _hinge_acc(d["appr"], True)
        fa, fc = _hinge_acc(d["fail"], False)
        bal_acc, bal_cost = np.nanmean([aa, fa]), np.nanmean([ac, fc])
        print(f"  {label}:")
        print(f"    approvals (n={len(d['appr']):>3d}): acc={aa*100:4.0f}%  wrong-side cost={ac:.3f}")
        print(f"    failures  (n={len(d['fail']):>3d}): acc={fa*100:4.0f}%  wrong-side cost={fc:.3f}")
        print(f"    balanced              : acc={bal_acc*100:4.0f}%  wrong-side cost={bal_cost:.3f}")
        fig_lines.append(f"{ref.replace('_', '-'):11s} bal acc {bal_acc*100:3.0f}%  cost {bal_cost:.2f}"
                         f"  (appr {aa*100:.0f}% / fail {fa*100:.0f}%)")
    return "\n".join(fig_lines)


def paired_metrics(mols, grid):
    """Matched approval-vs-failure comparison, restricted to groups that contain BOTH outcomes —
    so we compare raw predicted probabilities directly (no median, no normalization needed):
      - within DRUG:    drugs with >=1 approved AND >=1 failed indication.
      - within DISEASE: indications with >=1 approved AND >=1 failed drug.
    Pooled concordance AUC = P(approval prob > failure prob) over all same-group appr-vs-fail pairs."""
    from collections import defaultdict
    by_drug, by_dis = defaultdict(list), defaultdict(list)
    for di, m in enumerate(mols):
        if m["actuals"] is None or m["actuals"].empty:
            continue
        k2s = dict(zip(grid["key"], m["score"]))
        for _, a in m["actuals"].iterrows():
            s = k2s.get(a["key"])
            if s is None:
                continue
            by_drug[di].append((int(a["label"]), float(s)))
            by_dis[a["key"]].append((int(a["label"]), float(s)))

    def pooled_auc(groups):
        conc = disc = tie = ng = 0
        for vals in groups.values():
            ap = [s for l, s in vals if l == 1]
            fl = [s for l, s in vals if l == 0]
            if not ap or not fl:
                continue
            ng += 1
            for a in ap:
                for f in fl:
                    conc += a > f
                    disc += a < f
                    tie += a == f
        pairs = conc + disc + tie
        return ((conc + 0.5 * tie) / pairs if pairs else float("nan")), ng, pairs

    return {"drug": pooled_auc(by_drug), "disease": pooled_auc(by_dis)}


def report_paired(pm) -> str:
    print("\n=== matched approval-vs-failure (only groups containing BOTH) ===")
    print("  AUC = P(approval prob > failure prob) over same-group pairs; 0.5 = no signal")
    out = ["matched appr>fail AUC (both present):"]
    for ref, label in [("drug", "within drug (drugs with both an approval & a failure)"),
                       ("disease", "within disease (indications with an approved & a failed drug)")]:
        auc, ng, pairs = pm[ref]
        if pairs:
            print(f"  {label}: AUC={auc:.3f}  ({ng} groups, {pairs} appr-vs-fail pairs)")
            out.append(f"  within-{ref}: {auc:.3f}  ({ng} grp, {pairs} pairs)")
        else:
            print(f"  {label}: none")
            out.append(f"  within-{ref}: n/a")
    return "\n".join(out)


def _rank_pct(score):
    """Return (1-based rank by descending score, fraction of grid with score<=each) — the exact
    percentile the plots/report use, computed vectorised so it scales to whole cohorts."""
    order = np.argsort(-score, kind="stable")
    rank = np.empty(len(score), dtype=int)
    rank[order] = np.arange(1, len(score) + 1)
    srt = np.sort(score)
    pct = np.searchsorted(srt, score, side="right") / len(score)
    return rank, pct


def write_predictions(mols, grid, mode, out_png) -> None:
    """Dump the raw numbers behind the figure to two CSVs alongside it:

      <base>_predictions.csv.gz — every scanned drug x every grid disease: calibrated prob, ranking
                               score (prob or lift), disease base/history, rank & within-drug
                               percentile, and — for diseases with a known outcome — the real label.
      <base>_actuals.csv     — only the drug-disease pairs with a REAL outcome (the ground truth),
                               with within-drug and across-drug percentiles and a `hit` flag
                               (approval above / failure below the drug's median). This is the file
                               to mine for paper case studies.

    Percentiles/ranks match exactly what the plots and console report show."""
    base = out_png[:-4] if out_png.lower().endswith(".png") else out_png
    # full dump is gzipped (can be 100s of MB at cohort scale); pandas reads .csv.gz transparently.
    full_path, act_path = base + "_predictions.csv.gz", base + "_actuals.csv"
    icd_of = dict(zip(grid["key"], grid["icd_codes"]))
    ind = grid["indication"].astype(str).to_numpy()
    hist_rate, hist_n = grid["hist_rate"].to_numpy(), grid["hist_n"].to_numpy()
    base_rate = grid["base"].to_numpy()
    keys = list(grid["key"])
    smat = np.vstack([m["score"] for m in mols]) if len(mols) >= 5 else None  # per-disease ref

    full_rows, act_rows = [], []
    for m in mols:
        score, pred = m["score"], m["pred"]
        smiles = "|".join(map(str, m.get("smiles", [])))
        rank, pct = _rank_pct(score)
        actual_by_key = {}
        if m["actuals"] is not None and not m["actuals"].empty:
            actual_by_key = dict(zip(m["actuals"]["key"], m["actuals"]["label"]))
        for i in range(len(grid)):
            lab = actual_by_key.get(keys[i])
            full_rows.append({
                "drug": m["name"], "seen": "seen" if not m.get("unseen", False) else "unseen",
                "indication": ind[i], "icd_codes": ";".join(map(str, icd_of[keys[i]])),
                "prob": round(float(pred[i]), 6), "score": round(float(score[i]), 6),
                "rank_metric": mode, "rank": int(rank[i]),
                "pctile_within_drug": round(float(pct[i]), 6),
                "disease_base_rate": round(float(base_rate[i]), 6),
                "hist_rate": round(float(hist_rate[i]), 6), "hist_n": int(hist_n[i]),
                "is_actual": lab is not None,
                "actual_label": "" if lab is None else ("approved" if int(lab) == 1 else "failed"),
                "smiles": smiles,
            })
        # ground-truth rows (mine these for case studies)
        for _, a in (m["actuals"].iterrows() if actual_by_key else []):
            j = next((k for k in range(len(keys)) if keys[k] == a["key"]), None)
            if j is None:
                continue
            appr = int(a["label"]) == 1
            pdis = (float((smat[:, j] <= score[j]).mean()) if smat is not None else float("nan"))
            act_rows.append({
                "drug": m["name"], "seen": "seen" if not m.get("unseen", False) else "unseen",
                "indication": str(a["indication"]), "icd_codes": ";".join(map(str, icd_of[keys[j]])),
                "outcome": "approved" if appr else "failed",
                "prob": round(float(pred[j]), 6), "score": round(float(score[j]), 6),
                "rank_metric": mode, "rank": int(rank[j]), "n_diseases": len(grid),
                "pctile_within_drug": round(float(pct[j]), 6),
                "pctile_within_disease": (round(pdis, 6) if pdis == pdis else ""),
                "disease_base_rate": round(float(base_rate[j]), 6),
                "hist_rate": round(float(hist_rate[j]), 6), "hist_n": int(hist_n[j]),
                "hit": bool(pct[j] > 0.5) if appr else bool(pct[j] < 0.5),
            })

    os.makedirs(os.path.dirname(full_path) or ".", exist_ok=True)
    pd.DataFrame(full_rows).to_csv(full_path, index=False, compression="gzip")
    print(f"wrote {full_path}  ({len(full_rows)} drug-disease rows)")
    if act_rows:
        adf = pd.DataFrame(act_rows).sort_values(["outcome", "pctile_within_drug"],
                                                 ascending=[True, False])
        adf.to_csv(act_path, index=False)
        n_hit = int(adf["hit"].sum())
        print(f"wrote {act_path}  ({len(adf)} ground-truth outcomes, {n_hit} on correct side of median)")


def _note(ax, note, loc=(0.99, 0.95), va="top"):
    if note:
        ax.text(loc[0], loc[1], note, transform=ax.transAxes, ha="right", va=va, fontsize=7,
                family="monospace", bbox=dict(boxstyle="round", fc="white", ec="#ccc", alpha=0.9))


def plot_eval(mols, grid, note, out):
    """Compact directional summary over a whole cohort (e.g. all test drugs): histogram of where
    real approvals vs failures fall within each drug's disease ranking, + the metric note."""
    appr, fail = _aggregate(mols, grid)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bins = np.linspace(0, 1, 21)
    if len(appr):
        ax.hist(appr, bins=bins, color=C_APPR, alpha=0.6, label=f"approvals (n={len(appr)})")
    if len(fail):
        ax.hist(fail, bins=bins, color=C_FAIL, alpha=0.6, label=f"failures (n={len(fail)})")
    ax.axvline(0.5, color="#444", ls="--", lw=1, label="median (0.5)")
    ax.set_xlim(0, 1)
    ax.set_xlabel("percentile of real outcome within the drug's disease ranking (1.0 = top)")
    ax.set_ylabel("# outcomes")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Directional check over all test drugs — approvals should sit right of 0.5",
                 fontsize=11, fontweight="bold", loc="left")
    _note(ax, note, loc=(0.99, 0.98))
    ax.grid(axis="y", color="#eee", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"\nwrote {out}")


def _xlabel(mode):
    return "predicted approval probability" if mode == "prob" else "lift over disease base rate (×)"


def plot_detailed(mols, grid, mode, out, note=None, top=3):
    """Two panels per molecule (strip + ranked curve) — for small runs."""
    n = len(mols)
    xmax = max(0.05, max(m["score"].max() for m in mols) * 1.05)
    fig, axes = plt.subplots(n, 2, figsize=(12, 2.7 * n), squeeze=False,
                             gridspec_kw={"width_ratios": [1.1, 1.0]})
    rng = np.random.default_rng(0)
    for r, m in enumerate(mols):
        score, actuals = m["score"], m["actuals"]
        k2s = dict(zip(grid["key"], score))
        ax, axc = axes[r, 0], axes[r, 1]
        ax.scatter(score, rng.uniform(-0.35, 0.35, len(score)), s=6, color=C_GRID, alpha=0.30,
                   linewidths=0, zorder=1)
        ax.axvline(np.median(score), color="#999", lw=1, ls="--", zorder=2)
        if mode == "lift":
            ax.axvline(1.0, color="#c98", lw=1, zorder=2)
        if actuals is not None and not actuals.empty:
            for _, a in actuals.iterrows():
                s = k2s.get(a["key"])
                if s is None:
                    continue
                y, c, mk = (0.6, C_APPR, "o") if a["label"] == 1 else (-0.6, C_FAIL, "X")
                ax.scatter(s, y, s=55, color=c, marker=mk, zorder=3,
                           edgecolors="white" if a["label"] == 1 else "none")
        ax.set_xlim(0, xmax)
        ax.set_ylim(-1, 1)
        ax.set_yticks([0.6, 0, -0.6])
        ax.set_yticklabels(["approved", "all diseases", "failed"], fontsize=8)
        ax.set_title(m["title"], fontsize=10, fontweight="bold", loc="left")
        if r == n - 1:
            ax.set_xlabel(_xlabel(mode))
        ax.grid(axis="x", color="#eee", lw=0.8)
        ax.set_axisbelow(True)

        order = np.argsort(-score)
        ys = score[order]
        xs = np.arange(len(ys)) / max(1, len(ys) - 1)
        axc.plot(xs, ys, color="#3c6ea5", lw=1.8)
        if actuals is not None and not actuals.empty:
            for _, a in actuals.iterrows():
                s = k2s.get(a["key"])
                if s is None:
                    continue
                axc.scatter(float((score > s).mean()), s, s=50, zorder=3,
                            color=C_APPR if a["label"] == 1 else C_FAIL,
                            marker="o" if a["label"] == 1 else "X",
                            edgecolors="white" if a["label"] == 1 else "none")
        for i in order[:top]:
            axc.annotate(grid.iloc[i]["indication"][:26], (0.0, score[i]), fontsize=7,
                         xytext=(4, 0), textcoords="offset points", va="center", color="#555")
        axc.set_xlim(-0.01, 1)
        axc.set_ylim(0, xmax)
        axc.set_title("ranked diseases (left = top proposal)", fontsize=9, loc="left")
        if r == n - 1:
            axc.set_xlabel("disease rank (fraction)")
        axc.grid(color="#eee", lw=0.8)
        axc.set_axisbelow(True)
    if note:
        fig.text(0.5, 0.005, note.replace("\n", "    "), ha="center", va="bottom", fontsize=7,
                 family="monospace", bbox=dict(boxstyle="round", fc="white", ec="#ccc", alpha=0.9))
    _finish(fig, mode, out)


def plot_wall(mols, grid, mode, out, note=None):
    """Compact fingerprint wall — one thin row per molecule, for large runs. Each row: grey bar =
    the 5th-95th pct of the molecule's disease-score landscape, '|' = its median, green ●/red ✕ =
    real approvals/failures."""
    appr_pct, fail_pct = _aggregate(mols, grid)
    n = len(mols)
    xmax = max(0.05, max(m["score"].max() for m in mols) * 1.05)
    fig = plt.figure(figsize=(9.5, 0.32 * n + 2.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, max(3, 0.32 * n)], hspace=0.12)
    axa, ax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    # aggregate: where real approvals vs failures fall in the score ranking, across all molecules
    bins = np.linspace(0, 1, 21)
    if len(appr_pct):
        axa.hist(appr_pct, bins=bins, color=C_APPR, alpha=0.6, label=f"approvals (n={len(appr_pct)})")
    if len(fail_pct):
        axa.hist(fail_pct, bins=bins, color=C_FAIL, alpha=0.6, label=f"failures (n={len(fail_pct)})")
    axa.set_xlim(0, 1)
    axa.set_xlabel("percentile of real outcome within the drug's disease ranking (1.0 = top)",
                   fontsize=8)
    axa.set_ylabel("# outcomes", fontsize=8)
    axa.legend(fontsize=8, frameon=False)
    axa.set_title("Aggregate: do real approvals rank above failures?", fontsize=10,
                  fontweight="bold", loc="left")
    axa.tick_params(labelsize=8)
    _note(axa, note)

    for r, m in enumerate(mols):
        y = n - 1 - r
        score = m["score"]
        lo, med, hi = np.percentile(score, [5, 50, 95])
        ax.plot([lo, hi], [y, y], color=C_GRID, lw=4, alpha=0.55, solid_capstyle="butt", zorder=1)
        ax.plot(med, y, marker="|", color="#888", ms=7, zorder=2)
        if m["actuals"] is not None and not m["actuals"].empty:
            k2s = dict(zip(grid["key"], score))
            for _, a in m["actuals"].iterrows():
                s = k2s.get(a["key"])
                if s is None:
                    continue
                ax.scatter(s, y, s=30, zorder=3, linewidths=0.5,
                           color=C_APPR if a["label"] == 1 else C_FAIL,
                           marker="o" if a["label"] == 1 else "X",
                           edgecolors="white" if a["label"] == 1 else "none")
    if mode == "lift":
        ax.axvline(1.0, color="#c98", lw=1, zorder=0)
    ax.set_yticks(range(n))
    ax.set_yticklabels([m["name"][:26] for m in mols][::-1], fontsize=6.5)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(0, xmax)
    ax.set_xlabel(_xlabel(mode))
    ax.grid(axis="x", color="#eee", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"Per-drug fingerprint — grey = disease landscape (5–95%), tick = median  "
                 f"({n} drugs)", fontsize=10, fontweight="bold", loc="left")
    _finish(fig, mode, out, tight=False)


def _finish(fig, mode, out, tight=True):
    if tight:
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.suptitle(f"Drug → disease proposals vs real outcomes  (ranked by {mode})",
                     fontsize=13, fontweight="bold", y=0.995)
    fig.legend(handles=[Line2D([0], [0], marker="o", color=C_APPR, lw=0, label="real approval"),
                        Line2D([0], [0], marker="X", color=C_FAIL, lw=0, label="real failure"),
                        Line2D([0], [0], marker="o", color=C_GRID, lw=0, label="untested disease")],
               loc="upper center", bbox_to_anchor=(0.5, 0.965 if tight else 1.0), ncol=3,
               frameon=False, fontsize=9)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"\nwrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drug", action="append", default=[], help="drug name or drugbank_id (repeatable)")
    ap.add_argument("--smiles", action="append", default=[], help="raw SMILES, proposals only (repeatable)")
    ap.add_argument("--rank", choices=["prob", "lift"], default="prob", help="ranking score")
    ap.add_argument("--eval-test", action="store_true",
                    help="directional metric over EVERY test drug (held-out outcomes), no per-drug wall")
    ap.add_argument("--n", type=int, default=DEFAULT_N, help="# default drugs when none given")
    ap.add_argument("--top", type=int, default=8, help="# proposed diseases to print per drug")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    art = load_predictor()
    df = pd.read_parquet(materialize(DATASETS["ours_di"]))
    grid = build_grid(df)
    base = grid["base"].to_numpy()
    score_smiles = make_scorer(art, grid)
    train_drugs = set(df[df["split"].isin(["train", "valid"])]["drugbank_id"])
    # repro/ artifacts keep their metrics in results/<name>_metrics.json rather than in the pickle
    roc = (art.get("metrics") or {}).get("roc_auc")
    roc_txt = f"{roc:.3f}" if roc is not None else "n/a"
    print(f"model_roc={roc_txt}  grid={len(grid)} diseases  rank={args.rank}")

    if args.eval_test:
        test = df[df["split"] == "test"]
        mols = []
        for dbid, g in test.groupby("drugbank_id"):
            sm = g.iloc[0]["smiles"]
            if not len(sm):
                continue
            actuals = pd.DataFrame({
                "indication": g["indication"].astype(str).values,
                "key": g["icd_codes"].map(_key).values,
                "label": g["label"].astype(int).values,
            }).drop_duplicates("key")
            mols.append({"name": str(g.iloc[0]["drug_name"]) or str(dbid),
                         "smiles": list(sm), "actuals": actuals,
                         "unseen": dbid not in train_drugs})
        for m in mols:
            m["pred"] = score_smiles(m["smiles"])
            m["score"] = _score(m["pred"], base, args.rank)
        n_out = sum(len(m["actuals"]) for m in mols)
        print(f"eval-test: {len(mols)} test drugs, {n_out} held-out drug-indication outcomes")
        note = report_directional(directional_metrics(mols, grid))
        note += "\n" + report_paired(paired_metrics(mols, grid))
        # default keeps the published path; --out relocates the whole eval-test output set
        eval_out = (args.out if args.out != OUT
                    else "figures/drug_disease_scan_testeval.png")
        plot_eval(mols, grid, note, eval_out)
        write_predictions(mols, grid, args.rank, eval_out)
        return

    queries = args.drug or ([] if args.smiles else select_default(df, args.n))
    mols = []
    for q in queries:
        res = molecule_from_drug(df, q, train_drugs)
        if res is None:
            continue
        name, smiles, unseen, actuals = res
        a, f = int((actuals["label"] == 1).sum()), int((actuals["label"] == 0).sum())
        mols.append({"name": name, "smiles": smiles, "actuals": actuals, "unseen": unseen,
                     "title": f"{name}  ({'unseen' if unseen else 'seen'}; {a} approved / {f} failed)"})
    for s in args.smiles:
        mols.append({"name": s[:26], "smiles": [s], "actuals": None, "unseen": True,
                     "title": f"SMILES: {s[:40]}"})

    if not mols:
        raise SystemExit("no molecules to scan")
    for m in mols:
        m["pred"] = score_smiles(m["smiles"])
        m["score"] = _score(m["pred"], base, args.rank)
        report(m["name"], grid, m["pred"], m["score"], args.rank, m["actuals"], args.top)

    appr_pct, fail_pct = _aggregate(mols, grid)
    if len(appr_pct):
        msg = f"\nAGGREGATE median percentile — approvals: {np.median(appr_pct)*100:.0f}% (n={len(appr_pct)})"
        if len(fail_pct):
            msg += f"  | failures: {np.median(fail_pct)*100:.0f}% (n={len(fail_pct)})"
        print(msg)

    note = None
    if len(appr_pct) or len(fail_pct):
        note = report_directional(directional_metrics(mols, grid))
        note += "\n" + report_paired(paired_metrics(mols, grid))
    (plot_detailed if len(mols) <= DETAIL_MAX else plot_wall)(
        mols, grid, args.rank, args.out, note=note)
    write_predictions(mols, grid, args.rank, args.out)


if __name__ == "__main__":
    main()
