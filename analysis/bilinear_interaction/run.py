#!/usr/bin/env python3
"""Bilinear drug x disease interaction test — neural additive vs bilinear models.

Question: does explicitly learning drug-disease interactions add predictive
information beyond independently modelled drug and disease effects?

Four small PyTorch nets on the production 50-d feature groups (molecule PCA-50,
disease ICD-SVD-50; see data.py) and the existing temporal train/test split:

  drug_only     f_d(x_d)
  disease_only  f_s(x_s)
  additive      f_d(x_d) + f_s(x_s)
  bilinear      f_d(x_d) + f_s(x_s) + z_d^T W z_s      (W zero-init, 32x32)

For a given seed additive and bilinear start from identical weights and see
identical batches; the interaction term is the only difference. 5 seeds (init +
batch order); early stopping on the production stratified 10% inner-val.

    uv run --group analysis python analysis/bilinear_interaction/run.py [--smoke]

Unlike the post-hoc analyses this TRAINS models (no writes outside this dir).
Every metric is the mean over seeds; CIs are drug-cluster bootstrap (common.py),
one resample per replicate shared by all models, so bilinear - additive deltas
are paired. XGBoost numbers are only collected from existing files
(xgb_reference.py), never re-run.

Pre-registered decision rule: bilinear "meaningfully improves" prediction iff
the 95% CI of overall (subset=all) ΔROC-AUC (bilinear - additive) excludes 0.
Key secondary: Δ within-drug AUC — the only place a pure interaction can show,
since an additive model ranks a drug's indications by disease propensity alone.
The unseen-drug within-drug estimate (8 eligible drugs / 38 pairs) is
underpowered; read its CI, not its point estimate.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import cluster_bootstrap, cluster_bootstrap_rows, eligible, per_drug_stats, pooled_auc  # noqa: E402
import data as D  # noqa: E402
import models as M  # noqa: E402

PAIR = ("additive", "bilinear")


def train_all(data, args, log):
    """-> frame (example_id, drug, label, seen, '<kind>|<seed>' scores), training log rows."""
    frame = pd.DataFrame({"example_id": data["example_id"], "drug": data["drug"],
                          "label": data["y_test"], "seen": data["seen"]})
    tr = (data["Xd_inner"], data["Xs_inner"], data["y_inner"],
          data["Xd_val"], data["Xs_val"], data["y_val"])
    arch = dict(hidden=args.hidden, emb=args.emb, dropout=args.dropout)
    fit = dict(lr=args.lr, weight_decay=args.weight_decay, batch_size=args.batch_size,
               max_epochs=args.max_epochs, patience=args.patience, w_l2=args.w_l2,
               device=args.device)
    rows = []
    for seed in range(args.seeds):
        # sanity: same seed -> additive and bilinear identical at init
        a, b = (M.build_model(k, seed=seed, **arch) for k in PAIR)
        pa, pb = (M.predict_proba(m, data["Xd_test"], data["Xs_test"]) for m in (a, b))
        assert np.abs(pa - pb).max() < 1e-6, "bilinear != additive at init"
        for kind in M.KINDS:
            t = time.time()
            model, info = M.train_model(M.build_model(kind, seed=seed, **arch), *tr, seed=seed, **fit)
            frame[f"{kind}|{seed}"] = M.predict_proba(model, data["Xd_test"], data["Xs_test"],
                                                      device=args.device)
            rows.append({"model": kind, "seed": seed, **info, "secs": time.time() - t})
            log(f"  seed {seed} {kind:12s} best_epoch={info['best_epoch']:3d} "
                f"val_loss={info['best_val_loss']:.4f} test_roc={roc_auc_score(frame['label'], frame[f'{kind}|{seed}']):.4f}")
    return frame, pd.DataFrame(rows)


def evaluate(subset, frame, seeds, n_boot):
    """-> (result rows, delta rows) for one test subset."""
    cols = lambda m: [f"{m}|{s}" for s in seeds]  # noqa: E731
    a, b = PAIR

    def ofn(d):
        out = {}
        for m in M.KINDS:
            out[f"roc:{m}"] = np.mean([roc_auc_score(d["label"], d[c]) for c in cols(m)])
            out[f"pr:{m}"] = np.mean([average_precision_score(d["label"], d[c]) for c in cols(m)])
        out["d:roc_auc"] = out[f"roc:{b}"] - out[f"roc:{a}"]
        out["d:pr_auc"] = out[f"pr:{b}"] - out[f"pr:{a}"]
        return out

    op, oci = ofn(frame), cluster_bootstrap_rows(frame, ofn, n_boot=n_boot)

    el = eligible(frame)
    stats = per_drug_stats(el, [c for m in M.KINDS for c in cols(m)])
    wfn = lambda s: {**{f"w:{m}": np.mean([pooled_auc(s, c) for c in cols(m)]) for m in M.KINDS},  # noqa: E731
                     "d:within_auc": (np.mean([pooled_auc(s, c) for c in cols(b)])
                                      - np.mean([pooled_auc(s, c) for c in cols(a)]))}
    wp = wfn(stats)
    wci = cluster_bootstrap(stats, wfn, n_boot=n_boot) if len(stats) else {}

    base = dict(subset=subset, n_rows=len(frame), n_pos=int(frame["label"].sum()),
                n_drugs=frame["drug"].nunique(), n_drugs_eligible=len(stats),
                n_pairs=int(stats["pairs"].sum()) if len(stats) else 0)
    rows = []
    for m in M.KINDS:
        roc = [roc_auc_score(frame["label"], frame[c]) for c in cols(m)]
        pr = [average_precision_score(frame["label"], frame[c]) for c in cols(m)]
        wd = [pooled_auc(stats, c) for c in cols(m)] if len(stats) else [np.nan]
        ens = frame[cols(m)].mean(axis=1)
        rows.append({**base, "model": m,
                     "roc_auc": op[f"roc:{m}"], "roc_sd": np.std(roc, ddof=1) if len(roc) > 1 else 0.0,
                     "roc_lo": oci[f"roc:{m}"][0], "roc_hi": oci[f"roc:{m}"][1],
                     "pr_auc": op[f"pr:{m}"], "pr_sd": np.std(pr, ddof=1) if len(pr) > 1 else 0.0,
                     "pr_lo": oci[f"pr:{m}"][0], "pr_hi": oci[f"pr:{m}"][1],
                     "roc_ens": roc_auc_score(frame["label"], ens),
                     "pr_ens": average_precision_score(frame["label"], ens),
                     "within_auc": wp.get(f"w:{m}", np.nan),
                     "within_sd": np.std(wd, ddof=1) if len(wd) > 1 else 0.0,
                     "within_lo": wci.get(f"w:{m}", (np.nan,) * 2)[0],
                     "within_hi": wci.get(f"w:{m}", (np.nan,) * 2)[1]})

    # per-seed wins and per-drug wins (bilinear vs additive)
    per_seed = {
        "roc_auc": [roc_auc_score(frame["label"], frame[f"{b}|{s}"]) > roc_auc_score(frame["label"], frame[f"{a}|{s}"]) for s in seeds],
        "pr_auc": [average_precision_score(frame["label"], frame[f"{b}|{s}"]) > average_precision_score(frame["label"], frame[f"{a}|{s}"]) for s in seeds],
        "within_auc": [pooled_auc(stats, f"{b}|{s}") > pooled_auc(stats, f"{a}|{s}") for s in seeds] if len(stats) else [],
    }
    drug_auc = lambda m: np.mean([(stats[f"conc:{c}"] + .5 * stats[f"tie:{c}"]) / stats["pairs"]  # noqa: E731
                                  for c in cols(m)], axis=0)
    frac = float((drug_auc(b) > drug_auc(a)).mean()) if len(stats) else np.nan
    point = {"roc_auc": op["d:roc_auc"], "pr_auc": op["d:pr_auc"], "within_auc": wp["d:within_auc"]}
    ci = {"roc_auc": oci["d:roc_auc"], "pr_auc": oci["d:pr_auc"],
          "within_auc": wci.get("d:within_auc", (np.nan, np.nan))}
    drows = [{**base, "metric": k, "delta": point[k], "lo": ci[k][0], "hi": ci[k][1],
              "ci_excludes_0": bool(ci[k][0] > 0 or ci[k][1] < 0),
              "seeds_bilinear_gt_additive": int(sum(per_seed[k])), "n_seeds": len(seeds),
              "frac_drugs_bilinear_gt_additive": frac if k == "within_auc" else np.nan}
             for k in point]
    return rows, drows


def markdown_table(res, dres, xgb) -> str:
    f = lambda v, lo, hi: f"{v:.3f} [{lo:.3f}, {hi:.3f}]" if pd.notna(lo) else (f"{v:.3f}" if pd.notna(v) else "—")  # noqa: E731
    out = ["## Neural models (test set, mean over seeds; drug-cluster 95% CI)", "",
           "| subset | model | ROC-AUC | PR-AUC | within-drug AUC |", "|---|---|---|---|---|"]
    for _, r in res.iterrows():
        out.append(f"| {r.subset} | {r.model} | {f(r.roc_auc, r.roc_lo, r.roc_hi)} ± {r.roc_sd:.3f} "
                   f"| {f(r.pr_auc, r.pr_lo, r.pr_hi)} ± {r.pr_sd:.3f} | {f(r.within_auc, r.within_lo, r.within_hi)} |")
    out += ["", "## Bilinear − additive (paired drug-cluster bootstrap)", "",
            "| subset | metric | Δ [95% CI] | CI excludes 0 | seeds bilinear > additive |",
            "|---|---|---|---|---|"]
    for _, r in dres.iterrows():
        out.append(f"| {r.subset} | {r.metric} | {f(r.delta, r.lo, r.hi)} | {r.ci_excludes_0} "
                   f"| {r.seeds_bilinear_gt_additive}/{r.n_seeds} |")
    if xgb is not None:
        out += ["", "## Existing XGBoost results (reported as-is, not re-run)", "",
                "| source | model | subset | metric | value [95% CI] |", "|---|---|---|---|---|"]
        for _, r in xgb.iterrows():
            out.append(f"| {r.source} | {r.model} | {r.subset} | {r.metric} | {f(r.value, r.lo, r.hi)} |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--emb", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--w-l2", type=float, default=0.0, help="extra L2 on W (bilinear only)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--smoke", action="store_true", help="2 seeds, 30 epochs, 50 boots -> *_smoke.*")
    ap.add_argument("--rebuild-features", action="store_true")
    ap.add_argument("--tag", default="", help="output suffix for sensitivity runs, e.g. wl2_1e-2")
    args = ap.parse_args()
    if args.smoke:
        args.seeds, args.max_epochs, args.n_boot = 2, 30, 50
    sfx = ("_smoke" if args.smoke else "") + (f"_{args.tag}" if args.tag else "")
    log_lines: list[str] = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    t0 = time.time()
    log(f"args: {vars(args)}")
    data = D.load(rebuild=args.rebuild_features)
    D.check_alignment(data)
    assert data["Xd_test"].shape == (2637, D.K) and data["Xs_test"].shape == (2637, D.K)
    assert (int(data["seen"].sum()), int((~data["seen"]).sum())) == (2270, 367)
    log(f"features from {data['feature_source']}: inner={len(data['y_inner'])} "
        f"val={len(data['y_val'])} test={len(data['y_test'])}")

    frame, tlog = train_all(data, args, log)
    seeds = list(range(args.seeds))
    log(f"training done ({time.time() - t0:.0f}s); bootstrapping...")

    rows, drows = [], []
    for name, sub in (("all", frame), ("seen", frame[frame["seen"]]), ("unseen", frame[~frame["seen"]])):
        r, d = evaluate(name, sub.reset_index(drop=True), seeds, args.n_boot)
        rows += r
        drows += d
    res, dres = pd.DataFrame(rows), pd.DataFrame(drows)
    drug_only = res[res["model"] == "drug_only"]["within_auc"].dropna()
    assert np.allclose(drug_only, 0.5), "drug-only within-drug AUC must be 0.5 (all ties)"

    preds = frame.melt(id_vars=["example_id", "drug", "label", "seen"], var_name="key", value_name="score")
    preds[["model", "seed"]] = preds["key"].str.split("|", expand=True)
    preds = preds.drop(columns="key").astype({"seed": int})

    try:
        import xgb_reference
        xgb = xgb_reference.collect()
    except Exception as e:  # reference numbers are optional context
        log(f"xgb reference unavailable: {e}")
        xgb = None

    res.to_csv(HERE / f"results{sfx}.csv", index=False)
    dres.to_csv(HERE / f"deltas{sfx}.csv", index=False)
    tlog.to_csv(HERE / f"training_log{sfx}.csv", index=False)
    preds.to_parquet(HERE / f"predictions{sfx}.parquet", index=False)
    if xgb is not None:
        xgb.to_csv(HERE / "xgb_reference.csv", index=False)
    (HERE / f"results_table{sfx}.md").write_text(markdown_table(res, dres, xgb))
    import plots
    plots.plot_curves(preds, res, dres, HERE / f"roc_pr{sfx}")

    pd.set_option("display.width", 220)
    show = ["subset", "model", "roc_auc", "roc_sd", "pr_auc", "pr_sd", "within_auc", "within_lo", "within_hi"]
    log(res[show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    log("")
    log(dres[["subset", "metric", "delta", "lo", "hi", "ci_excludes_0", "seeds_bilinear_gt_additive",
              "frac_drugs_bilinear_gt_additive"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    primary = dres[(dres["subset"] == "all") & (dres["metric"] == "roc_auc")].iloc[0]
    log(f"\nPRIMARY (all, ΔROC-AUC bilinear-additive): {primary.delta:+.4f} "
        f"[{primary.lo:+.4f}, {primary.hi:+.4f}] -> "
        f"{'meaningful improvement' if primary.lo > 0 else 'no statistically meaningful improvement'}")
    log(f"done in {time.time() - t0:.0f}s")
    (HERE / f"run{sfx}.log").write_text("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
