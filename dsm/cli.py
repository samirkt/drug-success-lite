"""`python -m dsm` — the single entry point for running experiments.

    python -m dsm list                       # show datasets + experiments
    python -m dsm materialize ours_di        # build a canonical example parquet
    python -m dsm run xgb_di_2019            # run one experiment -> runs/<name>/metrics.json
    python -m dsm run hint_bench_p1_repro --epochs 5
    python -m dsm run --all                  # run every experiment
    python -m dsm results                    # table of all metrics.json
    python -m dsm stratify                    # seen vs unseen drug breakdown
    python -m dsm ablation                    # single-group feature ablation

Every experiment writes runs/<name>/{predictions.parquet, metrics.json} in one
standardized format, whether the model is xgb/logreg (in-process) or HINT (shelled
into hint/'s venv). To add an experiment, edit `dsm/experiments.py` — no new code.
"""

from __future__ import annotations

import argparse
import logging

from . import ablation as ablation_mod
from . import plots as plots_mod
from . import stratify as stratify_mod
from .experiments import DATASETS, EXPERIMENTS
from .run import collect_results, materialize_dataset, reeval_all, run_experiment

logger = logging.getLogger(__name__)


def cmd_list(args) -> None:
    print("datasets:")
    for name, spec in DATASETS.items():
        extra = spec.phase_stem or f"{spec.granularity} <= {spec.time_split_year}"
        print(f"  {name:16s} {spec.kind:14s} {extra}")
    print("\nexperiments:")
    for name, spec in EXPERIMENTS.items():
        src = spec.dataset or f"native:{spec.native_benchmark}"
        print(f"  {name:22s} {spec.model:7s} {src:16s} features={','.join(spec.features)}")


def cmd_materialize(args) -> None:
    path = materialize_dataset(args.dataset, force=args.force)
    print(f"materialized {args.dataset} -> {path}")


def cmd_run(args) -> None:
    names = list(EXPERIMENTS) if args.all else [args.experiment]
    if not args.all and args.experiment is None:
        raise SystemExit("give an experiment name or --all (see `dsm list`)")
    for name in names:
        payload = run_experiment(
            name, epochs=args.epochs, bootstrap_ci=args.bootstrap_ci,
            force_materialize=args.force_materialize,
        )
        o = payload["overall"]
        print(f"{name:22s} ROC-AUC={o['roc_auc']:.4f} PR-AUC={o['pr_auc']:.4f} "
              f"F1={o['f1']:.4f} (n={payload['n']})")


# dataset -> display group, in print order. Anything unmatched falls in "Other".
_RESULT_GROUPS = ["HINT benchmark", "Drug-indication (ours_di)", "Trial (ours_trial)", "Other"]

# The curated headline cells for the paper, in presentation order (`dsm results --first-class`).
# Names match the `experiment` field from collect_results (embed_swap rows are `f"{model}_{target}"`).
_FIRST_CLASS = [
    # HINT benchmark p1-3: HINT vs the two embedding-swap XGB controls (PCA-50 / HINT-emb).
    "hint_bench_p1", "xgb_pca50_p1", "xgb_hint_emb_p1",
    "hint_bench_p2", "xgb_pca50_p2", "xgb_hint_emb_p2",
    "hint_bench_p3", "xgb_pca50_p3", "xgb_hint_emb_p3",
    # Drug-indication: HINT (class-imbalance handled) vs md / mdt / mdg / mdtp XGB controls.
    # md = molecule+disease; t = old feature-wise target; g = target_genes multi-hot; p = pathway.
    "hint_di_2019",
    "xgb_pca50_di", "xgb_hint_emb_di",
    "xgb_pca50_mdt_di", "xgb_hint_emb_mdt_di",
    "xgb_pca50_mdg_di", "xgb_hint_emb_mdg_di",
    "xgb_pca50_mdtp_di", "xgb_hint_emb_mdtp_di",
]


def _result_group(dataset: str) -> str:
    d = dataset or ""
    if d.startswith("hint_p") or d.startswith("native:phase"):
        return "HINT benchmark"
    if d == "ours_di":
        return "Drug-indication (ours_di)"
    if d == "ours_trial":
        return "Trial (ours_trial)"
    return "Other"


def cmd_results(args) -> None:
    rows = collect_results()
    if not rows:
        print("no results yet — run an experiment first (see `dsm list`).")
        return
    cols = ["experiment", "model", "dataset", "n", "n_pos", "roc_auc", "pr_auc", "f1"]
    _ci_cols = {"roc_auc", "pr_auc", "f1"}

    def fmt_row(r: dict) -> dict:
        out = {}
        for c in cols:
            v = r.get(c)
            if c in _ci_cols and isinstance(v, float) and v == v:
                lo, hi = r.get(f"{c}_lo"), r.get(f"{c}_hi")
                if isinstance(lo, float) and lo == lo and isinstance(hi, float) and hi == hi:
                    out[c] = f"{v:.4f} [{lo:.4f}, {hi:.4f}]"
                else:
                    out[c] = f"{v:.4f}"
            else:
                out[c] = (f"{v:.4f}" if isinstance(v, float) and v == v
                          else ("" if v is None else str(v)))
        return out

    # --first-class: only the curated headline cells, in fixed paper order (no grouping/sorting).
    if getattr(args, "first_class", False):
        order = {name: i for i, name in enumerate(_FIRST_CLASS)}
        rows = sorted((r for r in rows if r["experiment"] in order),
                      key=lambda r: order[r["experiment"]])
        if not rows:
            print("no first-class results yet — run the HINT experiments and "
                  "`python -m dsm.embed_swap` (see the plan).")
            return
        fmt_all = [fmt_row(r) for r in rows]
        w = {c: max(len(c), *(len(f[c]) for f in fmt_all)) for c in cols}
        print("=== First-class results ===")
        print("  ".join(c.ljust(w[c]) for c in cols))
        print("  ".join("-" * w[c] for c in cols))
        for fr in fmt_all:
            print("  ".join(fr[c].ljust(w[c]) for c in cols))
        p = plots_mod.plot_results(rows, stratify_mod.RUNS_DIR / "results_first_class.png",
                                   title="First-class results — ROC-AUC")
        if p:
            print(f"\nwrote {p}")
        return

    # Global column widths so the per-dataset tables line up with each other.
    fmt_all = [fmt_row(r) for r in rows]
    w = {c: max(len(c), *(len(f[c]) for f in fmt_all)) for c in cols}

    grouped: dict[str, list[dict]] = {}
    for r in rows:
        grouped.setdefault(_result_group(r["dataset"]), []).append(r)

    first = True
    ordered: list[dict] = []
    for group in _RESULT_GROUPS:
        group_rows = grouped.get(group)
        if not group_rows:
            continue
        if not first:
            print()
        print(f"=== {group} ===")
        print("  ".join(c.ljust(w[c]) for c in cols))
        print("  ".join("-" * w[c] for c in cols))
        for r in sorted(group_rows, key=lambda r: (-(r.get("roc_auc") or 0.0), r.get("experiment", ""))):
            fr = fmt_row(r)
            print("  ".join(fr[c].ljust(w[c]) for c in cols))
            ordered.append(r)
        first = False

    p = plots_mod.plot_results(ordered, stratify_mod.RUNS_DIR / "results.png")
    if p:
        print(f"\nwrote {p}")


def cmd_stratify(args) -> None:
    n_boot = args.bootstrap_ci
    if args.first_class:
        # Curated headline cells (full sweep, then filter+order); a view — don't clobber the CSV.
        records = stratify_mod.stratify_all(None, bootstrap_ci=n_boot)
        order = {name: i for i, name in enumerate(_FIRST_CLASS)}
        records = sorted((r for r in records if r["experiment"] in order),
                         key=lambda r: order[r["experiment"]])
    else:
        names = None if args.experiment is None else [args.experiment]
        records = stratify_mod.stratify_all(names, bootstrap_ci=n_boot)
    if not records:
        print("no predictions found — run an experiment first (see `dsm list`).")
        return
    stratify_mod.print_table(records)
    suffix = "_first_class" if args.first_class else ""
    p = plots_mod.plot_stratify(records, stratify_mod.RUNS_DIR / f"stratified{suffix}.png")
    if p:
        print(f"wrote {p}")
    if not args.first_class:
        summary = stratify_mod.RUNS_DIR / "stratified_summary.csv"
        stratify_mod.summary_frame(records).to_csv(summary, index=False)
        print(f"wrote {summary}")


def cmd_reeval(args) -> None:
    n_reg, n_embed = reeval_all(bootstrap_ci=args.bootstrap_ci)
    print(f"reeval (bootstrap_ci={args.bootstrap_ci}, no retraining): "
          f"rewrote {n_reg} metrics.json + {n_embed} embed_swap_summary rows.")


def cmd_ablation(args) -> None:
    records = ablation_mod.run_ablation(force=args.force, model=args.model)
    if not records:
        print("no ablation results produced.")
        return
    df = ablation_mod.summary_frame(records)
    ablation_mod.print_ablation(df)
    summary = stratify_mod.RUNS_DIR / ablation_mod.summary_name(args.model)
    df.to_csv(summary, index=False)
    print(f"\nwrote {summary}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dsm", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list datasets and experiments").set_defaults(func=cmd_list)
    rp = sub.add_parser("results", help="table of all runs/*/metrics.json")
    rp.add_argument("--first-class", action="store_true",
                    help="only the curated headline cells, in paper order")
    rp.set_defaults(func=cmd_results)

    s = sub.add_parser("stratify", help="seen vs unseen drug breakdown of saved predictions")
    s.add_argument("experiment", nargs="?", help="one experiment, or omit for all (see `dsm list`)")
    s.add_argument("--first-class", action="store_true",
                   help="only the curated headline cells, in paper order")
    s.add_argument("--bootstrap-ci", type=int, default=1000,
                   help="bootstrap resamples for 95%% CIs (0 = off)")
    s.set_defaults(func=cmd_stratify)

    a = sub.add_parser("ablation", help="single-group feature ablation (xgb/ours_di) on seen vs unseen")
    a.add_argument("--force", action="store_true", help="retrain variants even if predictions exist")
    a.add_argument("--model", default="xgb", choices=["xgb", "rf", "logreg"],
                   help="which model's ablation family (non-xgb writes ablation_summary_<model>.csv)")
    a.set_defaults(func=cmd_ablation)

    m = sub.add_parser("materialize", help="build a canonical example parquet")
    m.add_argument("dataset", help="dataset name (see `dsm list`)")
    m.add_argument("--force", action="store_true", help="rebuild even if it exists")
    m.set_defaults(func=cmd_materialize)

    e = sub.add_parser("reeval", help="recompute metrics+CIs from saved predictions (no retraining)")
    e.add_argument("--bootstrap-ci", type=int, default=1000,
                   help="bootstrap resamples for 95%% CIs (0 = off)")
    e.set_defaults(func=cmd_reeval)

    r = sub.add_parser("run", help="run an experiment (or --all)")
    r.add_argument("experiment", nargs="?", help="experiment name (see `dsm list`)")
    r.add_argument("--all", action="store_true", help="run every experiment")
    r.add_argument("--epochs", type=int, default=None, help="override HINT epochs")
    r.add_argument("--bootstrap-ci", type=int, default=1000,
                   help="bootstrap resamples for 95%% CIs (0 = off)")
    r.add_argument("--force-materialize", action="store_true",
                   help="rebuild the dataset parquet before running")
    r.set_defaults(func=cmd_run)
    return p


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
