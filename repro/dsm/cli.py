"""`python -m dsm` — the single entry point for running experiments.

    python -m dsm list                       # show the dataset + experiments
    python -m dsm materialize ours_di        # build the canonical example parquet
    python -m dsm run abl_mdtpa              # run one experiment -> runs/<name>/metrics.json
    python -m dsm run --all                  # run every experiment
    python -m dsm results                    # table of all metrics.json
    python -m dsm stratify                   # seen vs unseen drug breakdown
    python -m dsm ablation                   # the feature ablation table

Every experiment writes runs/<name>/{predictions.parquet, metrics.json} in one
standardized format. To add an experiment, edit `dsm/experiments.py` — no new code.
"""

from __future__ import annotations

import argparse
import logging

from . import ablation as ablation_mod
from . import stratify as stratify_mod
from .config import RUNS_DIR
from .experiments import DATASETS, EXPERIMENTS
from .run import collect_results, materialize_dataset, reeval_all, run_experiment

logger = logging.getLogger(__name__)


def cmd_list(args) -> None:
    print("datasets:")
    for name, spec in DATASETS.items():
        print(f"  {name:16s} drug_indication <= {spec.time_split_year}")
    print("\nexperiments:")
    for name, spec in EXPERIMENTS.items():
        print(f"  {name:22s} {spec.model:7s} {spec.dataset:16s} "
              f"pca={spec.pca} features={','.join(spec.features)}")


def cmd_materialize(args) -> None:
    path = materialize_dataset(args.dataset, force=args.force)
    print(f"materialized {args.dataset} -> {path}")


def cmd_run(args) -> None:
    if not args.all and args.experiment is None:
        raise SystemExit("give an experiment name or --all (see `dsm list`)")
    names = list(EXPERIMENTS) if args.all else [args.experiment]
    for name in names:
        payload = run_experiment(
            name, bootstrap_ci=args.bootstrap_ci, force_materialize=args.force_materialize,
        )
        o = payload["overall"]
        print(f"{name:22s} ROC-AUC={o['roc_auc']:.4f} PR-AUC={o['pr_auc']:.4f} "
              f"F1={o['f1']:.4f} (n={payload['n']})")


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

    fmt_all = [fmt_row(r) for r in rows]
    w = {c: max(len(c), *(len(f[c]) for f in fmt_all)) for c in cols}
    print("  ".join(c.ljust(w[c]) for c in cols))
    print("  ".join("-" * w[c] for c in cols))
    for r in sorted(rows, key=lambda r: (-(r.get("roc_auc") or 0.0), r.get("experiment", ""))):
        fr = fmt_row(r)
        print("  ".join(fr[c].ljust(w[c]) for c in cols))


def cmd_stratify(args) -> None:
    names = None if args.experiment is None else [args.experiment]
    records = stratify_mod.stratify_all(names, bootstrap_ci=args.bootstrap_ci)
    if not records:
        print("no predictions found — run an experiment first (see `dsm list`).")
        return
    stratify_mod.print_table(records)
    summary = RUNS_DIR / "stratified_summary.csv"
    stratify_mod.summary_frame(records).to_csv(summary, index=False)
    print(f"wrote {summary}")


def cmd_reeval(args) -> None:
    n_reg = reeval_all(bootstrap_ci=args.bootstrap_ci)
    print(f"reeval (bootstrap_ci={args.bootstrap_ci}, no retraining): "
          f"rewrote {n_reg} metrics.json.")


def cmd_ablation(args) -> None:
    records = ablation_mod.run_ablation(force=args.force)
    if not records:
        print("no ablation results produced.")
        return
    df = ablation_mod.summary_frame(records)
    ablation_mod.print_ablation(df)
    summary = RUNS_DIR / "ablation_summary.csv"
    df.to_csv(summary, index=False)
    print(f"\nwrote {summary}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dsm", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list the dataset and experiments").set_defaults(func=cmd_list)
    sub.add_parser("results", help="table of all runs/*/metrics.json").set_defaults(func=cmd_results)

    s = sub.add_parser("stratify", help="seen vs unseen drug breakdown of saved predictions")
    s.add_argument("experiment", nargs="?", help="one experiment, or omit for all (see `dsm list`)")
    s.add_argument("--bootstrap-ci", type=int, default=1000,
                   help="bootstrap resamples for 95%% CIs (0 = off)")
    s.set_defaults(func=cmd_stratify)

    a = sub.add_parser("ablation", help="feature ablation (xgb/ours_di) on seen vs unseen")
    a.add_argument("--force", action="store_true", help="retrain variants even if predictions exist")
    a.set_defaults(func=cmd_ablation)

    m = sub.add_parser("materialize", help="build the canonical example parquet")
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
