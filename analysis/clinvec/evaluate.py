"""Step 5: compare ClinVec runs to the abl_md baseline on identical test rows.

Baseline = runs/abl_md/predictions.parquet (unchanged). Populations:
  covered : test rows with >=1 exactly-matched ICD code (common subset; both models scored here)
  full    : all 2,637 test rows (clinvec_full uses its missing-feature strategy)
Metrics: overall ROC/PR-AUC (dsm.evaluate.metrics, 1000-row bootstrap CI as in the baseline's
metrics.json), within-drug pooled AUROC and top-1 (analysis/common.py, drug-cluster bootstrap,
eligibility recomputed on the population). Deltas are paired (one drug resample serves both models).

    uv run python analysis/clinvec/evaluate.py [seed] [abl_md|baseline_replica|icd_do] [clinvec_|clinvec_do_]

`baseline_replica` = the same recipe re-fit by this script's environment/seed (run.py --check-baseline),
since the stored abl_md predictions do not reproduce bit-for-bit (see README).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1]))
from clinvec_lookup import DATASET, load_clinvec, pooled  # noqa: E402
from common import (cluster_bootstrap, cluster_bootstrap_rows, eligible, load_preds,  # noqa: E402
                    per_drug_stats, pooled_auc)
from dsm.evaluate import metrics  # noqa: E402

BASE = sys.argv[2] if len(sys.argv) > 2 else "abl_md"
PRE = sys.argv[3] if len(sys.argv) > 3 else "clinvec_"      # "clinvec_do_" for the disease-only pair


def load(seed):
    df = load_preds(["abl_md"])
    if BASE != "abl_md":
        p = pd.read_parquet(HERE / "predictions" / f"{BASE}_s{seed}.parquet").set_index("example_id")
        df[BASE] = df["example_id"].map(p["y_proba"])
    for name in (PRE + "full", PRE + "covered"):
        p = pd.read_parquet(HERE / "predictions" / f"{name}_s{seed}.parquet").set_index("example_id")
        df[name] = df["example_id"].map(p["y_proba"])           # NaN where the variant doesn't predict
    test = pd.read_parquet(DATASET)
    test = test[test.split == "test"].reset_index(drop=True)
    assert (test["example_id"].astype(str).to_numpy() == df["example_id"].to_numpy()).all()
    _, covered = pooled(test, *load_clinvec())
    df["covered"] = covered
    return df


def compare(df, pop, other, label):
    d = df if pop == "full" else df[df.covered]
    d = d.dropna(subset=[other]).reset_index(drop=True)
    cols = [BASE, other]
    y = d.label.to_numpy()
    rows = []
    for c in cols:
        m = metrics(y, d[c].to_numpy(), bootstrap_ci=1000)
        rows.append({"model": c, "roc_auc": m["roc_auc"], "roc_lo": m["roc_auc_lo"], "roc_hi": m["roc_auc_hi"],
                     "pr_auc": m["pr_auc"], "pr_lo": m["pr_auc_lo"], "pr_hi": m["pr_auc_hi"]})
    res = pd.DataFrame(rows)
    stats = per_drug_stats(eligible(d), cols)

    def sfn(s):
        o = {}
        for c in cols:
            o[f"wd:{c}"] = pooled_auc(s, c); o[f"top1:{c}"] = float(s[f"hit:{c}"].mean())
        o["wd:delta"] = o[f"wd:{other}"] - o[f"wd:{BASE}"]; o["top1:delta"] = o[f"top1:{other}"] - o[f"top1:{BASE}"]
        o["random"] = float(s["random_hit"].mean())
        return o
    pt, ci = sfn(stats), cluster_bootstrap(stats, sfn)

    def gfn(x):
        try:
            return {"roc:delta": roc_auc_score(x.label, x[other]) - roc_auc_score(x.label, x[BASE]),
                    "pr:delta": average_precision_score(x.label, x[other]) - average_precision_score(x.label, x[BASE])}
        except ValueError:
            return {"roc:delta": np.nan, "pr:delta": np.nan}
    gpt, gci = gfn(d), cluster_bootstrap_rows(d, gfn)

    out = {"comparison": label, "population": pop, "n_rows": len(d), "n_pos": int(y.sum()),
           "n_drugs": int(d.drug.nunique()), "n_eligible_drugs": len(stats), "n_within_pairs": int(stats.pairs.sum()),
           "random_top1": pt["random"]}
    for c, tag in ((BASE, "base"), (other, "clinvec")):
        r = res[res.model == c].iloc[0]
        out.update({f"{tag}_roc": r.roc_auc, f"{tag}_roc_ci": f"[{r.roc_lo:.3f},{r.roc_hi:.3f}]",
                    f"{tag}_pr": r.pr_auc, f"{tag}_pr_ci": f"[{r.pr_lo:.3f},{r.pr_hi:.3f}]",
                    f"{tag}_wd_auc": pt[f"wd:{c}"], f"{tag}_wd_ci": f"[{ci[f'wd:{c}'][0]:.3f},{ci[f'wd:{c}'][1]:.3f}]",
                    f"{tag}_top1": pt[f"top1:{c}"], f"{tag}_top1_ci": f"[{ci[f'top1:{c}'][0]:.3f},{ci[f'top1:{c}'][1]:.3f}]"})
    for k, v, (lo, hi) in (("d_roc", gpt["roc:delta"], gci["roc:delta"]), ("d_pr", gpt["pr:delta"], gci["pr:delta"]),
                           ("d_wd_auc", pt["wd:delta"], ci["wd:delta"]), ("d_top1", pt["top1:delta"], ci["top1:delta"])):
        out[k] = v; out[k + "_ci"] = f"[{lo:+.3f},{hi:+.3f}]"
    return out


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    df = load(seed)
    rows = [compare(df, "covered", PRE + "full", "A: covered subset | train=all rows, missing-feature strategy"),
            compare(df, "covered", PRE + "covered", "A': covered subset | train=covered rows only"),
            compare(df, "full", PRE + "full", "B: full cohort | missing-feature strategy")]
    res = pd.DataFrame(rows)
    res.to_csv(HERE / f"results_{BASE}_{PRE}s{seed}.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.T.to_string())


if __name__ == "__main__":
    main()
