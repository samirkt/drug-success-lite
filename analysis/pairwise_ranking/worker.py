"""Train one model family in its own process and dump test scores.

    python worker.py xgb|mlp [--smoke] [--lam L] [--seeds 0 1 2 ...] [--lam-grid 0.3 1 3]

xgboost and torch segfault when imported into one process here, so run.py
spawns this once per family. Writes scores_<family>[_smoke].npz (one array per
"<config>_s<seed>" over the aligned test rows) and log_<family>[_smoke].csv.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=["xgb", "mlp"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--lam-grid", type=float, nargs="+", default=[0.3, 1.0, 3.0])
    a = ap.parse_args()
    sfx = "_smoke" if a.smoke else ""
    d = D.load()
    scores, log = {}, []

    if a.family == "xgb":
        from xgb_models import fit_xgb_clf, fit_xgb_rank
        jobs = [("xgb_clf", fit_xgb_clf), ("xgb_rank", fit_xgb_rank)]
        for cfg, fn in jobs:
            for s in a.seeds:
                predict, info = fn(d, s)
                scores[f"{cfg}_s{s}"] = np.asarray(predict(d["X_test"]), dtype=float)
                log.append({"config": cfg, "seed": s, **info})
                print(cfg, s, info, flush=True)
    else:
        from mlp_models import fit_mlp
        kw = dict(max_epochs=15) if a.smoke else {}
        lam_rows = []
        for lam in a.lam_grid:  # lam picked on val within-drug AUC, seed 0 only
            _, info = fit_mlp(d, "combo", a.seeds[0], lam=lam, **kw)
            lam_rows.append({"lam": lam, **info})
            print("lam", lam, info, flush=True)
        lam_df = pd.DataFrame(lam_rows)
        lam_df.to_csv(HERE / f"lambda_selection{sfx}.csv", index=False)
        lam = float(lam_df.loc[lam_df["val_within_auc"].idxmax(), "lam"])
        print("chosen lam", lam, flush=True)
        for kind in ("bce", "pair", "combo"):
            for s in a.seeds:
                predict, info = fit_mlp(d, kind, s, lam=lam, **kw)
                scores[f"mlp_{kind}_s{s}"] = np.asarray(predict(d["Xs_test"]), dtype=float)
                log.append({"config": f"mlp_{kind}", "seed": s, "lam": lam if kind == "combo" else np.nan, **info})
                print(kind, s, info, flush=True)

    np.savez(HERE / f"scores_{a.family}{sfx}.npz", **scores)
    pd.DataFrame(log).to_csv(HERE / f"log_{a.family}{sfx}.csv", index=False)


if __name__ == "__main__":
    main()
