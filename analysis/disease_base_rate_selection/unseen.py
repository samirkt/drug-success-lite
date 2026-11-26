#!/usr/bin/env python3
"""run.py restricted to purely unseen drugs: neither the drug ID nor its molecule occurs in the training rows.

Molecule identity = the model's own molecule input, the Morgan fingerprint (`molecule_fp` in repro/data). An unseen ID
is not enough: 452 fingerprints are shared by 2-6 drug IDs (1,000 drugs: brand/code names, salts, stereoisomers), so a
drug held out by ID can present the model with an input identical to a training drug.
  * temporal - training = repro train + validation (starts <= 2019); repro test rows align 1:1 with runs/ predictions
               (asserted). Groups: purely unseen; unseen ID but molecule in training; seen ID.
  * cv       - per repeat x fold, a held-out drug is purely unseen if its fingerprint is absent from that fold's training
               rows (its ID always is: folds are drug-grouped). Per-drug hits are averaged over the repeats in which it
               is purely unseen. The complement is reported for contrast.
Same selectors, tie-averaged top-1 and drug-cluster bootstrap as run.py.

    uv run python analysis/disease_base_rate_selection/unseen.py
"""
from __future__ import annotations

import pandas as pd

import run as R

REPRO = R.HERE.parent.parent / "repro" / "data"


def fingerprints(*splits: str) -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(REPRO / f"{s}.parquet", columns=["candidate_id", "label", "molecule_fp"])
                    for s in splits], ignore_index=True)
    df["fp"] = df["molecule_fp"].map(lambda b: bytes(b).hex())  # hex: pandas drops trailing NUL bytes
    df["drug"] = df["candidate_id"].astype(str).str.split("__").str[0]
    assert (df.groupby("drug")["fp"].nunique() == 1).all(), "a drug has more than one fingerprint"
    return df


def temporal_groups(scored: pd.DataFrame) -> dict:
    train, test = fingerprints("train", "validation"), fingerprints("test")
    assert (test["candidate_id"].str.split("__", n=1).str[1].to_numpy()
            == scored["example_id"].str.split("__", n=1).str[1].to_numpy()).all()
    assert (test["label"].astype(int).to_numpy() == scored["label"].to_numpy()).all()
    id_seen = test["drug"].isin(set(train["drug"])).to_numpy()
    mol_seen = test["fp"].isin(set(train["fp"])).to_numpy()
    assert not (id_seen & ~mol_seen).any()
    return {"purely unseen": scored[~id_seen & ~mol_seen],
            "unseen ID, molecule in training": scored[~id_seen & mol_seen],
            "seen ID": scored[id_seen]}


def cv_groups(oof: pd.DataFrame, scored: pd.DataFrame) -> dict:
    fp = fingerprints("train", "validation", "test").set_index("candidate_id")["fp"]
    o = oof.assign(fp=oof["candidate_id"].map(fp))
    assert o["fp"].notna().all()
    seen = {}
    for (r, k), te in o.groupby(["repeat", "fold_unseen"]):
        train_fps = set(o.loc[(o["repeat"] == r) & (o["fold_unseen"] != k), "fp"])
        seen.update(zip(zip([r] * len(te), te["candidate_id"]), te["fp"].isin(train_fps)))
    mol_seen = pd.Series([seen[(r, c)] for r, c in zip(scored["repeat"], scored["candidate_id"])], index=scored.index)
    return {"purely unseen": scored[~mol_seen], "unseen ID, molecule in training": scored[mol_seen]}


def stats_for(sub: pd.DataFrame) -> pd.DataFrame:
    if "repeat" not in sub:
        return R.per_drug_hits(sub, R.COLS)
    per = [R.per_drug_hits(g, R.COLS) for _, g in sub.groupby("repeat")]
    return pd.concat(per).groupby("drug", as_index=False).mean()


def main() -> None:
    _, t_scored = R.temporal()
    oof = pd.read_parquet(R.OOF).rename(columns={v: k for k, v in R.CV_COLS.items()})
    oof["label"] = oof["label"].astype(int)
    oof["cat"] = oof["key"].str.split(";").map(R.cat_key)
    parts = []
    for (r, k), te in oof.groupby(["repeat", "fold_unseen"]):
        parts.append(R.add_base_rates(te, oof[(oof["repeat"] == r) & (oof["fold_unseen"] != k)]))
    c_scored = pd.concat(parts)
    c_scored = c_scored[c_scored["mixed"] == 1]
    assert R.per_drug_hits(c_scored[c_scored["repeat"] == 0], R.COLS).shape[0] == 711

    rows = []
    for setting, groups in (("temporal test", temporal_groups(t_scored)),
                            ("cross-validation", cv_groups(oof, c_scored))):
        for name, sub in groups.items():
            st = stats_for(sub)
            if len(st) < 2:
                print(f"{setting} / {name}: {len(st)} eligible drugs, skipped")
                continue
            print(f"{setting} / {name}: {len(st)} eligible drugs")
            rows.append(R.summarise(st, setting).assign(drug_group=name))
    res = pd.concat(rows)
    res.to_csv(R.HERE / "results_unseen.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["setting", "drug_group", "selector", "n_drugs", "top1_hit_rate", "lo", "hi",
            "delta_full_minus", "delta_full_lo", "delta_full_hi", "delta_md_minus", "delta_md_lo", "delta_md_hi"]
    print(res[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
