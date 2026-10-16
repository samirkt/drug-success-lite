"""Per-program forecasts, rank correlations, top/bottom-20% overlaps and consensus programs.

    python analysis/ongoing_overlap/run_consensus.py

Writes results/forecasts.csv, results/consensus_programs.csv and results/consensus_report.md.
Forecasters: Drug-Disease Model, Opus 5.5, Sol 5.6 (ChemAP is added as a non-LLM comparator). A forecaster's
'top 20%' is its highest-scored fifth of the programs (bottom 20% the lowest fifth); ties in the LLMs'
scores are broken at random, so sizes are exactly 20% and set overlaps are averaged over 200 random
tie-breaks. The program lists use one fixed tie-break (seed 0) so they are reproducible.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE.parents[1] / "src"))
from config import TIME_SPLIT_YEAR  # noqa: E402
from data import flat_icd  # noqa: E402

LABELS = {"model": "Drug-Disease Model", "claude": "Opus 5.5", "chatgpt": "Sol 5.6", "chemap": "ChemAP"}
LLMS = ("claude", "chatgpt")
FILES = {"claude": "claude_opus5.5_output.csv", "chatgpt": "openai_sol5.6_output.csv"}   # Gemini is not part of this analysis
ADDED = {"claude": "2026-10-01 23:40", "chatgpt": "2026-10-01 23:41"}   # when the author saved each file into the project
FRAC, DRAWS = 0.20, 200



def outcols(df):
    """Column headers in the written files use the LLM versions instead of the vendor names."""
    return df.rename(columns=lambda c: c.replace("claude", "opus_5_5").replace("chatgpt", "sol_5_6").replace("openai", "sol_5_6"))

def load() -> pd.DataFrame:
    df = pd.read_csv(HERE / "candidates.csv").rename(columns={"drug_name_raw": "drug", "indication": "disease",
                                                              "ours_prob": "model_prob", "chemap_prob": "chemap_prob"})
    for m, f in FILES.items():
        r = pd.read_csv(HERE / "llm_outputs" / f).rename(columns={"prob": f"{m}_prob", "rationale": f"{m}_rationale"})
        assert r["candidate_id"].is_unique and set(df["candidate_id"]) <= set(r["candidate_id"]), f
        df = df.merge(r, on="candidate_id", validate="1:1")
    return df


def draws(scores: dict[str, np.ndarray], k: int, n_draws: int, seed: int):
    """Yield {model: (top_mask, bottom_mask)} for random tie-breaks."""
    rng, n = np.random.default_rng(seed), len(next(iter(scores.values())))
    for _ in range(n_draws):
        out = {}
        for m, s in scores.items():
            order = np.lexsort((rng.random(n), -s))      # best first
            top, bot = np.zeros(n, bool), np.zeros(n, bool)
            top[order[:k]], bot[order[-k:]] = True, True
            out[m] = (top, bot)
        yield out


def spearman_ci(df: pd.DataFrame, cols: dict[str, str], reps=1000, seed=0):
    ranks = {m: df[c].rank().to_numpy() for m, c in cols.items()}
    groups = list(df.groupby(df["candidate_id"].str.split("__").str[0]).indices.values())
    rng, out = np.random.default_rng(seed), {}
    boots = {p: [] for p in itertools.combinations(cols, 2)}
    for _ in range(reps):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for a, b in boots:
            x, y = pd.Series(df[cols[a]].to_numpy()[idx]).rank(), pd.Series(df[cols[b]].to_numpy()[idx]).rank()
            boots[(a, b)].append(np.corrcoef(x, y)[0, 1])
    for (a, b), v in boots.items():
        out[(a, b)] = (np.corrcoef(ranks[a], ranks[b])[0, 1], *np.percentile(v, [2.5, 97.5]))
    return out


def main() -> None:
    df = load()
    n, k = len(df), int(round(FRAC * len(df)))
    names = [m for m in LABELS if f"{m}_prob" in df.columns]
    scores = {m: df[f"{m}_prob"].to_numpy() for m in names}
    pct = pd.DataFrame({m: df[f"{m}_prob"].rank(pct=True) for m in names})
    RESULTS.mkdir(exist_ok=True)
    outcols(df[["candidate_id", "drug", "disease", "start_year", "nct_ids"] + [f"{m}_prob" for m in names]]).to_csv(RESULTS / "forecasts.csv", index=False)

    # --- Spearman
    cols = {m: f"{m}_prob" for m in names}
    sp = spearman_ci(df, cols)

    # --- top / bottom 20% overlaps, averaged over random tie-breaks
    acc = {kind: {p: [] for p in itertools.combinations(names, 2)} for kind in (0, 1)}
    cons = {key: [] for key in ("high3", "low3", "high4", "low4", "model_high_chat_low", "model_low_chat_high")}
    for d in draws(scores, k, DRAWS, seed=1):
        for kind in (0, 1):
            for a, b in acc[kind]:
                acc[kind][(a, b)].append(((d[a][kind] & d[b][kind]).sum(), (d[a][kind] | d[b][kind]).sum()))
        hi = {m: d[m][0] for m in names}; lo = {m: d[m][1] for m in names}
        cons["high3"].append((hi["model"] & hi["claude"] & hi["chatgpt"]).sum()); cons["low3"].append((lo["model"] & lo["claude"] & lo["chatgpt"]).sum())
        cons["high4"].append((hi["model"] & hi["claude"] & hi["chatgpt"] & hi["chemap"]).sum()); cons["low4"].append((lo["model"] & lo["claude"] & lo["chatgpt"] & lo["chemap"]).sum())
        cons["model_high_chat_low"].append((hi["model"] & lo["claude"] & lo["chatgpt"]).sum()); cons["model_low_chat_high"].append((lo["model"] & hi["claude"] & hi["chatgpt"]).sum())
    chance_overlap, chance3 = k * k / n, n * (k / n) ** 3
    # --- fixed tie-break for the lists
    d0 = next(draws(scores, k, 1, seed=0))
    hi, lo = {m: d0[m][0] for m in names}, {m: d0[m][1] for m in names}
    chat = list(LLMS)
    sets = {"consensus_success": hi["model"] & hi["claude"] & hi["chatgpt"], "consensus_failure": lo["model"] & lo["claude"] & lo["chatgpt"],
            "model_high_llms_low": hi["model"] & lo["claude"] & lo["chatgpt"], "model_low_llms_high": lo["model"] & hi["claude"] & hi["chatgpt"]}
    chat_pct = pct[chat].mean(axis=1)
    order = {"consensus_success": (pct[["model"] + chat].min(axis=1), False), "consensus_failure": (pct[["model"] + chat].max(axis=1), True),
             "model_high_llms_low": (df["model_prob"], False), "model_low_llms_high": (chat_pct, False)}
    rows = []
    for name, mask in sets.items():
        key, asc = order[name]
        sub = df[mask].assign(_k=key[mask]).sort_values("_k", ascending=asc).head(10)
        for r, (i, x) in enumerate(sub.iterrows(), 1):
            rows.append({"list": name, "rank": r, "candidate_id": x.candidate_id, "drug": x.drug, "disease": x.disease, "start_year": x.start_year,
                         "nct_ids": x.nct_ids, **{f"{m}_prob": x[f"{m}_prob"] for m in names}, **{f"{m}_percentile": round(pct.loc[i, m], 3) for m in names},
                         "claude_rationale": x.claude_rationale, "chatgpt_rationale": x.chatgpt_rationale})
    lists = pd.DataFrame(rows)
    outcols(lists).to_csv(RESULTS / "consensus_programs.csv", index=False)

    # --- funnel and data-integrity facts
    rel = pd.read_parquet(HERE.parents[1] / "data" / "candidate_detail.parquet", columns=["outcome", "molecule_fp", "icd10_codes", "earliest_start_date"])
    ong = rel[rel["outcome"] == "Ongoing"]
    scorable = ong[ong["molecule_fp"].notna() & (ong["icd10_codes"].map(flat_icd).map(len) > 0)]
    recent = scorable[pd.to_datetime(scorable["earliest_start_date"]).dt.year > TIME_SPLIT_YEAR]
    n_input = len(pd.read_csv(HERE / "llm_input.csv")); n_excl = len(pd.read_csv(HERE / "excluded_approved.csv"))
    integrity = {}
    for m, f in FILES.items():
        r = pd.read_csv(HERE / "llm_outputs" / f)
        sent = set(pd.read_csv(HERE / "llm_input.csv")["candidate_id"])
        integrity[m] = (len(r), int(r["prob"].isna().sum() + (~r["prob"].between(0, 1)).sum()), int(r["candidate_id"].duplicated().sum()),
                        len(sent - set(r["candidate_id"])))

    # --- report
    L = ["# Consensus analysis of ongoing programs: Drug-Disease Model vs Opus 5.5 and Sol 5.6\n",
         "Gemini was also run and is not part of this analysis. ChemAP (a molecule-only model, not an LLM) is shown as an extra comparator.\n",
         "## 1. Per-program forecasts\n", f"`forecasts.csv`: {n:,} rows, columns candidate_id, drug, disease, start_year, nct_ids, model_prob, opus_5_5_prob, sol_5_6_prob, chemap_prob. "
         "model_prob is the Drug-Disease Model's calibrated approval probability; the LLM values are the probabilities they returned (they are on different scales, so compare ranks, not values).\n",
         "## 2. LLM versions and query dates\n",
         "The exact model versions and chat product are NOT recorded in the project files. The table gives the names embedded in the output file names and when each file was added to the project "
         "(which is not necessarily when the LLM was queried); **the author must supply the exact model/version, product (web app or API), settings and query date.**\n",
         "| forecaster | output file | file added to project | exact model/version and query date |", "|---|---|---|---|"]
    for m, f in FILES.items():
        L.append(f"| {LABELS[m]} | {f} | {ADDED[m]} | [AUTHOR TO FILL IN] |")
    prompt = (HERE / "llm_prompt.md").read_text().strip()
    L += ["\n## 3. Prompt and information given to the LLMs\n",
          f"Each LLM received one attached CSV (`llm_input.csv`, {n_input:,} rows: candidate_id, drug, indication) and this prompt, verbatim. "
          "The CSV contained only the drug name as recorded in the trial registry and the disease name. No model scores, trial phase, sponsor, dates or outcomes were provided. "
          "The 73 programs later found to be already approved were in the file the LLMs saw and were removed afterwards.\n",
          "```", prompt, "```\n",
          "## 4. Rank correlations (Spearman)\n", "95% intervals come from resampling drugs (programs of one drug are not independent).\n",
          "| pair | Spearman | 95% interval |", "|---|---|---|"]
    L += [f"| {LABELS[a]} vs {LABELS[b]} | {r:.2f} | {lo_:.2f} to {hi_:.2f} |" for (a, b), (r, lo_, hi_) in sp.items()]
    L += [f"\n## 5. Top-20% overlap ({k} programs per forecaster, of {n:,})\n",
          f"The 20% cutoff is a convention for this table, and results depend on the cutoff: the top-100 analysis in results_summary.md finds weaker overlap, so report both. Each forecaster's top 20% has exactly {k} programs. Two random top-20% sets would share about {chance_overlap:.0f} programs (Jaccard about {chance_overlap / (2 * k - chance_overlap):.2f}). Averages over {DRAWS} random tie-breaks.\n",
          "| pair | programs in both | Jaccard |", "|---|---|---|"]
    for (a, b), v in acc[0].items():
        x = np.array(v); L.append(f"| {LABELS[a]} vs {LABELS[b]} | {x[:, 0].mean():.1f} | {(x[:, 0] / x[:, 1]).mean():.2f} |")
    L += [f"\n## 6. Bottom-20% overlap ({k} programs per forecaster)\n", "| pair | programs in both | Jaccard |", "|---|---|---|"]
    for (a, b), v in acc[1].items():
        x = np.array(v); L.append(f"| {LABELS[a]} vs {LABELS[b]} | {x[:, 0].mean():.1f} | {(x[:, 0] / x[:, 1]).mean():.2f} |")
    mean = lambda key: f"{np.mean(cons[key]):.1f}"
    L += ["\n## 7. Consensus counts\n", f"Three forecasters agreeing by chance would give about {chance3:.1f} programs.\n",
          "| group | programs (mean over tie-breaks) | by chance |", "|---|---|---|",
          f"| Drug-Disease Model and both LLMs all in their top 20% (consensus high) | {mean('high3')} | {chance3:.1f} |",
          f"| Drug-Disease Model and both LLMs all in their bottom 20% (consensus low) | {mean('low3')} | {chance3:.1f} |",
          f"| Drug-Disease Model in top 20%, both LLMs in bottom 20% | {mean('model_high_chat_low')} | {chance3:.1f} |",
          f"| Drug-Disease Model in bottom 20%, both LLMs in top 20% | {mean('model_low_chat_high')} | {chance3:.1f} |",
          f"| all four incl. ChemAP in top 20% | {mean('high4')} | {n * (k / n) ** 4:.1f} |",
          f"| all four incl. ChemAP in bottom 20% | {mean('low4')} | {n * (k / n) ** 4:.1f} |",
          f"\nIn the fixed tie-break used for the lists below: {int(sets['consensus_success'].sum())} consensus-high, {int(sets['consensus_failure'].sum())} consensus-low, "
          f"{int(sets['model_high_llms_low'].sum())} model-high/LLMs-low, {int(sets['model_low_llms_high'].sum())} model-low/LLMs-high.\n",
          "## 8. The programs (percentiles in brackets; full rationales and NCT IDs in `consensus_programs.csv`)\n"]
    titles = {"consensus_success": "Consensus successes (ranked by the lowest percentile among the three, highest first)",
              "consensus_failure": "Consensus failures (ranked by the highest percentile among the three, lowest first)",
              "model_high_llms_low": "Drug-Disease Model high, both LLMs low (ranked by the model's probability)",
              "model_low_llms_high": "Drug-Disease Model low, both LLMs high (ranked by mean LLM percentile)"}
    for name, t in titles.items():
        sub = lists[lists["list"] == name]
        L += [f"### {t}\n", "| # | drug | disease | start | " + " | ".join(LABELS[m] for m in names) + " |", "|" + "---|" * (len(names) + 4)]
        L += [f"| {x['rank']} | {x.drug} | {x.disease} | {x.start_year} | " + " | ".join(f"{x[f'{m}_prob']:.2f} (p{x[f'{m}_percentile'] * 100:.0f})" for m in names) + " |"
              for _, x in sub.iterrows()] or ["_none_"]
        L.append("")
    L += ["## 9. Programs analysed and excluded\n",
          f"- Ongoing programs in the release data: {len(ong):,}",
          f"- with a molecular structure and at least one ICD-10 code: {len(scorable):,}",
          f"- and earliest trial started after {TIME_SPLIT_YEAR}: {len(recent):,}",
          f"- and at least one trial currently recruiting or active (sent to the LLMs): {n_input:,}",
          f"- excluded because the drug already has a US label for the disease (approximate check, `excluded_approved.csv`): {n_excl}",
          f"- **analysed: {n:,} programs ({df['candidate_id'].str.split('__').str[0].nunique()} distinct drugs)**\n",
          "LLM output integrity (rows returned, unusable values, duplicate ids, input programs missing from the reply):\n",
          "| LLM | rows returned | missing/out-of-range probabilities | duplicate ids | input programs missing |", "|---|---|---|---|---|"]
    L += [f"| {LABELS[m]} | {v[0]:,} | {v[1]} | {v[2]} | {v[3]} |" for m, v in integrity.items()]
    L += ["\nNo program was dropped because an LLM failed, refused or returned an unusable value; each LLM returned a valid probability for every program it was sent."
          if all(v[1] == v[2] == v[3] == 0 for v in integrity.values()) else
          "\nSome LLM rows were unusable; see the table above."]
    (RESULTS / "consensus_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
