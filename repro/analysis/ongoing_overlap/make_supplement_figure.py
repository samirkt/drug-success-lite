"""Supplementary figure (3 panels), overlap numbers at top/bottom 20% and 100, and the examples table.

    python analysis/ongoing_overlap/make_supplement_figure.py

Uses the same 1,696 programs, scores and tie-breaking as run_consensus.py (imported, not changed).
Writes results/supp_figure_overlap.png/.pdf, supp_overlap_numbers.csv/.md, supp_table_examples.csv/.md.
The examples table is a display choice only: obvious control-like entries are skipped and repeated
drug-disease pairs are shown once; the analysis itself is unchanged.
"""

from __future__ import annotations

import itertools
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_consensus as rc  # noqa: E402

RESULTS = rc.RESULTS
MODELS = ("model", "claude", "chatgpt")
NAME = {"model": "Drug-Disease Model", "claude": "Opus 5.5", "chatgpt": "Sol 5.6", "chemap": "ChemAP"}
CONTROL = re.compile(r"sodium chloride|saline|vitamin|placebo|\bwater\b|dextrose|ringer|standard|normal|glucose|usual care|control|medical air|\bair\b|oxygen", re.I)
# Marketed products whose drug already has a US label for this disease or a close one, missed by the automatic FDA
# check (it searched generic/substance names only). Skipped from the display table, not from the analysis.
ALREADY_MARKETED = re.compile(r"nuwiq|capsaicin 8%|tacrolimus extended", re.I)
REQUIRED = {  # examples the manuscript text names, forced into the table
    "all_high": [("fosmanogepix", "invasive mold"), ("mitapivat", "sickle cell")],
    "model_high_llms_low": [("tributyrin", "parkinson")],
    "model_low_llms_high": [("psilocybin", "treatment resistant depression")],
}
GROUP_TITLE = {"all_high": "All three high", "all_low": "All three low",
               "model_high_llms_low": "Drug-Disease Model high, both LLMs low", "model_low_llms_high": "Drug-Disease Model low, both LLMs high"}



def outcols(df):
    """Column headers in the written files use the LLM versions instead of the vendor names."""
    return df.rename(columns=lambda c: c.replace("claude", "opus_5_5").replace("chatgpt", "sol_5_6").replace("openai", "sol_5_6"))

def overlap_numbers(df, k, label):
    """Mean programs in both (pairs) and in all three, for the top-k and bottom-k sets, over random tie-breaks."""
    n = len(df)
    scores = {m: df[f"{m}_prob"].to_numpy() for m in (*MODELS, "chemap")}   # same random stream as run_consensus.py
    acc = {(kind, key): [] for kind in (0, 1) for key in [*itertools.combinations(MODELS, 2), "all"]}
    for d in rc.draws(scores, k, rc.DRAWS, seed=1):
        for kind in (0, 1):
            for a, b in itertools.combinations(MODELS, 2):
                acc[(kind, (a, b))].append(((d[a][kind] & d[b][kind]).sum(), (d[a][kind] | d[b][kind]).sum()))
            both = d["model"][kind] & d["claude"][kind] & d["chatgpt"][kind]
            acc[(kind, "all")].append((both.sum(), (d["model"][kind] | d["claude"][kind] | d["chatgpt"][kind]).sum()))
    rows = []
    for (kind, key), v in acc.items():
        x = np.array(v)
        chance = k ** 3 / n ** 2 if key == "all" else k * k / n
        rows.append({"cutoff": f"{'top' if kind == 0 else 'bottom'} {label}", "k": k,
                     "comparison": "All three (consensus)" if key == "all" else f"{NAME[key[0]]} & {NAME[key[1]]}",
                     "mean_programs_in_common": round(x[:, 0].mean(), 1), "chance_expectation": round(chance, 1),
                     "times_chance": round(x[:, 0].mean() / chance, 1), "jaccard": round((x[:, 0] / x[:, 1]).mean(), 2)})
    return rows


def tidy_drug(x: str) -> str:
    """Display only: drop dose/route text from registry intervention names and capitalise."""
    x = re.sub(r"\s*\b\d+(\.\d+)?\s?mg\b", "", x, flags=re.I)
    x = re.sub(r"\s+(IV infusion|in combination)\b", "", x, flags=re.I).strip()
    return x[:1].upper() + x[1:]


def tidy_disease(x: str) -> str:
    """Display only: capitalise, and fix proper nouns and acronyms that the registry lower-cases."""
    for pat, rep in ((r"\bparkinson\b", "Parkinson"), (r"\btourette\b", "Tourette"), (r"\bnash\b", "NASH")):
        x = re.sub(pat, rep, x, flags=re.I)
    return x[:1].upper() + x[1:]


def main() -> None:
    df = rc.load()
    n = len(df)
    k20 = int(round(rc.FRAC * n))
    pct = pd.DataFrame({m: df[f"{m}_prob"].rank(pct=True) for m in (*MODELS, "chemap")})

    # ---- numbers
    num = pd.DataFrame(overlap_numbers(df, k20, "20%") + overlap_numbers(df, 100, "100"))
    order = [f"{NAME['model']} & Opus 5.5", f"{NAME['model']} & Sol 5.6", "Opus 5.5 & Sol 5.6", "All three (consensus)"]
    num["o"] = num["comparison"].map({c: i for i, c in enumerate(order)})
    num["c"] = num["cutoff"].map({c: i for i, c in enumerate(["top 20%", "bottom 20%", "top 100", "bottom 100"])})
    num = num.sort_values(["c", "o"]).drop(columns=["o", "c"])
    pub_num = num.rename(columns={"cutoff": "Cutoff", "k": "Programs per forecaster", "comparison": "Comparison",
                                  "mean_programs_in_common": "Programs in common (mean)", "chance_expectation": "Expected by chance",
                                  "times_chance": "Times chance", "jaccard": "Jaccard index"})
    pub_num["Cutoff"] = pub_num["Cutoff"].str.capitalize()
    pub_num.to_csv(RESULTS / "supp_overlap_numbers.csv", index=False)
    md = [f"# Overlap and consensus numbers ({n:,} programs; Drug-Disease Model, Opus 5.5, Sol 5.6)\n",
          f"Top/bottom 20% = {k20} programs per forecaster; top/bottom 100 = 100 programs. Means over {rc.DRAWS} random tie-breaks. "
          "'Chance' is the number two (or three) random sets of that size would share. Because ties are broken at random, values can differ by about 0.2 from "
          "results_summary.md, which used a different set of random tie-breaks.\n",
          "| Cutoff | Programs per forecaster | Comparison | Programs in common (mean) | Expected by chance | Times chance | Jaccard index |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r.cutoff.capitalize()} | {r.k} | {r.comparison} | {r.mean_programs_in_common} | {r.chance_expectation} | {r.times_chance} | {r.jaccard} |" for r in num.itertuples()]
    (RESULTS / "supp_overlap_numbers.md").write_text("\n".join(md) + "\n")

    # ---- figure
    sp = df[[f"{m}_prob" for m in MODELS]].corr(method="spearman").to_numpy()
    ACCENT, GREY, INK, MUTED = "#2a78d6", "#a6a5a0", "#0b0b0b", "#52514e"
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), dpi=200, gridspec_kw={"width_ratios": [1, 1.25, 1.25]})
    ax = axes[0]
    off = np.where(np.eye(3, dtype=bool), np.nan, sp)
    ax.imshow(off, cmap="Blues", vmin=0, vmax=0.5)
    for i, j in itertools.product(range(3), range(3)):
        ax.text(j, i, "—" if i == j else f"{sp[i, j]:.2f}", ha="center", va="center", fontsize=11,
                color="white" if (i != j and sp[i, j] > 0.3) else INK)
    short = ["Drug-Disease\nModel", "Opus 5.5", "Sol 5.6"]
    ax.set_xticks(range(3), short, fontsize=8.5, color=INK)
    ax.set_yticks(range(3), short, fontsize=8.5, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("A. Rank correlation (Spearman)", loc="left", fontsize=10, color=INK, pad=10)

    labels = ["Drug-Disease\nModel\n& Opus 5.5", "Drug-Disease\nModel\n& Sol 5.6", "Opus 5.5\n& Sol 5.6", "All three\n(consensus)"]
    for ax, kind, title in ((axes[1], "top 20%", "B. Top 20%"), (axes[2], "bottom 20%", "C. Bottom 20%")):
        sub = num[num["cutoff"] == kind].reset_index(drop=True)
        x = np.arange(4)
        ax.bar(x, sub["mean_programs_in_common"], width=0.6, color=[ACCENT, ACCENT, GREY, "#0d3b78"], zorder=2)
        for xi, v, c in zip(x, sub["mean_programs_in_common"], sub["chance_expectation"]):
            ax.text(xi, v + max(sub["mean_programs_in_common"]) * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=9, color=INK)
            ax.hlines(c, xi - 0.38, xi + 0.38, colors=INK, linestyles="--", lw=1.2, zorder=3)
        ax.set_xticks(x, labels, fontsize=7.5, color=INK)
        ax.set_ylabel(f"Programs in common (of {k20} per forecaster)", fontsize=8.5, color=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", colors=MUTED, labelsize=8)
        ax.set_title(title + " of programs", loc="left", fontsize=10, color=INK, pad=10)
        ax.set_ylim(0, sub["mean_programs_in_common"].max() * 1.15)
    axes[1].plot([], [], color=INK, ls="--", lw=1.2, label="expected by chance")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle(f"Agreement between the Drug-Disease Model and two LLMs on {n:,} ongoing programs", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(RESULTS / "supp_figure_overlap.png", facecolor="white")
    fig.savefig(RESULTS / "supp_figure_overlap.pdf", facecolor="white")
    plt.close(fig)

    # ---- examples table (fixed tie-break, same sets and ordering as consensus_programs.csv)
    scores = {m: df[f"{m}_prob"].to_numpy() for m in (*MODELS, "chemap")}
    d0 = next(rc.draws(scores, k20, 1, seed=0))
    hi, lo = {m: d0[m][0] for m in MODELS}, {m: d0[m][1] for m in MODELS}
    chat = pct[["claude", "chatgpt"]].mean(axis=1)
    groups = {
        "all_high": (hi["model"] & hi["claude"] & hi["chatgpt"], pct[list(MODELS)].min(axis=1), False),
        "all_low": (lo["model"] & lo["claude"] & lo["chatgpt"], pct[list(MODELS)].max(axis=1), True),
        "model_high_llms_low": (hi["model"] & lo["claude"] & lo["chatgpt"], df["model_prob"], False),
        "model_low_llms_high": (lo["model"] & hi["claude"] & hi["chatgpt"], chat, False),
    }
    rows = []
    for g, (mask, key, asc) in groups.items():
        sub = df[mask].assign(_k=key[mask]).sort_values("_k", ascending=asc)
        sub = sub[~(sub["drug"] + " " + sub["disease"]).str.contains(CONTROL)]       # display only
        sub = sub[~sub["drug"].str.contains(ALREADY_MARKETED)]                       # display only
        sub["pair"] = sub["drug"].str.lower().str.strip() + "||" + sub["disease"].str.lower().str.strip()
        n_dup = sub.groupby("pair")["candidate_id"].transform("size")
        sub = sub.assign(programs=n_dup).drop_duplicates("pair")                        # display only
        chosen = []
        for dname, dis in REQUIRED.get(g, []):
            hit = sub[sub["drug"].str.lower().str.contains(dname) & sub["disease"].str.lower().str.contains(dis)]
            assert len(hit), f"required example not in group {g}: {dname} / {dis}"
            chosen.append(hit.index[0])
        first = lambda i: df.loc[i, "drug"].lower().split()[0]
        seen = {first(i) for i in chosen}
        for i in sub.index:                       # fill up to 5 rows, one row per drug for variety (display only)
            if len(chosen) == 5:
                break
            if i not in chosen and first(i) not in seen:
                chosen.append(i); seen.add(first(i))
        for i in chosen:
            x = df.loc[i]
            rows.append({"group": GROUP_TITLE[g], "drug": x.drug, "disease": x.disease,
                         "molecule_disease_model_percentile": round(pct.loc[i, "model"] * 100), "claude_percentile": round(pct.loc[i, "claude"] * 100),
                         "chatgpt_percentile": round(pct.loc[i, "chatgpt"] * 100), "chemap_percentile": round(pct.loc[i, "chemap"] * 100),
                         "programs_shown": int(sub.loc[i, "programs"]), "start_year": x.start_year, "nct_ids": x.nct_ids})
    tab = pd.DataFrame(rows)
    tab["drug"], tab["disease"] = tab["drug"].map(tidy_drug), tab["disease"].map(tidy_disease)      # display only
    pub = tab.rename(columns={"group": "Group", "drug": "Drug", "disease": "Disease",
                              "molecule_disease_model_percentile": f"{NAME['model']} percentile", "claude_percentile": f"{NAME['claude']} percentile",
                              "chatgpt_percentile": f"{NAME['chatgpt']} percentile", "chemap_percentile": f"{NAME['chemap']} percentile"})
    pub = pub[["Group", "Drug", "Disease"] + [c for c in pub.columns if c.endswith(" percentile")]]   # only the table's columns
    pub.to_csv(RESULTS / "supp_table_examples.csv", index=False)
    dup = tab[tab["programs_shown"] > 1]
    md = ["# Representative examples (percentile among the 1,696 programs; 100 = ranked most likely to succeed)\n",
          "| " + " | ".join(pub.columns) + " |", "|" + "---|" * len(pub.columns)]
    md += ["| " + " | ".join(str(v) for v in row) + " |" for row in pub.itertuples(index=False)]
    if len(dup):
        md += ["", "Note: " + "; ".join(f"{r.drug} in {r.disease.lower()} covers {r.programs_shown} separate programs, shown once" for r in dup.itertuples()) + "."]
    (RESULTS / "supp_table_examples.md").write_text("\n".join(md) + "\n")
    print((RESULTS / "supp_overlap_numbers.md").read_text()); print("\n".join(md))


if __name__ == "__main__":
    main()
