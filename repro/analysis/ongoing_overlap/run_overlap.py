"""Do Drug-Disease Model, ChemAP, Opus 5.5 and Sol 5.6 pick the same ongoing programs?

    python analysis/ongoing_overlap/run_overlap.py

Reads candidates.csv (our and ChemAP scores) and llm_outputs/*_output.csv (candidate_id, prob,
rationale). Ranks every forecaster's scores, then counts how many programs each pair places in both
of their top-N lists, against what random lists would share. No success/fail cutoff is used.
Writes results/: overlap_figure.png/.pdf, picks.csv, results_summary.md.
"""

from __future__ import annotations

import itertools
import sys
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OURS = "Drug-Disease Model"
LABELS = {"ours": OURS, "claude": "Opus 5.5", "openai": "Sol 5.6", "chemap": "ChemAP"}
EXCLUDED = {"gemini"}      # run but not part of this analysis; its file stays in llm_outputs/
OTHERS = ("claude", "openai", "chemap")
TOP_N, SIZES, TIE_SEED = 100, (50, 100, 200), 0



def outcols(df):
    """Column headers in the written files use the LLM versions instead of the vendor names."""
    return df.rename(columns=lambda c: c.replace("claude", "opus_5_5").replace("chatgpt", "sol_5_6").replace("openai", "sol_5_6"))

def load() -> pd.DataFrame:
    df = pd.read_csv(HERE / "candidates.csv")
    for path in sorted((HERE / "llm_outputs").glob("*_output.csv")):
        name = path.name.split("_")[0]
        if name in EXCLUDED:
            continue
        r = pd.read_csv(path)
        if not r["candidate_id"].is_unique or not set(df["candidate_id"]) <= set(r["candidate_id"]):
            sys.exit(f"{path.name}: must contain every candidate_id in candidates.csv exactly once")
        df = df.merge(r.rename(columns={"prob": f"{name}_prob", "rationale": f"{name}_rationale"}),
                      on="candidate_id", validate="1:1")
    return df


def top_sets(scores: dict[str, np.ndarray], rng) -> dict[int, dict[str, np.ndarray]]:
    """Top-N membership for each N; ties broken by one random key per forecaster (so top-100 sits inside top-200)."""
    order = {m: np.lexsort((rng.random(len(s)), -s)) for m, s in scores.items()}
    out = {N: {} for N in SIZES}
    for N in SIZES:
        for m, idx in order.items():
            out[N][m] = np.isin(np.arange(len(idx)), idx[:N])
    return out


def overlaps(scores, N, reps=200):
    """Mean programs on both top-N lists for each pair (averaged over random tie-breaks), plus the random range."""
    n, rng = len(next(iter(scores.values()))), np.random.default_rng(0)
    acc = {p: [] for p in itertools.combinations(scores, 2)}
    for _ in range(reps):
        t = top_sets(scores, rng)[N]
        for a, b in acc:
            acc[(a, b)].append(int((t[a] & t[b]).sum()))
    null = np.random.default_rng(1).hypergeometric(N, n - N, N, 200_000)
    return {p: float(np.mean(v)) for p, v in acc.items()}, N * N / n, np.percentile(null, [5, 95])


def random_triple(n, N, reps=4000, seed=2):
    """Programs three random top-N lists would share: exact mean, and the 95th percentile by simulation."""
    rng = np.random.default_rng(seed)
    v = [int(np.logical_and.reduce([np.isin(np.arange(n), rng.choice(n, N, replace=False)) for _ in range(3)]).sum())
         for _ in range(reps)]
    return N ** 3 / n ** 2, float(np.percentile(v, 95))


def main() -> None:
    df = load()
    names = [m for m in LABELS if f"{m}_prob" in df.columns]
    n = len(df)
    scores = {m: df[f"{m}_prob"].to_numpy() for m in names}
    ranks = pd.DataFrame({m: df[f"{m}_prob"].rank(ascending=False, method="average") for m in names})
    RESULTS.mkdir(exist_ok=True)

    # 1. overlap of top-N lists, every pair, three list sizes
    rows = []
    for N in SIZES:
        ov, chance, (lo, hi) = overlaps(scores, N)
        rows += [{"N": N, "a": LABELS[a], "b": LABELS[b], "overlap": v, "chance": chance, "times": v / chance,
                  "vs_random": "above" if v > hi else "below" if v < lo else "within"} for (a, b), v in ov.items()]
        if N == TOP_N:
            chance_main, lo_main, hi_main = chance, lo, hi
    ov_df = pd.DataFrame(rows)
    main = ov_df[ov_df["N"] == TOP_N].assign(ours=lambda d: d["a"] == OURS)

    # 2. figure: the Drug-Disease Model's pairs in the accent colour, the others in grey
    m_ = main.sort_values(["ours", "overlap"], ascending=[True, True])
    ACCENT, GREY, INK, MUTED = "#2a78d6", "#a6a5a0", "#0b0b0b", "#52514e"
    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=200)
    y = np.arange(len(m_))
    ax.axvspan(lo_main, hi_main, color="#ecebe7", zorder=0)
    ax.axvline(chance_main, color=MUTED, lw=1, ls="--", zorder=1)
    ax.barh(y, m_["overlap"], height=0.55, color=[ACCENT if o else GREY for o in m_["ours"]], zorder=2)
    for yi, v in zip(y, m_["overlap"]):
        ax.text(v + 0.25, yi, f"{v:.0f}", va="center", ha="left", fontsize=9, color=INK)
    ax.set_yticks(y, [f"{r.a} vs {r.b}" for r in m_.itertuples()], fontsize=9, color=INK)
    ax.set_xlim(0, max(m_["overlap"].max() + 3, hi_main + 2))
    ax.set_xlabel(f"Programs on both top-{TOP_N} lists (out of {TOP_N})", fontsize=9, color=MUTED)
    ax.text(chance_main, len(m_) - 0.4, f" random lists: {chance_main:.1f} on average\n (shaded: where 90% of random lists fall)",
            fontsize=7.5, color=MUTED, va="bottom", ha="left")
    ax.text(0.99, 0.02, "blue: pairs that include the Drug-Disease Model", transform=ax.transAxes, fontsize=8, color=ACCENT, ha="right", va="bottom")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    fig.suptitle(f"Do the forecasters pick the same programs?\nOverlap of each pair's top-{TOP_N} lists, among {n:,} ongoing programs",
                 fontsize=10, color=INK, x=0.02, ha="left", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(RESULTS / "overlap_figure.png", facecolor="white")
    fig.savefig(RESULTS / "overlap_figure.pdf", facecolor="white")
    plt.close(fig)

    # 3. picks: programs the Drug-Disease Model and both LLMs rank highly, and programs only the Drug-Disease Model ranks highly
    tops = top_sets(scores, np.random.default_rng(TIE_SEED))
    shared = lambda N: tops[N]["ours"] & tops[N]["claude"] & tops[N]["openai"]
    anyone_else = np.logical_or.reduce([tops[max(SIZES)][m] for m in OTHERS])
    distinctive = tops[TOP_N]["ours"] & ~anyone_else
    group = np.select([shared(TOP_N), shared(max(SIZES)), distinctive], ["shared_top100", "shared_top200", "distinctive"], "")
    picks = df.assign(group=group, **{f"{m}_rank": ranks[m] for m in names}).query("group != ''")
    picks = picks.assign(g=picks["group"].map({"shared_top100": 0, "shared_top200": 1, "distinctive": 2}))
    picks = picks.sort_values(["g", "ours_prob"], ascending=[True, False]).rename(columns={"drug_name_raw": "drug"})
    keep = ["group", "drug", "indication", "start_year", "nct_ids", "ours_prob"] + [f"{m}_rank" for m in names]
    outcols(picks[keep + [f"{m}_rationale" for m in names if f"{m}_rationale" in picks.columns]]).to_csv(RESULTS / "picks.csv", index=False)

    # 4. plain-language summary
    p = lambda N: N / n
    k100, k200 = int(shared(TOP_N).sum()), int(shared(max(SIZES)).sum())
    (c100, h100), (c200, h200) = random_triple(n, TOP_N), random_triple(n, max(SIZES))
    pn = lambda N: N / n
    four = lambda N: n * pn(N) * (3 * pn(N) ** 2 * (1 - pn(N)) + pn(N) ** 3)   # ours + >=2 of the other 3, random lists
    four_found = {N: int((tops[N]["ours"] & (sum(tops[N][m].astype(int) for m in OTHERS) >= 2)).sum()) for N in (TOP_N, max(SIZES))}
    excluded = pd.read_csv(HERE / "excluded_approved.csv")
    checked = date.fromtimestamp((HERE / "fda_status.csv").stat().st_mtime).strftime("%-d %B %Y")
    cell = lambda N, a, b: (lambda r: f"{r.overlap:.1f} ({r.times:.1f}x)")(
        ov_df[(ov_df.N == N) & (((ov_df.a == a) & (ov_df.b == b)) | ((ov_df.a == b) & (ov_df.b == a)))].iloc[0])
    def vs(N, a, b):
        r = ov_df[(ov_df.N == N) & (((ov_df.a == a) & (ov_df.b == b)) | ((ov_df.a == b) & (ov_df.b == a)))].iloc[0]
        return {"above": "more than random lists", "below": "less than random lists", "within": "within the random range"}[r.vs_random]
    pairs = [(OURS, "Opus 5.5"), (OURS, "Sol 5.6"), (OURS, "ChemAP"), ("Opus 5.5", "Sol 5.6"), ("Opus 5.5", "ChemAP"), ("Sol 5.6", "ChemAP")]
    L = [f"# Do four forecasters pick the same ongoing programs?\n",
         "## What was compared\n",
         f"- {n:,} ongoing drug-disease programs ({df['candidate_id'].str.split('__').str[0].nunique()} distinct drugs): outcome not yet known, "
         "a known molecular structure and at least one ICD-10 disease code, earliest trial started after 2019 (the rule that defines our test set), "
         "and at least one trial currently recruiting or active. Programs whose drug already has a current US (FDA) label for the program's disease "
         f"were excluded ({len(excluded)} programs; excluded_approved.csv), so the remaining programs are still ongoing as far as we can tell.",
         "- Four forecasters scored every program: Drug-Disease Model (an XGBoost model of the molecule and the disease, giving a calibrated approval probability), ChemAP (a published model that looks only at the "
         "molecule, used as released), and two LLMs (Opus 5.5 and Sol 5.6) given only the drug name and the disease. "
         "A third LLM (Gemini) was also run and was excluded from this analysis.",
         "- Each forecaster's scores were turned into a ranking, with tied scores sharing an average rank. We did not choose a cutoff for 'success'. "
         f"Instead, for each pair we count the programs on both of their top-{TOP_N} lists ({TOP_N} is about {pn(TOP_N):.0%} of the programs, a follow-up budget), "
         "and compare with what two random lists would share. Where a list must be cut inside a tie, ties are broken at random "
         "(results averaged over 200 repeats).",
         "- This is descriptive. These programs have no outcome yet, so it says nothing about who is right.\n",
         f"## Result 1: overlap of top-{TOP_N} lists\n",
         f"Two random lists of {TOP_N} would share about {chance_main:.1f} programs (90% of random pairs fall between {lo_main:.0f} and {hi_main:.0f}).\n",
         "| pair | programs on both lists | times chance | compared with random lists |", "|---|---|---|---|"]
    L += [f"| {r.a} vs {r.b} | {r.overlap:.1f} | {r.times:.1f}x | {r.vs_random} |"
          for r in main.sort_values(["ours", "overlap"], ascending=[False, False]).itertuples()]
    L += ["\nThe same comparison at other list sizes (programs on both lists, and times chance):\n",
          "| pair | " + " | ".join(f"top {N}" for N in SIZES) + " |", "|---|" + "---|" * len(SIZES)]
    L += [f"| {a} vs {b} | " + " | ".join(cell(N, a, b) for N in SIZES) + " |" for a, b in pairs]
    L += ["\n## Result 2: programs the Drug-Disease Model and both LLMs rank highly\n",
          f"- In the top {TOP_N} of the Drug-Disease Model, Opus 5.5 and Sol 5.6: **{k100}** programs (three random lists would share about {c100:.1f}; "
          f"95% of random draws give {h100:.0f} or fewer).",
          f"- In the top {max(SIZES)} of all three: **{k200}** programs (random: about {c200:.1f}; 95th percentile {h200:.0f}).",
          f"- Requiring a fourth forecaster, ChemAP, to agree as well leaves no more than chance: {four_found[TOP_N]} programs where the Drug-Disease Model and at least two "
          f"of the other three share a top-{TOP_N} place (random: about {four(TOP_N):.1f}), and {four_found[max(SIZES)]} at top {max(SIZES)} (random: about {four(max(SIZES)):.1f}).",
          "- These programs, with trial (NCT) IDs, are in picks.csv.\n",
          "## Result 3: programs only the Drug-Disease Model ranks highly\n",
          f"**{int(distinctive.sum())}** of the Drug-Disease Model's top {TOP_N} programs are not in the top {max(SIZES)} of Opus 5.5, Sol 5.6 or ChemAP (picks.csv, with the LLMs' stated reasons).\n",
          "## What this does and does not show\n",
          f"- At top {TOP_N}, the Drug-Disease Model's list shares {cell(TOP_N, OURS, 'Opus 5.5')} programs with Opus 5.5's ({vs(TOP_N, OURS, 'Opus 5.5')}) and "
          f"{cell(TOP_N, OURS, 'Sol 5.6')} with Sol 5.6's ({vs(TOP_N, OURS, 'Sol 5.6')}); with ChemAP's it shares {cell(TOP_N, OURS, 'ChemAP')} ({vs(TOP_N, OURS, 'ChemAP')}). "
          f"Opus 5.5 and Sol 5.6 share {cell(TOP_N, 'Opus 5.5', 'Sol 5.6')} with each other ({vs(TOP_N, 'Opus 5.5', 'Sol 5.6')}). "
          "(The numbers in brackets are programs on both lists and times what random lists would share.)",
          f"- At top {max(SIZES)}: ours with Opus 5.5 {cell(max(SIZES), OURS, 'Opus 5.5')}, ours with Sol 5.6 {cell(max(SIZES), OURS, 'Sol 5.6')}, "
          f"ours with ChemAP {cell(max(SIZES), OURS, 'ChemAP')}.",
          "- The listed programs are worth a closer look, not predictions that a drug will be approved. Agreement does not make a program more likely to "
          "succeed; none of these forecasters was validated on these programs.",
          f"- The exclusion of already-approved programs compared each drug's FDA label text (openFDA, checked {checked}) with the program's disease, then "
          "read the candidate matches by hand. It is approximate: drugs whose names did not match a label (for example misspellings or trial-arm names) may have been missed, "
          "so a few already-approved programs may remain.",
          "- Programs that share a drug are not independent, so the random ranges are approximate.",
          "- The LLM outputs are single chat runs with coarse, often tied scores, and will differ between runs and model versions."]
    (RESULTS / "results_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
