#!/usr/bin/env python3
"""Key validation numbers (E1-E4) as tables in one PDF: validation/figures/key_numbers.pdf.
Every number is read from validation/e1..e4/results/*.csv.

    PYTHONDONTWRITEBYTECODE=1 uv run python validation/summary/key_numbers.py
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

V = Path(__file__).resolve().parents[1]
OUT = V / "figures" / "key_numbers.pdf"
LAB = {"full": "Full", "md": "MD", "combined": "Combined rate", "drug_rate": "Drug rate", "disease": "Disease rate",
       "logreg": "Logistic regression", "molecule": "Molecule-only XGB", "disease_xgb": "Disease-only XGB",
       "random": "Random"}


def rd(name):
    exp, f = name.split("/")
    return pd.read_csv(V / exp / "results" / f)


def lv(df, **k):
    m = pd.Series(True, index=df.index)
    for c, v in k.items():
        m &= df[c] == v
    u = df[m]
    assert len(u) == 1, (k, len(u))
    return u.iloc[0]


def pct(x): return f"{x * 100:.1f}"
def pci(r): return f"{pct(r.estimate)} [{pct(r.lo)}, {pct(r.hi)}]"
def aci(r): return f"{r.estimate:.3f} [{r.lo:.3f}, {r.hi:.3f}]"
def dpp(r): return f"{r['diff'] * 100:+.1f} [{r.lo * 100:.1f}, {r.hi * 100:.1f}]"
def dau(r): return f"{r['diff']:+.3f} [{r.lo:.3f}, {r.hi:.3f}]"
def pv(p): return "—" if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


# ── tables ────────────────────────────────────────────────────────────────────
def e1():
    att, lev, dif, band = rd("e1/attrition.csv"), rd("e1/levels.csv"), rd("e1/differences.csv"), rd(
        "e1/subsample_band.csv")
    full = lv(att, set="full")
    t = lambda m, T, meth: lv(lev, cohort="test", model=m, T=T, method=meth, metric="top10")  # noqa: E731
    rows = [["None (all data)", f"{full.n:,} ({full.n_approved:,}, {pct(full.prevalence)}%)",
             pci(t("md", 2, "md_fulldata")), pci(t("full", 2, "full_fulldata")),
             pci(lv(rd("e2/levels.csv"), cohort="test", method="combined", metric="top10")), "—", "—"]]
    for T in (2, 3, 5):
        a = lv(att, set=f"R{T}")
        b = {m: lv(band, cohort="test", model=m, T=T, metric="top10") for m in ("md", "full")}
        rows.append([f"{T} years", f"{a.n:,} ({a.n_approved:,}, {pct(a.prevalence)}%)", pci(t("md", T, f"md_R{T}")),
                     pci(t("full", T, f"full_R{T}")), pci(t("md", T, f"combined_R{T}"))] +
                    [f"{pct(b[m].sub_mean)} [{pct(b[m].sub_lo)}, {pct(b[m].sub_hi)}] ({b[m].position})"
                     for m in ("md", "full")])
    t1 = pd.DataFrame(rows, columns=["Buffer", "Training programs (approved, rate)", "MD top 10%", "Full top 10%",
                                     "Combined rate (refit on same data)", "Same-size subsets: MD mean [2.5–97.5%]",
                                     "Same-size subsets: full mean [2.5–97.5%]"])
    rows = []
    for T in (2, 3, 5):
        row = [f"{T} years"]
        for m in ("md", "full"):
            r = lv(dif, cohort="test", T=T, a=f"{m}_R{T}", b=f"combined_R{T}", metric="top10")
            row += [dpp(r), pv(r.p), pv(r.p_holm)]
        rows.append(row)
    t2 = pd.DataFrame(rows, columns=["Buffer", "MD − combined (pp)", "p", "Holm p", "Full − combined (pp)", "p",
                                     "Holm p"])
    return [("E1. Training only on programs whose trials finished ≥ T years before the 2019 cutoff (test set, "
             "top-10% approval rate, %)", t1,
             "Subset ranges are the spread of 20 random training subsets of the same size (not bootstrap CIs); "
             "position = restricted model within/below that range."),
            ("E1. Restricted model minus the combined rate refit on the same restricted data (test set, top 10%)",
             t2, "Holm family: per model, across the three buffers.")]


def e2():
    lev, dif, cal, cdf = rd("e2/levels.csv"), rd("e2/differences.csv"), rd("e2/calibration.csv"), rd(
        "e2/calibration_differences.csv")
    ms = ["full", "md", "combined", "drug_rate", "disease", "logreg", "molecule", "disease_xgb", "random"]
    rows = []
    for m in ms:
        g = lambda mt: lv(lev, cohort="test", method=m, metric=mt)  # noqa: E731
        rows.append([LAB[m]] + [pci(g(k)) for k in ("top5", "top10", "top20", "top50")] +
                    ["0.500" if m == "random" else aci(g("auroc")), aci(g("pr_auc")),
                     "—" if m == "random" else
                     f"{lv(cal, method=m, metric='brier').estimate:.4f} [{lv(cal, method=m, metric='brier').lo:.4f}, "
                     f"{lv(cal, method=m, metric='brier').hi:.4f}]"])
    t1 = pd.DataFrame(rows, columns=["Method", "Top 5%", "Top 10%", "Top 20%", "Top 50%", "ROC-AUC", "PR-AUC",
                                     "Brier (2020–21)"])
    fam = dif[dif.holm_family == True]  # noqa: E712
    t2 = pd.DataFrame([[f"Full − {LAB[r.b]}", dpp(r), pv(r.p), pv(r.p_holm)] for _, r in fam.iterrows()],
                      columns=["Comparison (top 10%, test)", "Difference (pp)", "p", "Holm p"])
    rows = []
    for coh in ("test", "mature"):
        for m in ("full", "md"):
            g = lambda mt: lv(dif, cohort=coh, a=m, b="combined", metric=mt)  # noqa: E731
            rows.append([f"{LAB[m]} − combined", "Test (2020+)" if coh == "test" else "Mature (2020–21)"] +
                        [f"{dpp(g(k))}, p {pv(g(k).p)}" for k in ("top5", "top10", "top20", "top50")] +
                        [f"{dau(g(k))}, p {pv(g(k).p)}" for k in ("auroc", "pr_auc")])
    for m in ("full", "md"):
        r = lv(cdf, a=m, b="combined")
        rows.append([f"{LAB[m]} − combined", "Brier, mature", f"{r['diff']:+.4f} [{r.lo:.4f}, {r.hi:.4f}], p {pv(r.p)}",
                     "", "", "", "", ""])
    t3 = pd.DataFrame(rows, columns=["Comparison", "Cohort", "Δ top 5% (pp)", "Δ top 10% (pp)", "Δ top 20% (pp)",
                                     "Δ top 50% (pp)", "Δ ROC-AUC", "Δ PR-AUC"])
    return [("E2. All models and baselines, test set (starts 2020+, n = 2,637, 23.7% approved); approval rates in %",
             t1, "Brier on the 2020–21 cohort (n = 1,486), lower is better. 95% drug-cluster bootstrap CIs."),
            ("E2. Prespecified Holm family: full model minus each method", t2, ""),
            ("E2. Full and MD minus the combined rate (unadjusted p)", t3, "")]


def e3():
    lev, dif = rd("e3/levels.csv"), rd("e3/differences.csv")
    rows = []
    for m in ("full", "md", "combined", "random"):
        g = lambda c, mt: lv(lev, cohort=c, method=m, metric=mt)  # noqa: E731
        rows.append([LAB[m], pci(g("resolved", "top10")), pci(g("expanded", "top10")),
                     "0.500" if m == "random" else aci(g("resolved", "auroc")),
                     "0.500" if m == "random" else aci(g("expanded", "auroc"))])
    t1 = pd.DataFrame(rows, columns=["Method", "Top 10% before (%)", "Top 10% after (%)", "ROC-AUC before",
                                     "ROC-AUC after"])
    rows = []
    for a, b in (("full", "combined"), ("md", "combined"), ("full", "md")):
        rb, ra = (lv(dif, cohort=c, a=a, b=b, metric="top10") for c in ("resolved", "expanded"))
        au = lv(dif, cohort="expanded", a=a, b=b, metric="auroc")
        rows.append([f"{LAB[a]} − {LAB[b]}", f"{dpp(rb)}, p {pv(rb.p)}",
                     f"{dpp(ra)}, p {pv(ra.p)}" + (f", Holm {pv(ra.p_holm)}" if pd.notna(ra.p_holm) else ""),
                     f"{dau(au)}, p {pv(au.p)}"])
    t2 = pd.DataFrame(rows, columns=["Comparison", "Δ top 10% before (pp)", "Δ top 10% after (pp)", "Δ ROC-AUC after"])
    return [("E3. Starts 2020–21: before (resolved only, n = 1,486, 14.1% approved) and after adding 1,173 unresolved "
             "programs (n = 2,659, 7.9% approved)", t1,
             "Unresolved programs counted as not approved by May 2026. Frozen models, no retraining."),
            ("E3. Paired differences before and after", t2, "")]


def e4():
    sub, lev, dif = rd("e4/subgroups.csv"), rd("e4/levels.csv"), rd("e4/differences.csv")
    nm = lambda r: {"Molecule": f"{r.level} molecule", "Drug ID": f"{r.level} drug ID",  # noqa: E731
                    "Initial phase": f"Entered at {r.level.lower()}" if r.level != "Other" else "Entry phase N/A/unknown",
                    "Exploratory": f"{r.level} (exploratory)"}[r.dimension]
    rows = []
    for r in sub.itertuples():
        g = lambda m, mt: lv(lev, subgroup=r.subgroup, method=m, metric=mt)  # noqa: E731
        d = lv(dif, subgroup=r.subgroup, a="full", b="combined", metric="top10")
        rows.append([nm(r), f"{r.n:,} ({pct(r.prevalence)}%)", pci(g("full", "top10")), pci(g("md", "top10")),
                     pci(g("combined", "top10")), f"{dpp(d)}, {pv(d.p)} / {pv(d.p_holm)}"])
    t1 = pd.DataFrame(rows, columns=["Subgroup", "n (approval rate)", "Full top 10%", "MD top 10%",
                                     "Combined top 10%", "Full − combined (pp), p / Holm"])
    rows = []
    for r in sub.itertuples():
        g = lambda m: lv(lev, subgroup=r.subgroup, method=m, metric="auroc")  # noqa: E731
        d = lv(dif, subgroup=r.subgroup, a="full", b="combined", metric="auroc")
        rows.append([nm(r), f"{r.n:,} ({pct(r.prevalence)}%)", aci(g("full")), aci(g("md")), aci(g("combined")),
                     f"{dau(d)}, p {pv(d.p)}"])
    t2 = pd.DataFrame(rows, columns=["Subgroup", "n (approval rate)", "Full ROC-AUC", "MD ROC-AUC",
                                     "Combined ROC-AUC", "Full − combined"])
    note = ("Test set (starts 2020+). Each subgroup re-ranked on its own. Seen = molecule fingerprint (or drug ID) "
            "present in training. Holm family: full − combined, top 10%, 9 prespecified subgroups; the exploratory "
            "row was defined after seeing the results.")
    return [("E4. Subgroups: top-10% approval rate (%)", t1, note), ("E4. Subgroups: ROC-AUC", t2, note)]


# ── rendering ─────────────────────────────────────────────────────────────────
def page(pdf, title, df, note):
    fig = plt.figure(figsize=(11.69, 8.27))  # A4 landscape
    fig.text(0.03, 0.95, "\n".join(textwrap.wrap(title, 120)), fontsize=11, weight="bold", va="top")
    ax = fig.add_axes((0.03, 0.10, 0.94, 0.78))
    ax.axis("off")
    hdr = ["\n".join(textwrap.wrap(c, 18)) for c in df.columns]
    lens = [max([len(str(v)) for v in df[c]] + [min(len(c), 18)]) for c in df.columns]
    widths = [n / sum(lens) * min(1.0, sum(lens) / 110) for n in lens]  # fit the page; ~110 chars = full width
    fs = 7.5 if sum(lens) <= 150 else 6.5
    tb = ax.table(cellText=df.values, colLabels=hdr, colWidths=widths, loc="upper center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(fs)
    tb.scale(1, 1.6)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#c8c8c8")
        if r == 0:
            cell.set_facecolor("#eef1f5"), cell.set_text_props(weight="bold"), cell.set_height(cell.get_height() * 1.9)
        elif r % 2 == 0:
            cell.set_facecolor("#fafafa")
    foot = ("95% CIs in brackets (drug-cluster paired bootstrap, B = 2,000). Full = full model; MD = molecule + "
            "disease model; combined rate = historical drug + disease approval rate (prespecified strongest baseline). "
            + note)
    fig.text(0.03, 0.03, "\n".join(textwrap.wrap(foot, 190)), fontsize=7.5, color="#52514e", va="bottom")
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    with PdfPages(OUT) as pdf:
        for title, df, note in e1() + e2() + e3() + e4():
            page(pdf, title, df, note)
    print(OUT)


if __name__ == "__main__":
    main()
