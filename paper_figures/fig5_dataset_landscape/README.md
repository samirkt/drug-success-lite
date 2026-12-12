# Figure 5: Chemical and therapeutic landscape of the drug–disease development dataset

Describes the final resolved dataset (`data/datasets/ours_di.parquet`): 14,134 drug–disease programs, 3,238 drugs,
4,190 diseases and 2,469 approved programs (17.5%). Every row is used, with no filtering and no modelling.

| File | Content |
|---|---|
| `fig5.{svg,png}` | Combined figure, panel a stacked above panel b |
| `fig5a.{svg,png}` | Panel a, "Chemical classes across disease areas": ClassyFire superclass × ICD-10 chapter |
| `fig5b.{svg,png}` | Panel b, "Approval outcomes by number of diseases investigated": breadth vs. % approved |

PNGs are 300 dpi.

## Reproduce

```bash
uv run python paper_figures/fig5_dataset_landscape/classify.py      # networked; only needed for uncached structures
PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/fig5_dataset_landscape/aggregate.py
PYTHONDONTWRITEBYTECODE=1 uv run python paper_figures/fig5_dataset_landscape/plot.py
```

`aggregate.py` and `plot.py` work offline. `aggregate.py` reads the dataset and `classyfire_cache.json`. `plot.py`
reads only `panel_a_matrix.csv`, `panel_b_points.csv` and `summary.json`. `classify.py` makes no requests once every
structure is cached.

## ClassyFire classification (`classify.py`, `classyfire_cache.json`)

- **Unique structures:** the 2,739 unique `smiles_canonical` were keyed by RDKit InChIKey, giving 2,716 keys plus
  4 SMILES that RDKit cannot parse.
  - Each drug ID has exactly one structure.
  - Some drug IDs share a structure.
- **Cache:** keyed by InChIKey. Each entry records the superclass, class, status and source.
  - It is written atomically after every lookup, so an interrupted run resumes.
  - Entries already classified by the API are never overwritten.
- **Order of sources:**
  1. **Local labels (`--seed-csv`):** `drug-success-report/drugbank_approvals_smiles.csv`, which holds DrugBank's
     ClassyFire labels.
     - Matched by InChIKey (computed from the file's InChI) for 1,765 structures, then by the dataset's DrugBank ID
       for 49 more.
     - "Organic Acids", an older capitalisation found mostly on peptides, was merged into "Organic acids and
       derivatives".
     - On the 269 structures also classified by the API, the file's superclass matched in every case.
  2. **ClassyFire batch API** (`POST /queries.json`, up to 1,000 structures per query, results paged).
     - On 2026-12-11 this endpoint returned HTTP 500 for every submission, even a single structure. Lookups of
       existing entries still worked.
  3. **Lookup by InChIKey** (`GET /entities/<InChIKey>.json`) for everything still missing: 881 structures.
- **Rate limits and errors:**
  - Requests are throttled to one every 5 s, about ClassyFire's 12 per minute.
  - Transient HTTP errors are retried with exponential backoff, and network outages are waited out.
  - A structure that keeps failing is stored as unclassified, with the reason.
- **Unclassified structures (25, covering 72 programs):**
  - 13 were not in ClassyFire (HTTP 404).
  - 5 returned a persistent server error (HTTP 500).
  - 3 came back with no superclass.
  - 4 could not be parsed by RDKit.
- **Logs:** `classify_run1.log` and `classify_run2.log` are from runs that were stopped and resumed (to add the
  local labels and to change the error handling). `classify.log` is the final run.

## Panel a: bubble matrix (`panel_a_matrix.csv`)

- **x, ICD-10 chapter:** from each program's `icd10_codes` (ICD-10-CM).
  - Codes map to chapters by letter and number; D00–D49 count as neoplasms, and H00–H59 vs. H60–H95 split eye from
    ear.
  - The "special purposes" (U) codes are placed by disease, as ICD-11 does: U07.1 COVID-19 and U09.9 post-COVID
    condition → Infectious (232 programs); U07.0 vaping-related lung injury (1 program) → Respiratory.
- **Disease chapters only:** seven chapters describe circumstances rather than a disease: Pregnancy (O), Perinatal
  (P), Congenital (Q), Symptoms & signs (R), Injury & poisoning (S–T), External causes (V–Y) and Health factors (Z).
  - **Why:** the dataset's codes were matched to indications automatically, and many land in these chapters by
    mistake. For example, hypertension → P29.2 (neonatal hypertension), type 2 diabetes → O24.92 (diabetes in
    pregnancy), covid-19 → Z28.31 (underimmunization), cancer → Z85.79 (history of cancer).
  - **Rule:** their codes are ignored when a program also has a disease code. The 1,978 programs with only such codes
    go to Other.
  - **Limits:** Other therefore mixes non-disease indications (contraception, anesthesia, pregnancy, burns) with
    some diseases that were only ever mis-coded (e.g. colorectal cancer → Z15.060, genetic susceptibility). No
    indications were corrected by hand.
- **Fractional allocation:** after this rule, 1,448 programs still span more than one chapter. Each gets weight 1/k
  in each of its k chapters, so every program counts once in total (the asserted weights sum to 14,134). Approvals
  are weighted the same way.
- **y, ClassyFire superclass:** rows are ordered by program count, with Other and Unclassified last.
- **Encoding:** bubble area is the number of programs, which can be fractional. Color is the approval fraction
  (Σw·y / Σw). Combinations with no programs are left empty.
- **Color scale:** linear, from 0 to the highest cell's approval % rounded up to the next 10%. Currently that is
  0–70%; the highest cell is Unclassified × Blood & immune, at 69% of 4.8 programs. No cell is clipped.
  - The colormap is yellow-green-blue (matplotlib `YlGnBu`), starting a little past its near-white end so low values
    stay visible.
  - Most cells are 5–30% approved. On viridis these all looked purple; here they spread from pale green through mint
    to teal, and blue is left for the few high cells.
  - Bubbles have a thin grey outline so the palest ones show against the white background.
- **Folded into Other (fewer than 150 programs; applied after allocation):**
  - **Chapters:** Ear (39 programs).
  - **Superclasses:** Mixed metal/non-metal compounds, Organic Polymers, Organohalogen compounds, Homogeneous metal
    compounds, Organosulfur compounds, Lignans, Hydrocarbon derivatives, Organometallic compounds, Organic salts,
    Organic 1,3-dipolar compounds, Organophosphorus compounds.

## Panel b: development breadth (`panel_b_drugs.csv`, `panel_b_points.csv`)

- **Points:** one per drug ID (3,238).
  - x is the number of diseases investigated, on a log scale; y is the % of those labelled approved.
  - Drugs at identical (diseases investigated, number approved) coordinates are drawn as one bubble whose area is
    the number of drugs. There is no binning.
  - Bubbles for 1–4 drugs are drawn at a minimum size so they stay visible.
- **Categories:** approved only 349, unapproved only 2,178, mixed 711.
- **Legends:** in a column on the right: outcome categories, then the size key (1, 10,
  100, 500 drugs). The three largest bubbles (1,221, 427 and 270 drugs) also print their counts inside.
- **Mixed outcomes:** 711 of the 1,747 drugs investigated for ≥2 diseases (41%) have mixed outcomes.

## Draft caption

**Figure 5. Chemical and therapeutic landscape of the drug–disease development dataset.** (a) The 14,134 resolved
drug–disease programs (3,238 drugs, 4,190 diseases) by ClassyFire chemical superclass and ICD-10 chapter.

- Bubble area is the number of programs. Color is the fraction of those programs that were approved.
- Only disease chapters are shown. Programs coded solely to non-disease chapters (pregnancy, perinatal, congenital,
  symptoms, injury, external causes, health factors) and to the ear chapter are grouped as Other.
- Programs whose disease maps to several chapters are split equally across them.
- Superclasses with fewer than 150 programs are grouped as Other. Unclassified marks the 72 programs
  whose structure ClassyFire could not classify.

(b) Number of diseases investigated per drug against the percentage of those diseases with an approval.

- Bubble area is the number of drugs at each point.
- Colors mark drugs approved for every investigated disease, for none, or for some (mixed outcomes).
- 41% of drugs investigated for two or more diseases had mixed outcomes.
