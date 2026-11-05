# Within-disease feasibility: results

Counts only, from existing data; no models were trained. Reproduce with `uv run python analysis/within_disease_feasibility/run.py`.

**Units.** Disease = `example_id` suffix (repo convention). Drug = canonical SMILES (molecule). A comparison = one approved drug x one failed drug in the same disease. "Test" = the 2,637 temporal-test rows; "full" = all 14,134 modeling rows. Rows are not comparisons.

**Checks.** The script asserts the repo's 212 drugs / 1,721 within-drug comparisons. A separate plain-Python recount matched the test, full and both-unseen numbers below. Stored ECFP4 matched RDKit Morgan (radius 2, 2048 bits) on 300 of 300 sampled molecules.

## 1. Within-disease cohort

Eligible disease = at least 1 approved and at least 1 failed distinct molecule.

| View | Eligible diseases | Of which >=2 approved and >=2 failed | Comparisons | No drug reused* |
|---|---|---|---|---|
| Full | 727 of 2,267 | 371 | 52,336 | 875 |
| Full, drug-grouped 5-fold, both drugs in the same held-out fold (mean of 10 repeats) | 207 per fold | | 10,443 (10,322-10,545) | |
| Test | 205 of 999 | 59 | 1,831 | 230 |
| Test, at least one drug unseen in train | | | 405 | |
| Test, **both drugs unseen in train** | 20 | 2 | **45** | 19 |
| Test, mature (start <= 2021) | 85 | 16 | 609 | |
| Test, mature, both unseen | 1 | 0 | 2 | |

*Largest set of comparisons in which no molecule appears twice, across all diseases.

Sensitivity:
* Excluding non-specific keys ("neoplasms", "disease", "anesthesia"...): full 651 diseases / 40,532; test 177 / 1,523; test both unseen 18 / 40.
* Keying drugs by `example_id` prefix instead of molecule: test 1,885, but both unseen rises to 126. Most of that gap is the same molecule under a new drug key, so 126 overstates drug-disjoint evidence.
* Disease = identical ICD set: test 208 / 2,280; both unseen 21 / 46. ICD sets can merge unrelated keys.

Concentration: the top 3 test diseases hold 20% of comparisons (covid-19 1 x 166, anemia 3 x 44, diabetes mellitus 5 x 15), and the top 10 hold 40%.

## 2. Molecular precedent

Precedent = a different molecule, same disease, with an earlier first registered trial start.

ECFP is computable for every row, so similarity never limits coverage. The limit is whether an earlier drug exists, and how similar it is.

| Precedent tier | Test (n=2,637) | Full (n=14,134) |
|---|---|---|
| **Any earlier drug** | **87.5%** | 80.1% |
| From the train split | 85.2% | 79.6% |
| Earlier drug's trials completed before target start | 82.3% | 63.1% |
| Earlier failed drug | 86.0% | 77.9% |
| Earlier approved drug | 63.2% | 52.8% |
| Both an approved and a failed earlier drug | 61.7% | 50.6% |
| Approved, from train | 53.3% | 50.9% |
| Approved, trials completed before target start | 44.8% | 29.8% |
| Nearest precedent Tanimoto >= 0.2 | 29.8% | 22.4% |
| >= 0.3 | 12.2% | 8.9% |
| >= 0.5 | 5.3% | 3.4% |
| >= 0.7 | 1.7% | 1.2% |
| Median nearest Tanimoto | 0.167 | 0.154 |

Other cuts of "any earlier drug" (test): specific-disease rows 86.2% (n=2,293), unseen molecules 96.4% (n=250), within-disease-eligible rows 97.0% (n=1,345). Adding programs outside the modeling set to the pool (ongoing, no ICD code) gives 91.4%, with 17.2% at Tanimoto >= 0.3.

Limits:
* "Earlier" is the first registered trial in this data, which starts in 2009. It is not the drug's true history.
* The data has no approval dates, so "approved" is the status today. Even the completed-before tier may use an approval that came after the target program started, so treat it as a proxy for outcomes known at the time.

## 3. Subgroups

WD = within-disease. Both-unseen is test only. Labels can overlap; for example, glioma is both solid and CNS.

| Subgroup | Scope | Rows (appr / fail) | Molecules | WD diseases | WD comparisons | Both unseen | Within-drug comparisons | Any target % | Open Targets target % | Reactome % |
|---|---|---|---|---|---|---|---|---|---|---|
| CNS | test | 284 (58 / 226) | 213 | 26 | 122 | 4 | 17 | 61 | 61 | 59 |
| | full | 1,899 (303 / 1,596) | 803 | 88 | 6,442 | | 703 | 71 | 70 | 68 |
| Solid oncology | test | 77 (22 / 55) | 75 | 7 | 64 | 4 | 0 | 64 | 60 | 60 |
| | full | 501 (89 / 412) | 349 | 24 | 2,246 | | 51 | 70 | 70 | 67 |
| Heme oncology | test | 114 (53 / 61) | 85 | 11 | 153 | 18 | 1 | 65 | 63 | 62 |
| | full | 928 (231 / 697) | 439 | 49 | 5,772 | | 437 | 72 | 71 | 69 |
| Oncology, type unspecified | test | 21 (5 / 16) | 21 | 1 | 60 | 2 | 0 | 52 | 57 | 52 |
| | full | 214 (45 / 169) | 201 | 2 | 6,135 | | 2 | 75 | 73 | 73 |
| Rare (curated proxy) | test | 173 (56 / 117) | 144 | 16 | 143 | 16 | 12 | 68 | 63 | 65 |
| | full | 1,339 (235 / 1,104) | 714 | 79 | 4,979 | | 397 | 71 | 69 | 67 |
| Rare, non-oncology | test | 103 (26 / 77) | 93 | 8 | 34 | 1 | 3 | 68 | 61 | 64 |
| | full | 793 (117 / 676) | 503 | 49 | 1,348 | | 116 | 71 | 67 | 65 |
| Antibacterial, named bacterial disease | test | 37 (20 / 17) | 35 | 4 | 40 | 2 | 1 | 54 | 27 | 38 |
| | full | 228 (85 / 143) | 154 | 18 | 870 | | 57 | 63 | 17 | 36 |
| Antibacterial, adding syndromes (sepsis, UTI...) | test | 68 (28 / 40) | 57 | 7 | 49 | 2 | 7 | 57 | 31 | 43 |
| | full | 471 (142 / 329) | 258 | 31 | 1,529 | | 201 | 61 | 21 | 41 |
| Same, antibacterial drugs only | test | 28 (18 / 10) | 22 | 3 | 8 | 0 | 5 | 61 | 4 | 32 |
| | full | 254 (115 / 139) | 96 | 25 | 617 | | 186 | 67 | 2 | 40 |

ADMET columns are non-null on 100% of rows in every subgroup, so ADMET does not limit any subgroup. `admet_BBB_Martins` >= 0.5 on 77% of CNS test rows and 81% of CNS full rows. Indication-matched genetic support is 0-6% everywhere and 0% for antibacterials.

**Solid tumors are mostly missing from the modeling set.** Labeled candidates without an ICD code are dropped, and that falls heavily on solid tumors:
* Rows kept: breast 27 of 226, NSCLC 10 of 186, prostate 1 of 110, pancreatic 0 of 71. AML, myeloma, Alzheimer's and schizophrenia keep every row.
* Solid oncology overall: 501 of 5,902 labeled rows (test 77 of 1,468), and 2,246 of 28,149 WD comparisons (test 64 of 1,052).
* Across all diseases, 17,843 of 31,977 labeled candidates are dropped. Including them gives 93,563 full and 3,780 test comparisons, 82 of them both unseen. The current model can't score those rows, because it needs ICD codes.

**Subgroup definitions** (`subgroups.py`; every key's labels are in `disease_subgroups.csv`):
* Oncology and antibacterial labels come from the disease name, because row-level MeSH trees are too noisy.
* CNS also uses each key's own MeSH trees (C10.228, F03). It includes psychiatry and addiction, and excludes pain and peripheral neuropathy.
* Rare is only a proxy, because the data has no prevalence or orphan-designation field. It starts from exact-name matches to MONDO diseases with an Orphanet xref in TxGNN's files (raw: test 234 rows / 190 comparisons, full 1,490 / 6,722), then applies hand-made exclusions and additions.
* The exclusion and rare lists are hand-reviewed judgment calls, so treat subgroup counts as approximate.
