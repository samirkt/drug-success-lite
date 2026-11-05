# Feasibility: pre-2019 genetic-support features (Open Targets 18.12)

Question: can OT 18.12 `genetic_association` scores be joined to enough of our drug-disease pairs to be worth
building into the model? Coverage measurement only: no features built, no model run, no pipeline files touched.
`known_drug` was never extracted (it is ChEMBL indication evidence and would leak labels).

## Run order
1. `map_targets.py` UniProt accession -> Ensembl gene (UniProt ID-mapping) -> `target_mapping.json`
2. `map_diseases.py` indication -> EFO v2018-11-15 (tiers T1 MeSH, T2a exact ICD-10, T2b 3-char ICD-10, T3 text) -> `disease_mapping.json`
3. `coverage.py` joint coverage + loss waterfall -> `coverage.json`
4. `extract_pairs.py` md5 check + pair table (`cache/ot_18_12/pairs.parquet`, gitignored) -> `pairs_summary.json`
5. `match_rate.py` real match rate against the file -> `match_rate.json`
6. `provenance.md` provenance of `has_indication_target_match`

## Results (strict tiers = T1 + T2a + T3; T2b reported separately as looser)
| | All | Train | Test |
|---|---|---|---|
| Rows | 14,134 | 11,497 | 2,637 |
| Target + disease mapped (joint coverage) | 43.7% | 46.5% | 31.9% (841) |
| At least 1 (target, EFO) pair present in OT 18.12 | 38.4% | 41.8% | 23.6% (623) |
| Non-zero `genetic_association` | 6.3% (890) | 6.8% (778) | 4.2% (112) |
| Positive rate: non-zero vs zero genetic score | 25.1% vs 17.0% | 22.6% vs 15.6% | 42.0% vs 22.9% |

Loss waterfall (all rows, strict): no target annotation 34.2%, targets annotated but none mapped 6.8%
(almost all bacterial proteins), targets mapped but disease unmapped 15.3%, covered 43.7%.
Of covered rows 88% have a pair in the file (74% in test); 14% of covered rows have a non-zero genetic score.
Direct vs propagated: 839 of 890 non-zero rows (100 of 112 in test) have a direct (target, EFO) row.
Including T2b: joint coverage 48.8% (test 37.6%), non-zero genetic 6.9% (test 4.9%).

File: md5 verified; 3,050,013 pairs, 28,386 targets, 10,053 diseases, 13.1% non-zero genetic score.

## Recommendation
Not viable as a general model feature; viable as a subgroup analysis. About 95% of test rows would carry no
genetic signal (112 of 2,637 non-zero, versus about 70 for the current features), so a model could learn little
from it. The 112 non-zero test rows are enough for a descriptive subgroup comparison, with wide CIs. The
42% vs 23% positive-rate gap is unadjusted for phase, disease area or drug.

## Caveats
- Target links (ChEMBL/DrugBank) are current-day, so a weaker temporal leak remains even with a 2018 OT snapshot.
- 302 rows have `opentargets_targets` gene symbols but no `drug_targets`; mapping symbols to Ensembl could add coverage. Not done.
- T2b maps by 3-character ICD category and often matches several EFO terms, so it is reported separately.
- Mapping tiers are exact-match only; unmapped indications include COVID-19, hepatitis C, renal impairment and TBI.
- The `has_indication_target_match` finding is in `provenance.md`.
