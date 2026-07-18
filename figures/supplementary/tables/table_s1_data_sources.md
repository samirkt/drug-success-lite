**Table S1. Data-source versions and retrieval dates.**

| Resource | Version or snapshot date | Retrieved | Used for |
| --- | --- | --- | --- |
| ClinicalTrials.gov via AACT | live database query (ctgov schema; no dated dump) | 2026-05-28 | Trial ingestion, program reconstruction |
| openFDA Drug Labeling API | bulk dumps stamped 2026-04-15 to 2026-04-17; local SQLite mirror built 2026-05-08 | 2026-04-15 / 2026-05-08 | Indication-level approval labels |
| DrugBank | no release number recorded; export file dated 2026-04-24 | 2026-04-24 | Drug name normalization, SMILES |
| ChEMBL | CHEMBL36 | 2026-04-24 | Structure lookup, target annotations |
| Open Targets Platform | 25.03 | 2026-05-28 | Target annotations, target-disease evidence |
| Reactome | v96 | 2026-05-21 | Pathway annotations |
| MeSH | no standalone version; from AACT browse_conditions and mesh_terms | 2026-05-28 | Condition normalization |
| ICD-10-CM (NLM Clinical Tables API) | API v3, live endpoint, no edition stamp | 2026-05-28 | Disease coding |
| ADMET-AI | 2.0.1 | n/a | ADMET property prediction |
| RDKit | 2026.3.1 (pipeline) / 2026.3.3 (modeling) | n/a | Fingerprint generation |
