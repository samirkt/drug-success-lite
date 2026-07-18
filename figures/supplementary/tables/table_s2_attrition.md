**Table S2. Cohort attrition by pipeline stage.**

| Stage | Records remaining | Removed at this stage | Source |
| --- | --- | --- | --- |
| AACT interventional studies retrieved | 196,291 studies | n/a | derived (report repo AACT cache) |
| Expanded to study x drug x condition tuples | 679,338 | n/a | pipeline.log |
| After removing placebo and healthy-volunteer rows | 596,300 | 83,038 | pipeline.log |
| Collapsed to unique drug-indication candidates | 178,035 | n/a | pipeline.log |
| After restriction to post-2009 programs | 144,731 | 33,304 | pipeline.log |
| After SMILES availability filter | 55,350 | 89,381 | pipeline.log |
| After removing unresolved (Ongoing or Unknown) programs | 31,977 | 23,373 | candidate_detail.parquet |
| After ICD-10 availability filter | 14,134 | 17,843 | ours_di.parquet |
| Of which approved / failed | 2,469 / 11,665 | n/a | ours_di.parquet |
