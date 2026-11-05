# Provenance of `has_indication_target_match`

## What it is
- `has_indication_target_match` is True on exactly the 4,091 rows where `opentargets_indication_max_phase` is non-null, and False on all others (checked on all 14,134 rows: 0 disagreements, both splits).
- So it records "Open Targets lists this drug–indication pair", not "a target of this drug is genetically linked to this disease." Nothing about genetics is involved in setting the flag.
- The builder code for these columns is not in this repo. `git log -S` lists commits `3815233`, `7801c8d`, `e46a639` and `e6ab877` as touching the column name, and a grep finds it only in the `dsm/features.py` and `repro/src/features.py` feature lists. The Open Targets columns are therefore taken as-is from the dataset file.
- Open Targets' drug–indication evidence comes from ChEMBL's clinical-stage indication records (phase 0–4, with 4 = approved). This is my understanding of Open Targets and was not re-checked against its documentation in this task.

## Relation to the label (descriptive only, no model fit)

| Split | Rows | Flag True | Positive rate if True / False | AUROC(flag) | AUROC(max phase, none = −1) |
|---|---|---|---|---|---|
| all | 14,134 | 28.9% | 21.4% / 15.9% | 0.539 | 0.566 |
| train | 11,497 | 30.5% | 20.2% / 14.2% | 0.547 | 0.578 |
| test | 2,637 | 22.2% | 28.7% / 22.2% | 0.531 | 0.546 |

- Max phase 4 ("approved for this indication" in the source) has a 63% positive rate. All 496 positives with max phase 4 have outcome "Approved", but 288 rows with max phase 4 are labelled negative (e.g. yohimbine / erectile dysfunction, vildagliptin / type 2 diabetes), so it is not a tautology with our label.
- Only the binary flag is a model input (`TargetGroup`, `dsm/features.py:150`). `opentargets_indication_max_phase` is not a feature. The flag's own association with the label is weak (AUROC 0.53–0.55), and the strong signal is in max phase 4.

## Contamination assessment
- **Temporal:** the `opentargets_*` columns come from a current Open Targets release (not a pre-2019 snapshot). A pair listed as approved in ChEMBL today may have been approved after the 2019 split cutoff, so the flag can carry post-cutoff knowledge about test-set pairs. This holds for `opentargets_genetic_score` too.
- **Label-derived:** our `y` is built from FDA label evidence, while the flag is built from ChEMBL indication records. The two sources overlap heavily for approved drugs, so the flag partly encodes label information.
- **Effect size:** small as a binary feature, as the AUROCs above show.

## Which results are affected
The `target` group feeds `abl_target`, `abl_mdt`, `abl_mdtp`, `abl_mdtpa` (the "full" reference) and the logreg/rf equivalents. It does not feed `abl_md` (the served model), `abl_molecule`, `abl_disease`, `abl_admet`, `abl_pathway`, `abl_mda` or `abl_mdp`. Nothing was rerun for this report.

Recommended: either exclude `has_indication_target_match` from the target group and rerun the affected ablations, or state its provenance explicitly wherever those results are quoted.
