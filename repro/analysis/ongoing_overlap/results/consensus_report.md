# Consensus analysis of ongoing programs: Drug-Disease Model vs Opus 5.5 and Sol 5.6

Gemini was also run and is not part of this analysis. ChemAP (a molecule-only model, not an LLM) is shown as an extra comparator.

## 1. Per-program forecasts

`forecasts.csv`: 1,696 rows, columns candidate_id, drug, disease, start_year, nct_ids, model_prob, opus_5_5_prob, sol_5_6_prob, chemap_prob. model_prob is the Drug-Disease Model's calibrated approval probability; the LLM values are the probabilities they returned (they are on different scales, so compare ranks, not values).

## 2. LLM versions and query dates

The exact model versions and chat product are NOT recorded in the project files. The table gives the names embedded in the output file names and when each file was added to the project (which is not necessarily when the LLM was queried); **the author must supply the exact model/version, product (web app or API), settings and query date.**

| forecaster | output file | file added to project | exact model/version and query date |
|---|---|---|---|
| Opus 5.5 | claude_opus5.5_output.csv | 2026-10-01 23:40 | [AUTHOR TO FILL IN] |
| Sol 5.6 | openai_sol5.6_output.csv | 2026-10-01 23:41 | [AUTHOR TO FILL IN] |

## 3. Prompt and information given to the LLMs

Each LLM received one attached CSV (`llm_input.csv`, 1,769 rows: candidate_id, drug, indication) and this prompt, verbatim. The CSV contained only the drug name as recorded in the trial registry and the disease name. No model scores, trial phase, sponsor, dates or outcomes were provided. The 73 programs later found to be already approved were in the file the LLMs saw and were removed afterwards.

```
You are a drug-development analyst. The attached CSV (llm_input.csv) lists drug-indication programs
that are still in clinical development, so their outcome is not yet known. For every row, estimate
the probability (0 to 1) that the drug is eventually approved by the FDA for that indication.

Use your own knowledge of the drug, the disease and the development landscape. Do not assume any
model scores exist. Do not look up current trial results; use what you know.

Output: write a downloadable CSV file named predictions.csv with exactly one row per input row and
the header
candidate_id,prob,rationale
Copy candidate_id exactly as given. Keep each rationale under 15 words. Include ALL rows; do not
stop early or sample. If you cannot create a file, reply with the CSV in blocks of 200 rows and wait
for me to say "continue" between blocks. When you finish, state how many rows you wrote.
```

## 4. Rank correlations (Spearman)

95% intervals come from resampling drugs (programs of one drug are not independent).

| pair | Spearman | 95% interval |
|---|---|---|
| Drug-Disease Model vs Opus 5.5 | 0.32 | 0.25 to 0.39 |
| Drug-Disease Model vs Sol 5.6 | 0.09 | 0.01 to 0.17 |
| Drug-Disease Model vs ChemAP | -0.18 | -0.27 to -0.10 |
| Opus 5.5 vs Sol 5.6 | 0.16 | 0.07 to 0.26 |
| Opus 5.5 vs ChemAP | -0.37 | -0.45 to -0.28 |
| Sol 5.6 vs ChemAP | 0.01 | -0.06 to 0.08 |

## 5. Top-20% overlap (339 programs per forecaster, of 1,696)

The 20% cutoff is a convention for this table, and results depend on the cutoff: the top-100 analysis in results_summary.md finds weaker overlap, so report both. Each forecaster's top 20% has exactly 339 programs. Two random top-20% sets would share about 68 programs (Jaccard about 0.11). Averages over 200 random tie-breaks.

| pair | programs in both | Jaccard |
|---|---|---|
| Drug-Disease Model vs Opus 5.5 | 122.9 | 0.22 |
| Drug-Disease Model vs Sol 5.6 | 85.4 | 0.14 |
| Drug-Disease Model vs ChemAP | 45.0 | 0.07 |
| Opus 5.5 vs Sol 5.6 | 102.4 | 0.18 |
| Opus 5.5 vs ChemAP | 21.5 | 0.03 |
| Sol 5.6 vs ChemAP | 54.5 | 0.09 |

## 6. Bottom-20% overlap (339 programs per forecaster)

| pair | programs in both | Jaccard |
|---|---|---|
| Drug-Disease Model vs Opus 5.5 | 103.9 | 0.18 |
| Drug-Disease Model vs Sol 5.6 | 90.7 | 0.15 |
| Drug-Disease Model vs ChemAP | 33.2 | 0.05 |
| Opus 5.5 vs Sol 5.6 | 112.0 | 0.20 |
| Opus 5.5 vs ChemAP | 10.8 | 0.02 |
| Sol 5.6 vs ChemAP | 67.9 | 0.11 |

## 7. Consensus counts

Three forecasters agreeing by chance would give about 13.5 programs.

| group | programs (mean over tie-breaks) | by chance |
|---|---|---|
| Drug-Disease Model and both LLMs all in their top 20% (consensus high) | 40.1 | 13.5 |
| Drug-Disease Model and both LLMs all in their bottom 20% (consensus low) | 52.6 | 13.5 |
| Drug-Disease Model in top 20%, both LLMs in bottom 20% | 6.1 | 13.5 |
| Drug-Disease Model in bottom 20%, both LLMs in top 20% | 11.0 | 13.5 |
| all four incl. ChemAP in top 20% | 0.0 | 2.7 |
| all four incl. ChemAP in bottom 20% | 0.0 | 2.7 |

In the fixed tie-break used for the lists below: 41 consensus-high, 53 consensus-low, 5 model-high/LLMs-low, 9 model-low/LLMs-high.

## 8. The programs (percentiles in brackets; full rationales and NCT IDs in `consensus_programs.csv`)

### Consensus successes (ranked by the lowest percentile among the three, highest first)

| # | drug | disease | start | Drug-Disease Model | Opus 5.5 | Sol 5.6 | ChemAP |
|---|---|---|---|---|---|---|---|
| 1 | Fosmanogepix IV infusion | invasive mold infections | 2025 | 0.57 (p99) | 0.40 (p97) | 0.20 (p93) | 0.07 (p3) |
| 2 | Mitapivat | sickle cell disease | 2022 | 0.32 (p90) | 0.40 (p97) | 0.19 (p89) | 0.48 (p14) |
| 3 | Mitapivat | sickle cell disease | 2020 | 0.62 (p100) | 0.40 (p97) | 0.19 (p89) | 0.48 (p14) |
| 4 | Rilzabrutinib | sickle cell disease | 2025 | 0.33 (p91) | 0.10 (p89) | 0.19 (p89) | 0.32 (p9) |
| 5 | Paltusotine | carcinoid syndrome | 2025 | 0.31 (p90) | 0.50 (p98) | 0.19 (p89) | 0.40 (p12) |
| 6 | Tacrolimus Extended Release Oral Tablet [Envarsus] | lung transplant; complications | 2023 | 0.41 (p95) | 0.08 (p88) | 0.55 (p100) | 0.98 (p65) |
| 7 | Ecopipam | tourette syndrome | 2023 | 0.27 (p87) | 0.45 (p98) | 0.19 (p89) | 0.76 (p31) |
| 8 | Cefiderocol | bacterial infections | 2024 | 0.26 (p86) | 0.40 (p97) | 0.20 (p93) | 0.37 (p10) |
| 9 | Orelabrutinib High dose | mantle cell lymphoma | 2023 | 0.26 (p86) | 0.07 (p87) | 0.60 (p100) | 0.54 (p22) |
| 10 | Lenalidomide | indolent b-cell non-hodgkin lymphoma | 2020 | 0.55 (p98) | 0.05 (p85) | 0.55 (p100) | 0.98 (p75) |

### Consensus failures (ranked by the highest percentile among the three, lowest first)

| # | drug | disease | start | Drug-Disease Model | Opus 5.5 | Sol 5.6 | ChemAP |
|---|---|---|---|---|---|---|---|
| 1 | Vitamin D3 (Cholecalciferol) | diffuse large b-cell lymphoma | 2021 | 0.04 (p0) | 0.01 (p7) | 0.08 (p2) | 0.99 (p98) |
| 2 | Sodium Chloride (NaCl) 0.9 % | pulmonary hypertension | 2026 | 0.05 (p8) | 0.00 (p1) | 0.08 (p2) | 0.70 (p29) |
| 3 | Vitamin D | pre-eclampsia | 2025 | 0.04 (p2) | 0.01 (p7) | 0.11 (p8) | 0.99 (p89) |
| 4 | Vitamin D | sarcopenia | 2026 | 0.04 (p0) | 0.01 (p7) | 0.11 (p8) | 0.99 (p89) |
| 5 | Vitamin D | hypocalcemia | 2021 | 0.04 (p2) | 0.01 (p7) | 0.11 (p8) | 0.99 (p89) |
| 6 | Vitamin D | intracerebral hemorrhage | 2026 | 0.04 (p2) | 0.01 (p7) | 0.11 (p8) | 0.99 (p89) |
| 7 | Sodium Chloride 0.9% for Injection, Preservative Free | trigeminal neuralgia | 2024 | 0.04 (p7) | 0.00 (p1) | 0.11 (p8) | 0.70 (p29) |
| 8 | Saline solution 0.9% of sodium chloride | pneumonia | 2024 | 0.04 (p7) | 0.00 (p1) | 0.11 (p8) | 0.70 (p29) |
| 9 | 0.9% sodium chloride (normal saline) | idiopathic pulmonary fibrosis | 2026 | 0.04 (p6) | 0.00 (p1) | 0.11 (p8) | 0.70 (p29) |
| 10 | Sodium Chloride (NaCl) 0.9 % | chronic obstructive pulmonary disease (copd) | 2026 | 0.04 (p6) | 0.00 (p1) | 0.11 (p8) | 0.70 (p29) |

### Drug-Disease Model high, both LLMs low (ranked by the model's probability)

| # | drug | disease | start | Drug-Disease Model | Opus 5.5 | Sol 5.6 | ChemAP |
|---|---|---|---|---|---|---|---|
| 1 | tributyrin | parkinson disease | 2022 | 0.25 (p85) | 0.01 (p7) | 0.09 (p3) | 0.53 (p21) |
| 2 | Celecoxib 200mg | parkinson disease | 2023 | 0.24 (p84) | 0.01 (p16) | 0.09 (p3) | 0.98 (p69) |
| 3 | Nicotinamide | chronic lymphocytic leukemia | 2022 | 0.24 (p83) | 0.01 (p7) | 0.08 (p2) | 0.98 (p74) |
| 4 | Metformin and clemastine in combination | multiple sclerosis | 2022 | 0.23 (p82) | 0.01 (p16) | 0.10 (p6) | 0.47 (p14) |
| 5 | Nicotinamide riboside | heart failure, systolic | 2020 | 0.21 (p80) | 0.01 (p7) | 0.08 (p2) | 0.84 (p35) |

### Drug-Disease Model low, both LLMs high (ranked by mean LLM percentile)

| # | drug | disease | start | Drug-Disease Model | Opus 5.5 | Sol 5.6 | ChemAP |
|---|---|---|---|---|---|---|---|
| 1 | Capsaicin 8% patch | neuropathic pain | 2024 | 0.04 (p7) | 0.30 (p95) | 0.24 (p97) | 0.50 (p19) |
| 2 | Psilocybin | treatment resistant depression | 2021 | 0.04 (p6) | 0.15 (p92) | 0.34 (p99) | 0.49 (p17) |
| 3 | IVA337 | nash - nonalcoholic steatohepatitis | 2021 | 0.04 (p4) | 0.30 (p95) | 0.20 (p93) | 0.93 (p46) |
| 4 | Nuwiq (low dose protocol) | hemophilia a | 2022 | 0.05 (p18) | 0.50 (p98) | 0.19 (p89) | 0.88 (p37) |
| 5 | 129Xe | cystic fibrosis | 2022 | 0.04 (p5) | 0.30 (p95) | 0.19 (p89) | 0.89 (p38) |
| 6 | Saroglitazar Magnesium 2 mg | nonalcoholic steatohepatitis | 2021 | 0.05 (p10) | 0.10 (p89) | 0.20 (p93) | 0.36 (p10) |
| 7 | Motixafortide | sickle cell disease | 2023 | 0.04 (p4) | 0.10 (p89) | 0.19 (p89) | 0.93 (p44) |
| 8 | Cenerimod | lupus erythematosus, systemic | 2022 | 0.05 (p16) | 0.30 (p95) | 0.18 (p82) | 0.48 (p16) |
| 9 | Pazopanib | hereditary hemorrhagic telangiectasia | 2023 | 0.05 (p15) | 0.08 (p88) | 0.19 (p89) | 0.16 (p5) |

## 9. Programs analysed and excluded

- Ongoing programs in the release data: 23,373
- with a molecular structure and at least one ICD-10 code: 8,910
- and earliest trial started after 2019: 4,907
- and at least one trial currently recruiting or active (sent to the LLMs): 1,769
- excluded because the drug already has a US label for the disease (approximate check, `excluded_approved.csv`): 73
- **analysed: 1,696 programs (843 distinct drugs)**

LLM output integrity (rows returned, unusable values, duplicate ids, input programs missing from the reply):

| LLM | rows returned | missing/out-of-range probabilities | duplicate ids | input programs missing |
|---|---|---|---|---|
| Opus 5.5 | 1,769 | 0 | 0 | 0 |
| Sol 5.6 | 1,769 | 0 | 0 | 0 |

No program was dropped because an LLM failed, refused or returned an unusable value; each LLM returned a valid probability for every program it was sent.
