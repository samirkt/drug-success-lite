# Drug-disease scan — candidate case studies

*Source: `figures/drug_disease_scan_testeval_actuals.csv` — 2458 real drug-indication outcomes (589 approved / 1869 failed) across 1047 drugs.*

## Headline numbers

- **Within-drug ranking** (does an approved indication outscore a failed one for the *same drug*): AUC **0.675** (208 drugs, 1644 pairs)
- **Within-disease ranking** (does the approved drug outscore the failed drug for the *same indication*): AUC **0.695** (199 diseases, 2042 pairs)
- **Probability calibration**: expected calibration error **0.071** (0 = predicted probability equals observed approval rate)
- **Directional hits**: 1422/2458 outcomes on the correct side of the drug's median

## 1. The model ranks a single drug's indications

**Cleanest separators** — every approved indication scored above every failed one:

| drug | seen | #appr | #fail | AUC | top approvals (prob) | top failures (prob) |
| --- | --- | --- | --- | --- | --- | --- |
| meropenem 1000 mg | seen | 2 | 2 | 1.000 | infections (0.44); peritoneal dialysis associated per (0.20) | tuberculosis (0.11); patients with respiratory failure  (0.16) |
| glyceryl trinitrate | seen | 2 | 3 | 1.000 | coronary heart disease (0.43); coronary heart disease (0.28) | pulmonary edema (0.13); arterial line (0.15); pulmonary hypertension (0.15) |
| tacrolimus | seen | 4 | 6 | 1.000 | transplant;failure,kidney (0.41); transplant rejection (0.37); lung transplant (0.21) | autoimmune hepatitis (0.06); alzheimer disease (0.06); acute lymphoblastic leukemia (0.06) |
| sugammadex 100 mg/ml [bridion] | seen | 2 | 4 | 1.000 | neuromuscular blocking agents (0.33); neuromuscular blockade (0.28) | diaphragm ultrasonography (0.09); innate inflammatory response (0.10); atelectasis, postoperative (0.14) |
| salbutamol | seen | 2 | 2 | 1.000 | mild asthma (0.57); bronchiectasis (0.35) | renal colic (0.24); wheezing (0.32) |

**Inverted (challenge cases)** — the model ordered this drug's outcomes backwards:

| drug | seen | #appr | #fail | AUC | approvals (prob) | failures (prob) |
| --- | --- | --- | --- | --- | --- | --- |
| treprostinil | seen | 2 | 2 | 0.000 | idiopathic pulmonary fibrosis (0.12); pulmonary arterial hypertension (0.12) | type 1 diabetes mellitus (0.23); pulmonary hypertension due to left (0.32) |
| dabigatran 150 mg tab | seen | 3 | 2 | 0.000 | anticoagulant therapy (0.18); venous thromboembolism (0.11); anticoagulant (0.10) | health (0.24); cushing syndrome (0.45) |

## 2. The model separates drugs for the *same* disease

One indication, two drugs — the approved one scored higher (base rate can't explain this):

| indication | disease base | approved drug | prob | failed drug | prob | gap |
| --- | --- | --- | --- | --- | --- | --- |
| heart failure | 0.260 | finerenone | 0.661 | sirolimus | 0.078 | 0.583 |
| acute lymphoblastic leukemia | 0.367 | cyclophosphamide | 0.620 | tacrolimus | 0.064 | 0.556 |
| multiple myeloma | 0.275 | pomalidomide | 0.649 | diphenhydramine | 0.110 | 0.540 |
| schizophrenia | 0.170 | aripiprazole 30 mg | 0.570 | metformin 500 mg tid oral tablet | 0.052 | 0.518 |
| cystic fibrosis | 0.193 | deutivacaftor | 0.567 | fusidate | 0.081 | 0.486 |

## 3. Confident *and* correct — beyond the disease prior

**Approvals the model rated high, well above the disease base rate** (molecule-specific upside):

| drug | indication | prob | disease base | lift x | pct vs other drugs |
| --- | --- | --- | --- | --- | --- |
| cyclophosphamide | malignant pleural mesotheliomas | 0.577 | 0.114 | 5.043 | 1.000 |
| cyclophosphamide | diffuse large b-cell lymphoma | 0.562 | 0.163 | 3.453 | 0.998 |
| aripiprazole 30 mg | schizophrenia | 0.570 | 0.170 | 3.354 | 1.000 |
| midazolam | anesthesia | 0.535 | 0.150 | 3.566 | 1.000 |
| cyclophosphamide | t-cell leukemia | 0.630 | 0.211 | 2.983 | 0.997 |

**Failures the model rated low, below the disease base rate** (correctly cautious):

| drug | indication | prob | disease base | pct within drug |
| --- | --- | --- | --- | --- |
| ketamine plus usual care | dyskinesias | 0.048 | 0.375 | 0.469 |
| pioglitazone | type2 diabetes | 0.053 | 0.377 | 0.036 |
| vitamin d | heart failure | 0.049 | 0.323 | 0.987 |
| vitamin d3 | vitamin d | 0.042 | 0.279 | 0.674 |
| lupron | hematopoietic stem cell transplantation | 0.057 | 0.345 | 0.470 |

## 4. Instructive errors (report these honestly)

**Confident false positives** — failed, yet the model was optimistic above the prior:

| drug | indication | prob | disease base | pct vs other drugs |
| --- | --- | --- | --- | --- |
| venetoclax | leukemia, myeloid, acute | 0.659 | 0.201 | 1.000 |
| methotrexate | non-melanoma skin cancers | 0.600 | 0.164 | 1.000 |
| cyclophosphamide | siod | 0.549 | 0.134 | 0.999 |
| ceftriaxone/ clarithromycin | meniscus tear | 0.544 | 0.146 | 0.997 |
| ticagrelor | liver transplant; complications | 0.542 | 0.125 | 0.996 |

**Confident false negatives** — approved, yet the model rated it near the bottom:

| drug | indication | prob | disease base | pct within drug |
| --- | --- | --- | --- | --- |
| fentanyl | opioid | 0.048 | 0.250 | 0.104 |
| morphine | chronic diarrhea | 0.050 | 0.225 | 0.244 |
| imetelstat | myelodysplastic syndromes | 0.053 | 0.201 | 0.217 |
| nelarabine | stage ii t lymphoblastic leukemia/lymphoma | 0.053 | 0.124 | 0.157 |
| isoflurane | anesthesia | 0.054 | 0.150 | 0.003 |

## 5. Signal over prior — the probability carries molecule information

**Up-rated in a *low*-approval disease and approved** — the model found something specific:

| drug | indication | disease base | prob | +move |
| --- | --- | --- | --- | --- |
| cyclophosphamide | malignant pleural mesotheliomas | 0.114 | 0.577 | 0.463 |
| cyclophosphamide | t-cell leukemia | 0.211 | 0.630 | 0.419 |
| finerenone | heart failure | 0.260 | 0.661 | 0.401 |
| aripiprazole 30 mg | schizophrenia | 0.170 | 0.570 | 0.400 |
| cyclophosphamide | diffuse large b-cell lymphoma | 0.163 | 0.562 | 0.399 |

**Down-rated in a *high*-approval disease and failed** — the model overrode an optimistic prior:

| drug | indication | disease base | prob | -move |
| --- | --- | --- | --- | --- |
| zinc | traumatic olfactory nerve injury with anosmia (diagnosis) | 0.411 | 0.078 | 0.333 |
| chloride 0.9% inhl 3ml | wrist disease | 0.411 | 0.094 | 0.317 |
| enalapril | hypertension in pregnancy | 0.464 | 0.205 | 0.259 |
| eprenetapopt | recurrent mantle cell lymphoma | 0.413 | 0.197 | 0.216 |
| iloperidone | bipolar i disorder | 0.430 | 0.245 | 0.185 |

## 6. The probabilities are meaningful frequencies

Reliability table — grouping outcomes by predicted probability, the observed approval rate tracks the prediction (ECE = 0.071):

| prob bin | n | mean predicted | observed approval rate | gap |
| --- | --- | --- | --- | --- |
| 0.00-0.10 | 897 | 0.071 | 0.089 | 0.018 |
| 0.10-0.20 | 851 | 0.142 | 0.209 | 0.068 |
| 0.20-0.30 | 366 | 0.240 | 0.374 | 0.134 |
| 0.30-0.40 | 189 | 0.348 | 0.487 | 0.138 |
| 0.40-0.50 | 92 | 0.440 | 0.533 | 0.093 |
| 0.50-0.60 | 49 | 0.547 | 0.837 | 0.290 |
| 0.60-0.70 | 14 | 0.634 | 0.857 | 0.224 |

**The coin-flip band (0.40-0.60):** 141 outcomes, 64% approved — a ~0.5 output genuinely means *uncertain*. Matched exemplars where the same number went both ways:

_Approved in-band:_
| drug | indication | prob | disease base |
| --- | --- | --- | --- |
| abemaciclib | breast neoplasms | 0.500 | 0.305 |
| difamilast | atopic dermatitis | 0.497 | 0.340 |
| oseltamivir | influenza infection | 0.497 | 0.312 |
| zanubrutinib | lymphoma, mantle-cell | 0.505 | 0.413 |
| ivosidenib, venetoclax, azacitidine | treatment | 0.507 | 0.512 |

_Failed in-band:_
| drug | indication | prob | disease base |
| --- | --- | --- | --- |
| rabeprazole | chronic gastritis | 0.494 | 0.146 |
| pomalidomide | primary central nervous system lymphoma | 0.509 | 0.279 |
| empagliflozin 10 mg | acromegaly | 0.490 | 0.226 |
| empagliflozin 10 mg | type2 diabetes | 0.489 | 0.377 |
| vebicorvir (vbr) | chronic hepatitis b | 0.513 | 0.169 |
