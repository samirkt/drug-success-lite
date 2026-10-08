# Drug-disease scan — candidate case studies

*Source: `figures_v3/drug_disease_scan_testeval_actuals.csv` — 2458 real drug-indication outcomes (589 approved / 1869 failed) across 1047 drugs.*

## Headline numbers

- **Within-drug ranking** (does an approved indication outscore a failed one for the *same drug*): AUC **0.713** (208 drugs, 1644 pairs)
- **Within-disease ranking** (does the approved drug outscore the failed drug for the *same indication*): AUC **0.732** (199 diseases, 2042 pairs)
- **Probability calibration**: expected calibration error **0.083** (0 = predicted probability equals observed approval rate)
- **Directional hits**: 1519/2458 outcomes on the correct side of the drug's median

## 1. The model ranks a single drug's indications

**Cleanest separators** — every approved indication scored above every failed one:

| drug | seen | #appr | #fail | AUC | top approvals (prob) | top failures (prob) |
| --- | --- | --- | --- | --- | --- | --- |
| ibrutinib | seen | 2 | 2 | 1.000 | waldenstrom macroglobulinemia (0.29); waldenstrom macroglobulinemia (0.23) | coronavirus induced disease-2019 ( (0.08); aplastic anemia (0.16) |
| salbutamol | seen | 2 | 2 | 1.000 | mild asthma (0.63); bronchiectasis (0.23) | renal colic (0.20); wheezing (0.21) |
| oseltamivir | seen | 2 | 4 | 1.000 | influenza (0.62); influenza infection (0.61) | pulmonary infection (0.20); covid 19 (0.28); st elevation myocardial infarction (0.36) |
| midazolam | seen | 2 | 14 | 1.000 | anesthesia (0.66); anesthesia, general (0.43) | sickle cell disease (0.04); pain, neuropathic (0.04); chronic obstructive pulmonary dise (0.04) |
| loratadine 10 mg | seen | 2 | 4 | 1.000 | allergic conjunctivitis (0.31); common cold (0.29) | eosinophilic esophagitis (0.07); lymphangioleiomyomatosis (0.12); covid19 (0.16) |

**Inverted (challenge cases)** — the model ordered this drug's outcomes backwards:

| drug | seen | #appr | #fail | AUC | approvals (prob) | failures (prob) |
| --- | --- | --- | --- | --- | --- | --- |
| dabigatran 150 mg tab | seen | 3 | 2 | 0.000 | anticoagulant therapy (0.18); anticoagulant (0.12); venous thromboembolism (0.06) | health (0.19); cushing syndrome (0.27) |
| treprostinil | seen | 2 | 2 | 0.000 | pulmonary arterial hypertension (0.12); idiopathic pulmonary fibrosis (0.11) | type 1 diabetes mellitus (0.14); pulmonary hypertension due to left (0.35) |

## 2. The model separates drugs for the *same* disease

One indication, two drugs — the approved one scored higher (base rate can't explain this):

| indication | disease base | approved drug | prob | failed drug | prob | gap |
| --- | --- | --- | --- | --- | --- | --- |
| heart failure | 0.260 | finerenone | 0.722 | l arginine | 0.072 | 0.650 |
| multiple myeloma | 0.275 | pomalidomide | 0.695 | diphenhydramine | 0.066 | 0.629 |
| acute lymphoblastic leukemia | 0.367 | cyclophosphamide | 0.685 | tacrolimus | 0.057 | 0.628 |
| anesthesia | 0.150 | midazolam | 0.665 | morphine | 0.039 | 0.626 |
| schizophrenia | 0.170 | aripiprazole 30 mg | 0.651 | metformin 500 mg tid oral tablet | 0.041 | 0.610 |

## 3. Confident *and* correct — beyond the disease prior

**Approvals the model rated high, well above the disease base rate** (molecule-specific upside):

| drug | indication | prob | disease base | lift x | pct vs other drugs |
| --- | --- | --- | --- | --- | --- |
| cyclophosphamide | malignant pleural mesotheliomas | 0.620 | 0.114 | 5.421 | 0.999 |
| midazolam | anesthesia | 0.665 | 0.150 | 4.434 | 1.000 |
| rivastigmine transdermal system | parkinson disease | 0.540 | 0.106 | 5.078 | 0.997 |
| cyclophosphamide | diffuse large b-cell lymphoma | 0.658 | 0.163 | 4.042 | 0.999 |
| aripiprazole 30 mg | schizophrenia | 0.651 | 0.170 | 3.828 | 1.000 |

**Failures the model rated low, below the disease base rate** (correctly cautious):

| drug | indication | prob | disease base | pct within drug |
| --- | --- | --- | --- | --- |
| ketamine plus usual care | dyskinesias | 0.038 | 0.375 | 0.161 |
| vitamin d | heart failure | 0.038 | 0.323 | 0.705 |
| midazolam | dyskinesias | 0.045 | 0.375 | 0.323 |
| lupron | hematopoietic stem cell transplantation | 0.044 | 0.345 | 0.427 |
| vitamin d3 | vitamin d | 0.038 | 0.279 | 0.802 |

## 4. Instructive errors (report these honestly)

**Confident false positives** — failed, yet the model was optimistic above the prior:

| drug | indication | prob | disease base | pct vs other drugs |
| --- | --- | --- | --- | --- |
| venetoclax | leukemia, myeloid, acute | 0.727 | 0.201 | 1.000 |
| methotrexate | non-melanoma skin cancers | 0.651 | 0.164 | 1.000 |
| lurasidone | urinary tract infections | 0.636 | 0.424 | 0.980 |
| empagliflozin 10 mg | epilepsy | 0.595 | 0.245 | 0.997 |
| pomalidomide | primary central nervous system lymphoma | 0.589 | 0.279 | 0.991 |

**Confident false negatives** — approved, yet the model rated it near the bottom:

| drug | indication | prob | disease base | pct within drug |
| --- | --- | --- | --- | --- |
| fentanyl | opioid | 0.039 | 0.250 | 0.133 |
| famotidine | eosinophilic esophagitis | 0.042 | 0.125 | 0.015 |
| morphine | chronic diarrhea | 0.043 | 0.225 | 0.893 |
| clonidine group | blood pressure | 0.044 | 0.132 | 0.222 |
| lupron | prostate adenocarcinoma | 0.045 | 0.155 | 0.487 |

## 5. Signal over prior — the probability carries molecule information

**Up-rated in a *low*-approval disease and approved** — the model found something specific:

| drug | indication | disease base | prob | +move |
| --- | --- | --- | --- | --- |
| midazolam | anesthesia | 0.150 | 0.665 | 0.515 |
| cyclophosphamide | malignant pleural mesotheliomas | 0.114 | 0.620 | 0.506 |
| cyclophosphamide | diffuse large b-cell lymphoma | 0.163 | 0.658 | 0.495 |
| cyclophosphamide | t-cell leukemia | 0.211 | 0.701 | 0.490 |
| aripiprazole 30 mg | schizophrenia | 0.170 | 0.651 | 0.481 |

**Down-rated in a *high*-approval disease and failed** — the model overrode an optimistic prior:

| drug | indication | disease base | prob | -move |
| --- | --- | --- | --- | --- |
| aspirin | treatment | 0.512 | 0.152 | 0.360 |
| zinc | traumatic olfactory nerve injury with anosmia (diagnosis) | 0.411 | 0.083 | 0.328 |
| enalapril | hypertension in pregnancy | 0.464 | 0.139 | 0.326 |
| chloride 0.9% inhl 3ml | wrist disease | 0.411 | 0.098 | 0.313 |
| beraprost  tablets | essential hypertension | 0.413 | 0.216 | 0.196 |

## 6. The probabilities are meaningful frequencies

Reliability table — grouping outcomes by predicted probability, the observed approval rate tracks the prediction (ECE = 0.083):

| prob bin | n | mean predicted | observed approval rate | gap |
| --- | --- | --- | --- | --- |
| 0.00-0.10 | 1246 | 0.064 | 0.103 | 0.039 |
| 0.10-0.20 | 612 | 0.141 | 0.243 | 0.103 |
| 0.20-0.30 | 238 | 0.245 | 0.412 | 0.167 |
| 0.30-0.40 | 151 | 0.342 | 0.457 | 0.115 |
| 0.40-0.50 | 96 | 0.449 | 0.615 | 0.166 |
| 0.50-0.60 | 69 | 0.543 | 0.623 | 0.080 |
| 0.60-0.70 | 42 | 0.652 | 0.952 | 0.300 |
| 0.70-0.80 | 4 | 0.713 | 0.750 | 0.037 |

**The coin-flip band (0.40-0.60):** 165 outcomes, 62% approved — a ~0.5 output genuinely means *uncertain*. Matched exemplars where the same number went both ways:

_Approved in-band:_
| drug | indication | prob | disease base |
| --- | --- | --- | --- |
| deucravacitinib | psoriasis | 0.501 | 0.340 |
| tacrolimus | transplant rejection | 0.502 | 0.264 |
| ubrogepant 50mg tab | migraine with aura | 0.505 | 0.297 |
| cenobamate | epilepsy, generalized | 0.495 | 0.229 |
| norepinephrine | maternal hypotension | 0.505 | 0.268 |

_Failed in-band:_
| drug | indication | prob | disease base |
| --- | --- | --- | --- |
| tenofovir alafenamide | hepatitis d | 0.500 | 0.109 |
| ceftriaxone/ clarithromycin | covid-19 respiratory infection | 0.501 | 0.213 |
| ertugliflozin 5 mg | heart failure, diastolic | 0.501 | 0.170 |
| nintedanib | pneumoconiosis coal | 0.497 | 0.159 |
| tofacitinib | polymyalgia rheumatica | 0.493 | 0.172 |

## Appendix — top model-proposed indications for the featured drugs

(highest-scored indications the model proposed for each drug, ★ = has a real outcome)

- **aripiprazole 30 mg** → depressive disorder (0.71); oral contraceptives (0.71); anticoagulants (0.71)
- **aspirin** → stroke (0.66); urinary tract infections (0.59); pulmonary embolism (0.57)
- **beraprost  tablets** → chronic rhinosinusitis (diagnosis) (0.41); heterozygous familial hypercholester (0.30); hypercholesterolemia (0.30)
- **ceftriaxone/ clarithromycin** → infection (0.72); urinary tract infections (0.70); pelvic inflammatory disease (0.69)
- **cenobamate** → partial epilepsy (0.60★); amoebiasis (0.60); heart failure (0.60)
- **chloride 0.9% inhl 3ml** → cardiac arrest (0.16); atopic dermatitis (0.11); iron deficiency anemia (0.10)
- **clonidine group** → rosacea (0.13); acute lymphoblastic leukemia (0.12); carcinoma (0.11)
- **cyclophosphamide** → chronic rhinosinusitis (diagnosis) (0.71); chronic lymphocytic leukemia in remi (0.71); b-cell prolymphocytic leukemia (0.71)
- **dabigatran 150 mg tab** → pulmonary embolism (0.65); bleeding (0.63); urinary tract infections (0.62)
- **deucravacitinib** → chronic rhinosinusitis (diagnosis) (0.61); meningococcal infections (0.51); psoriasis (0.51★)
- **empagliflozin 10 mg** → heart failure (0.70); urinary tract infections (0.66); chronic rhinosinusitis (diagnosis) (0.65)
- **enalapril** → systolic heart failure (0.56); congestive heart failure acute (0.56); chronic heart failure (0.56)
- **ertugliflozin 5 mg** → hypertensive heart disease (0.64); essential hypertension (0.62); chronic rhinosinusitis (diagnosis) (0.61)
- **famotidine** → migraine (0.26); epilepsy, complex partial (0.24); epilepsy, idiopathic generalized (0.24)
- **fentanyl** → chronic rhinosinusitis (diagnosis) (0.15); heart failure (0.08); carcinoma (0.07)
- **finerenone** → heart failure (0.72★); heart diseases (0.68); hypertensive heart disease (0.60)
- **ibrutinib** → chronic rhinosinusitis (diagnosis) (0.69); acute lymphoblastic leukemia (0.65); leukemia (0.65)
- **ketamine plus usual care** → meningitis, meningococcal (0.06); meningococcal infections (0.06); essential hypertension (0.06)
- **loratadine 10 mg** → chronic rhinosinusitis (diagnosis) (0.61); bronchopulmonary dysplasia (0.58); neonatal respiratory distress syndro (0.58)
- **lupron** → chronic rhinosinusitis (diagnosis) (0.20); type2 diabetes mellitus (0.19); septic shock (0.15)
- **lurasidone** → chronic rhinosinusitis (diagnosis) (0.66); urinary tract infections (0.64); bipolar disorder (0.64)
- **methotrexate** → acute lymphoblastic leukemia (0.71); b-cell lymphoma (0.71); large b-cell lymphoma (0.71)
- **midazolam** → anesthesia (0.66★); labor analgesia (0.49); opiates (0.49)
- **morphine** → chronic rhinosinusitis (diagnosis) (0.14); cough (0.08); headache (0.07)
- **nintedanib** → idiopathic pulmonary fibrosis (0.66); lung diseases, interstitial (0.65); acute lymphoblastic leukemia (0.63)
- **norepinephrine** → hypotension, orthostatic (0.57); blood pressure (0.57★); resistant hypertension (0.53)
- **oseltamivir** → influenza a (0.63); influenza (0.62★); influenza a virus (0.62)
- **pomalidomide** → multiple myeloma (0.69★); multiple myeloma in relapse (0.69); peripheral t cell lymphoma (0.68)
- **rivastigmine transdermal system** → chronic rhinosinusitis (diagnosis) (0.64); migraine (0.58); partial epilepsy (0.57)
- **salbutamol** → mild persistent asthma (0.64); mild persistent asthma, uncomplicate (0.64); asthma (0.63)
- **tacrolimus** → kidney transplant rejection (0.52); heart transplant rejection (0.51); lung transplant rejection (0.51)
- **tenofovir alafenamide** → cirrhosis (0.55); chronic hepatitis b (0.52); chronic hepatitis b (0.52)
- **tofacitinib** → ankylosing spondylitis (0.64); chronic rhinosinusitis (diagnosis) (0.64); urinary tract infections (0.63)
- **treprostinil** → chronic rhinosinusitis (diagnosis) (0.70); heart failure (0.63); pulmonary hypertension (0.60)
- **ubrogepant 50mg tab** → migraine (0.63); epilepsy, complex partial (0.62); lennox-gastaut syndrome (0.62)
- **venetoclax** → acute myeloid leukemia (0.73★); chronic lymphocytic leukemia (0.73); acute lymphoblastic leukemia (0.72)
- **vitamin d** → end stage renal disease (0.06); hyperparathyroidism (0.05); secondary hyperparathyroidism (0.05)
- **vitamin d3** → end stage renal disease (0.06); hyperparathyroidism (0.05); secondary hyperparathyroidism (0.05)
- **zinc** → atopic dermatitis (0.09); iron deficiency anemia (0.09); chronic rhinosinusitis (diagnosis) (0.08★)
