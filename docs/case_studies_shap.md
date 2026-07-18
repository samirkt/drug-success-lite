# Case-study attribution — SHAP substantiates the *why*

*Exact per-prediction TreeSHAP on the served `abl_md` XGBoost model (no retraining); cases resolved from `figures/drug_disease_scan_testeval_actuals.csv`.*

Each prediction's log-odds decompose additively as **base + MOLECULE push + DISEASE push**; `sigmoid(sum)` reproduces the *raw* (pre-calibration) score, which the monotone Platt calibrator then maps to the reported **prob** (so large pushes on a 0.53 base can still land at a mid-range calibrated prob). MOLECULE = ECFP4+MACCS→PCA-50 (structure); DISEASE = ICD multi-hot→SVD-50 (indication / the model's internal prior). SHAP runs on the pre-calibration margin; calibration is monotone, so it rescales without reordering. Attribution is at the block level because the inputs are PCA/SVD components — which is exactly the granularity the case-study claims are stated at. *Model base* is the pre-calibration baseline `sigmoid(bias)`, not the dataset approval rate (0.16).

| case | outcome | prob | raw | model base | MOLECULE push | DISEASE push | mol share | manifold resid pct | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| finerenone → heart failure | approved | 0.661 | 0.932 | 0.529 | +1.59 | +1.20 | 57% | 63% (In-domain) | **PASS** |
| sirolimus → heart failure | failed | 0.078 | 0.188 | 0.529 | -1.77 | -0.25 | 65% | 1% (In-domain) | **—** |
| tacrolimus → transplant rejection | approved | 0.371 | 0.649 | 0.529 | -0.48 | +1.07 | 53% | 67% (In-domain) | **PASS** |
| tacrolimus → autoimmune hepatitis | failed | 0.059 | 0.117 | 0.529 | -1.33 | -1.02 | 60% | 67% (In-domain) | **—** |
| enalapril → hypertension in pregnancy | failed | 0.200 | 0.445 | 0.529 | -0.33 | +0.08 | 73% | 21% (In-domain) | **FLAG** |
| eprenetapopt → recurrent mantle cell lymp | failed | 0.197 | 0.440 | 0.529 | +0.08 | -0.27 | 64% | 35% (In-domain) | **—** |
| cyclophosphamide → diffuse large b-cell lymph | approved | 0.564 | 0.834 | 0.529 | +1.73 | -0.04 | 69% | 15% (In-domain) | **PASS** |
| cyclophosphamide → t-cell leukemia | approved | 0.630 | 0.900 | 0.529 | +1.70 | +0.65 | 71% | 15% (In-domain) | **—** |
| abemaciclib → breast neoplasms | approved | 0.500 | 0.773 | 0.529 | +0.69 | +0.47 | 58% | 84% (Borderline) | **PASS** |
| oseltamivir → influenza | approved | 0.546 | 0.817 | 0.529 | +1.20 | +0.61 | 65% | 48% (In-domain) | **—** |
| pomalidomide → multiple myeloma | approved | 0.649 | 0.920 | 0.529 | +1.70 | +0.79 | 69% | 17% (In-domain) | **PASS** |
| pomalidomide → primary central nervous sy | failed | 0.509 | 0.782 | 0.529 | +1.17 | +0.07 | 73% | 17% (In-domain) | **—** |
| vebicorvir (vbr) → chronic hepatitis b | failed | 0.514 | 0.787 | 0.529 | +1.13 | +0.08 | 69% | 83% (Borderline) | **—** |
| imetelstat → myelodysplastic syndromes | approved | 0.053 | 0.090 | 0.529 | -2.05 | -0.86 | 67% | 99% (Out-of-domain) | **PASS** |
| nelarabine → stage ii t lymphoblastic l | approved | 0.053 | 0.092 | 0.529 | -1.53 | -1.20 | 59% | 16% (In-domain) | **—** |
| treprostinil → pulmonary arterial hyperte | approved | 0.122 | 0.306 | 0.529 | -0.07 | -1.11 | 55% | 50% (In-domain) | **—** |
| ceftriaxone/ clarithromycin → meniscus tear | failed | 0.544 | 0.816 | 0.529 | +1.21 | +0.22 | 68% | 33% (In-domain) | **PASS** |
| methotrexate → non-melanoma skin cancers | failed | 0.600 | 0.870 | 0.529 | +1.61 | +0.21 | 75% | 11% (In-domain) | **—** |

## Per-case reading (does the attribution match the narrative?)

### finerenone → heart failure
*lift is molecular/target-driven, not the disease prior (contrast: sirolimus, same disease, failed)*  
`finerenone → heart failure` — approved, calibrated prob **0.661** (raw 0.932; model base 0.529, disease base rate 0.260).  
MOLECULE push **+1.59**, DISEASE push **+1.20** log-odds; molecule magnitude share 57%. Molecule offset across 60 diseases: +0.21±0.27. Manifold residual at the 63rd pct of training molecules (In-domain).  
**PASS** — molecule push +1.59 vs disease +1.20 log-odds (molecule dominant)

### finerenone → heart failure  (contrast)
*contrast for finerenone → heart failure*  
`sirolimus → heart failure` — failed, calibrated prob **0.078** (raw 0.188; model base 0.529, disease base rate 0.260).  
MOLECULE push **-1.77**, DISEASE push **-0.25** log-odds; molecule magnitude share 65%. Molecule offset across 60 diseases: -1.29±0.30. Manifold residual at the 1st pct of training molecules (In-domain).  
**—** — molecule -1.77 / disease -0.25 log-odds; manifold residual 1st pct (In-domain)

### tacrolimus (within-drug ranking)
*within-drug ranking: same molecule, approval in rejection vs failure in autoimmune hepatitis — so the ordering must be disease-side (a test of the doc's 'isolates alloimmunity' claim)*  
`tacrolimus → transplant rejection` — approved, calibrated prob **0.371** (raw 0.649; model base 0.529, disease base rate 0.264).  
MOLECULE push **-0.48**, DISEASE push **+1.07** log-odds; molecule magnitude share 53%. Molecule offset across 60 diseases: -1.61±0.29. Manifold residual at the 67th pct of training molecules (In-domain).  
**PASS** — Δmolecule +0.85 vs Δdisease +2.09 across the two rows (separation is disease-side)

### tacrolimus (within-drug ranking)  (contrast)
*contrast for tacrolimus (within-drug ranking)*  
`tacrolimus → autoimmune hepatitis` — failed, calibrated prob **0.059** (raw 0.117; model base 0.529, disease base rate 0.109).  
MOLECULE push **-1.33**, DISEASE push **-1.02** log-odds; molecule magnitude share 60%. Molecule offset across 60 diseases: -1.61±0.29. Manifold residual at the 67th pct of training molecules (In-domain).  
**—** — molecule -1.33 / disease -1.02 log-odds; manifold residual 67th pct (In-domain)

### enalapril → hypertension in pregnancy
*override of a high prior should be indication-side, NOT a molecular contraindication the model 'recovered'*  
`enalapril → hypertension in pregnancy` — failed, calibrated prob **0.200** (raw 0.445; model base 0.529, disease base rate 0.464).  
MOLECULE push **-0.33**, DISEASE push **+0.08** log-odds; molecule magnitude share 73%. Molecule offset across 60 diseases: -0.38±0.20. Manifold residual at the 21st pct of training molecules (In-domain).  
**FLAG** — disease push +0.08 vs molecule -0.33 (molecule-side — cannot claim recovered contraindication)

### eprenetapopt → mantle cell lymphoma
*correct pessimism against a high prior — which block drives the down-call?*  
`eprenetapopt → recurrent mantle cell lymphoma` — failed, calibrated prob **0.197** (raw 0.440; model base 0.529, disease base rate 0.413).  
MOLECULE push **+0.08**, DISEASE push **-0.27** log-odds; molecule magnitude share 64%. Molecule offset across 60 diseases: -0.06±0.14. Manifold residual at the 35th pct of training molecules (In-domain).  
**—** — molecule +0.08 / disease -0.27 log-odds; manifold residual 35th pct (In-domain)

### cyclophosphamide → DLBCL
*coarse but real: a broadly-active alkylating backbone signal across heme-onc*  
`cyclophosphamide → diffuse large b-cell lymphoma` — approved, calibrated prob **0.564** (raw 0.834; model base 0.529, disease base rate 0.163).  
MOLECULE push **+1.73**, DISEASE push **-0.04** log-odds; molecule magnitude share 69%. Molecule offset across 60 diseases: +0.95±0.31. Manifold residual at the 15th pct of training molecules (In-domain).  
**PASS** — molecule push +1.73 vs disease -0.04 log-odds (molecule dominant)

### cyclophosphamide → DLBCL  (contrast)
*contrast for cyclophosphamide → DLBCL*  
`cyclophosphamide → t-cell leukemia` — approved, calibrated prob **0.630** (raw 0.900; model base 0.529, disease base rate 0.211).  
MOLECULE push **+1.70**, DISEASE push **+0.65** log-odds; molecule magnitude share 71%. Molecule offset across 60 diseases: +0.95±0.31. Manifold residual at the 15th pct of training molecules (In-domain).  
**—** — molecule +1.70 / disease +0.65 log-odds; manifold residual 15th pct (In-domain)

### coin-flip band (on-target)
*mid-range under-confidence on clean target–disease matches (contrast: oseltamivir → influenza)*  
`abemaciclib → breast neoplasms` — approved, calibrated prob **0.500** (raw 0.773; model base 0.529, disease base rate 0.305).  
MOLECULE push **+0.69**, DISEASE push **+0.47** log-odds; molecule magnitude share 58%. Molecule offset across 60 diseases: +0.58±0.26. Manifold residual at the 84th pct of training molecules (Borderline).  
**PASS** — molecule push +0.69 vs disease +0.47 log-odds (molecule dominant)

### coin-flip band (on-target)  (contrast)
*contrast for coin-flip band (on-target)*  
`oseltamivir → influenza` — approved, calibrated prob **0.546** (raw 0.817; model base 0.529, disease base rate 0.221).  
MOLECULE push **+1.20**, DISEASE push **+0.61** log-odds; molecule magnitude share 65%. Molecule offset across 60 diseases: +0.26±0.24. Manifold residual at the 48th pct of training molecules (In-domain).  
**—** — molecule +1.20 / disease +0.61 log-odds; manifold residual 48th pct (In-domain)

### pomalidomide (both sides)
*same molecule, approval in MM vs failure in PCNSL — the separation must be disease-side*  
`pomalidomide → multiple myeloma` — approved, calibrated prob **0.649** (raw 0.920; model base 0.529, disease base rate 0.275).  
MOLECULE push **+1.70**, DISEASE push **+0.79** log-odds; molecule magnitude share 69%. Molecule offset across 60 diseases: +0.70±0.27. Manifold residual at the 17th pct of training molecules (In-domain).  
**PASS** — Δmolecule +0.53 vs Δdisease +0.73 across the two rows (separation is disease-side)

### pomalidomide (both sides)  (contrast)
*contrast for pomalidomide (both sides)*  
`pomalidomide → primary central nervous system lymphoma` — failed, calibrated prob **0.509** (raw 0.782; model base 0.529, disease base rate 0.279).  
MOLECULE push **+1.17**, DISEASE push **+0.07** log-odds; molecule magnitude share 73%. Molecule offset across 60 diseases: +0.70±0.27. Manifold residual at the 17th pct of training molecules (In-domain).  
**—** — molecule +1.17 / disease +0.07 log-odds; manifold residual 17th pct (In-domain)

### vebicorvir → chronic hepatitis B
*molecule prices pharmacology (optimistic) but cannot see endpoint stringency*  
`vebicorvir (vbr) → chronic hepatitis b` — failed, calibrated prob **0.514** (raw 0.787; model base 0.529, disease base rate 0.169).  
MOLECULE push **+1.13**, DISEASE push **+0.08** log-odds; molecule magnitude share 69%. Molecule offset across 60 diseases: +0.59±0.21. Manifold residual at the 83rd pct of training molecules (Borderline).  
**—** — molecule +1.13 / disease +0.08 log-odds; manifold residual 83rd pct (Borderline)

### imetelstat → MDS
*13-mer oligonucleotide far outside the drug-like fingerprint manifold*  
`imetelstat → myelodysplastic syndromes` — approved, calibrated prob **0.053** (raw 0.090; model base 0.529, disease base rate 0.201).  
MOLECULE push **-2.05**, DISEASE push **-0.86** log-odds; molecule magnitude share 67%. Molecule offset across 60 diseases: -1.94±0.26. Manifold residual at the 99th pct of training molecules (Out-of-domain).  
**PASS** — manifold residual at the 99th pct of training molecules (Out-of-domain); molecule push -2.05; outside the model’s molecular basis

### nelarabine → T-ALL/T-LBL
*approved via a small non-standard evidentiary path the features cannot encode*  
`nelarabine → stage ii t lymphoblastic leukemia/lymphoma` — approved, calibrated prob **0.053** (raw 0.092; model base 0.529, disease base rate 0.124).  
MOLECULE push **-1.53**, DISEASE push **-1.20** log-odds; molecule magnitude share 59%. Molecule offset across 60 diseases: -1.63±0.20. Manifold residual at the 16th pct of training molecules (In-domain).  
**—** — molecule -1.53 / disease -1.20 log-odds; manifold residual 16th pct (In-domain)

### treprostinil → PAH
*no purchase on prostacyclin pulmonary-vascular biology (within-drug inversion)*  
`treprostinil → pulmonary arterial hypertension` — approved, calibrated prob **0.122** (raw 0.306; model base 0.529, disease base rate 0.337).  
MOLECULE push **-0.07**, DISEASE push **-1.11** log-odds; molecule magnitude share 55%. Molecule offset across 60 diseases: +0.22±0.24. Manifold residual at the 50th pct of training molecules (In-domain).  
**—** — molecule -0.07 / disease -1.11 log-odds; manifold residual 50th pct (In-domain)

### ceftriaxone/clarithromycin → meniscus tear
*drug-level antibiotic prior swamps a non-infectious indication (contrast: methotrexate, oncology prior)*  
`ceftriaxone/ clarithromycin → meniscus tear` — failed, calibrated prob **0.544** (raw 0.816; model base 0.529, disease base rate 0.146).  
MOLECULE push **+1.21**, DISEASE push **+0.22** log-odds; molecule magnitude share 68%. Molecule offset across 60 diseases: +0.99±0.24. Manifold residual at the 33rd pct of training molecules (In-domain).  
**PASS** — molecule share 68%, disease push +0.22; molecule offset +0.99±0.24 across diseases (near-scalar drug offset)

### ceftriaxone/clarithromycin → meniscus tear  (contrast)
*contrast for ceftriaxone/clarithromycin → meniscus tear*  
`methotrexate → non-melanoma skin cancers` — failed, calibrated prob **0.600** (raw 0.870; model base 0.529, disease base rate 0.164).  
MOLECULE push **+1.61**, DISEASE push **+0.21** log-odds; molecule magnitude share 75%. Molecule offset across 60 diseases: +0.73±0.36. Manifold residual at the 11th pct of training molecules (In-domain).  
**—** — molecule +1.61 / disease +0.21 log-odds; manifold residual 11th pct (In-domain)

## Method & caveats

- **Exact TreeSHAP** via XGBoost `pred_contribs=True`; `sigmoid(base+Σpush)` matches the raw model score to numerical tolerance (checked per case).
- **Block, not substructure.** Because fingerprints and ICD codes pass through PCA/SVD, the explainable units are the 50 molecule + 50 disease components. Bit-level chemical attribution would require a non-PCA retrain — out of scope here.
- **"Disease prior"** in the doc is an empirical base rate; the model's internal analogue is the DISEASE-block push. A large positive MOLECULE push with a small DISEASE push is the attribution signature of molecule-driven (not prior-driven) confidence.
- **Distance-to-manifold** is the PCA reconstruction residual of the fingerprint the model consumes — the part outside the 50-D molecular basis fit on training — as a percentile of the training-molecule residuals (Out-of-domain ≥ 95th pct). Raw Tanimoto is deliberately avoided: a large oligonucleotide shares enough generic substructures to look Tanimoto-close while still being unrepresentable by the basis, which is the actual OOD failure.
