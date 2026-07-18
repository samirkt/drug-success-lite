Tier 1 — Successes (confident, correct, mechanistically legible)
finerenone → heart failure (0.661; disease base 0.260; approved)
Verified: FDA approved finerenone (Kerendia) for HF with LVEF ≥40% on the strength of the Phase III FINEARTS-HF trial, which showed a 16% relative risk reduction in the composite of CV death and total HF events. It is the first nonsteroidal mineralocorticoid receptor antagonist approved for this population; MRs are expressed in cardiomyocytes and endothelial cells, and finerenone mitigates cardiac fibrosis and inflammation.
Why the model is likely right: it moved +0.40 above the disease prior for a molecule whose target is expressed in the diseased tissue. Pair it with the same-disease contrast already in your scan — sirolimus → heart failure at 0.078 (failed), an mTOR-inhibiting immunosuppressant with no cardiac-remodeling rationale. Gap 0.583, and the base rate cannot explain it. Pace-cmePharmacy Times
tacrolimus, within-drug ranking (AUC 1.000)
Approvals: transplant/kidney failure 0.41, transplant rejection 0.37, lung transplant 0.21. Failures: autoimmune hepatitis 0.06, Alzheimer's 0.06, ALL 0.06.
Why it's the strongest within-drug case: the demoted indications are not random — they're all immune- or CNS-adjacent, i.e. superficially plausible for a calcineurin inhibitor. The model still correctly isolates T-cell–mediated alloimmunity as the setting where tacrolimus works. That's discrimination within a plausible neighborhood, not just against noise.
enalapril → hypertension in pregnancy (0.205; disease base 0.464; failed)
The model overrode an unusually optimistic disease prior by −0.26. ACE inhibitors carry a boxed warning for fetal toxicity and are contraindicated in pregnancy — the one hypertension population where an otherwise first-line antihypertensive must not be used.
Caveat worth stating in the paper: this is a striking result, but claim it carefully. Show a feature attribution before asserting the model "recovered a contraindication"; it may be driven by indication-side features rather than molecular ones.
eprenetapopt → recurrent mantle cell lymphoma (0.197; disease base 0.413; failed)
Verified: the pivotal Phase 3 of eprenetapopt plus azacitidine in TP53-mutant MDS failed its primary endpoint of complete remission, and the drug was subsequently placed on clinical hold in myeloid and lymphoid malignancies. CR was 33% vs 22% for azacitidine alone, p = .13.
Why it matters: correct pessimism is rarer and harder than correct optimism, and this one is against a high prior. Reviewers reward it. PharmaLiveBioSpace

Tier 2 — Nuanced successes (right side, but the confidence or the reason deserves comment)
cyclophosphamide → DLBCL (0.562; base 0.163) and → T-cell leukemia (0.630; base 0.211)
Correct, and correct for a real reason: cyclophosphamide is the "C" in CHOP/R-CHOP. But be candid — the model scores cyclophosphamide high across many oncology indications (see its appendix proposals). The learned signal is closer to "broadly active alkylating backbone in a hematologic malignancy" than to indication-specific pharmacology. Report it as a genuine but coarse-grained success. That framing is more defensible than claiming fine discrimination, and it sets up Tier 4.
The coin-flip band is systematically under-confident — and this is a quantitative finding, not just anecdote.
Your reliability table shows the 0.50–0.60 bin has a mean prediction of 0.547 against an observed approval rate of 0.837 (n = 49) — the largest gap in the table. The in-band exemplars corroborate it: abemaciclib → breast neoplasms (0.500, approved; CDK4/6 inhibitor), oseltamivir → influenza (0.497, approved; neuraminidase inhibitor, exact target match). Both are clean target–disease matches that the model refused to commit to.
Recommended claim: the model's mid-range outputs are conservative, and the shortfall concentrates precisely where a molecule has a validated on-target rationale. This connects a case study to your ECE analysis and gives you a real, defensible limitation.

Tier 3 — Nuanced failures (wrong, but wrong for a reason you can name)
pomalidomide — the same molecule on both sides. This is the single most valuable pairing in the file for your unit-of-analysis argument.

→ multiple myeloma: 0.649, approved (vs diphenhydramine at 0.110, failed — premedication, not therapy)
→ primary CNS lymphoma: 0.509, failed, base 0.279

The model learned pomalidomide's real IMiD activity and then over-transferred it into a different disease compartment. Molecular features are, by construction, constant across both rows. Everything that separates the outcomes lives on the indication side — which is exactly the claim your manuscript makes about approval being a property of the pair. You get to demonstrate the thesis using a success and a failure of the same drug, with no appeal to label noise.
vebicorvir → chronic hepatitis B (0.513; base 0.169; failed)
Verified: Assembly Bio's Phase 2 extension (Study 211) — the field's first core-inhibitor combination study assessing off-treatment response — did not achieve a meaningful rate of sustained virologic response. 22 of 23 HBeAg-negative and 17 of 18 HBeAg-positive patients relapsed after discontinuation, against a stated 15% SVR24 bar.
Why the model was wrong, precisely: vebicorvir is a well-behaved oral small molecule that genuinely suppresses virus on treatment. What killed it is endpoint stringency — functional cure requires durable response off therapy, and cccDNA persists. Molecular, ADMET, and target features price pharmacology; they cannot see how hard the regulatory endpoint is. This is the cleanest available illustration of that limitation. PLOS + 2
ticagrelor → liver transplant complications (0.542; base 0.125; failed)
A P2Y12 inhibitor with a large approved cardiovascular footprint. The failure is driven by benefit–risk in a bleeding-prone, hepatically-impaired population — a context variable, not a molecular one. Same lesson as vebicorvir, different axis (safety-in-context rather than endpoint).

Tier 4 — Outright failures (label unambiguous, model badly wrong)
imetelstat → myelodysplastic syndromes (0.053; base 0.201; approved) — the modality boundary.
Verified: FDA approved imetelstat (Rytelo), an oligonucleotide telomerase inhibitor, on June 6, 2024 for low- to intermediate-1 risk MDS with transfusion-dependent anemia, on the basis of the randomized placebo-controlled IMerge trial, with an ≥8-week RBC transfusion-independence rate of 39.8% vs 15% for placebo.
Why: imetelstat is a 13-mer oligonucleotide. ECFP4 fingerprints and MolFormer embeddings are built for drug-like small molecules; the representation is close to meaningless here, and ADMET predictors are far outside their training domain. This is your best domain-of-applicability case, and it argues for an explicit modality filter (or an abstention rule) at inference time. FDAOnclive
nelarabine → T-lymphoblastic leukemia/lymphoma (0.053; base 0.124; approved) — the regulatory-pathway blind spot.
Verified: accelerated approval on October 28, 2005 for relapsed/refractory T-ALL/T-LBL after at least two prior regimens, based on induction of complete response, from two single-arm Phase 2 trials (one pediatric, one adult). Converted to regular approval in July 2019.
Why: orphan indication, tiny single-arm trials, surrogate endpoint. A trial-agnostic feature set has no channel through which to observe accelerated-approval eligibility, and the sparse trial footprint reads as weak evidence. Nelarabine and imetelstat together define a coherent failure mode — the model underprices drugs that reach approval through small, non-standard evidentiary paths. HemOnc.org + 2
isoflurane → anesthesia (0.054; base 0.150; approved; the drug's own lowest-ranked indication, pct 0.003)
Two-sided out-of-distribution: a small volatile halogenated ether far outside drug-like chemical space, paired with an indication token that names an intended pharmacological effect rather than a disease. Cheap to explain, hard to argue with.
treprostinil — a full inversion (within-drug AUC 0.000)
Verified: inhaled treprostinil (Tyvaso) was approved for PAH in 2009 and for PH-ILD in 2021. Yet the model scores PAH at 0.12 while ranking "pulmonary hypertension due to left [heart]" at 0.32 — a failed indication, and correctly failed, since prostanoids are not indicated in Group 2 PH — and type 1 diabetes at 0.23. Both labels are right; the ordering is exactly backwards. The model has no purchase on prostacyclin pulmonary-vascular biology, and is distracted by near-duplicate indication strings. CHEST Physician

One handling note: the file's treprostinil → IPF row is also tagged approved, but the TETON results only published in NEJM in March 2026. Anchor the case study on the PAH row, which is unambiguous back to 2009, and leave IPF out unless it sits cleanly inside your temporal split. Unither

ceftriaxone/clarithromycin → meniscus tear (0.544; base 0.146; failed) — drug-level prior swamping a weak indication signal.
Your appendix makes the diagnosis for you: the model's top proposed indications for this combination are UTI (0.63), UTI (0.63), surgical site infection (0.62). It has learned "antibiotic ⇒ high approval probability" as a near-scalar drug-level offset and carries it into a non-infectious orthopedic indication. methotrexate → non-melanoma skin cancers (0.600, failed) is the same pathology with an oncology prior. Together they show that when disease features are uninformative, the drug-level component dominates — which is a direct, testable prediction you can confirm with an ablation.

What this buys you, and two housekeeping notes
The featured set — finerenone/sirolimus, tacrolimus, enalapril, eprenetapopt, cyclophosphamide, the coin-flip band, pomalidomide on both sides, vebicorvir, imetelstat, nelarabine, treprostinil, ceftriaxone/clarithromycin — gives you a coherent arc rather than a list. The successes are cases where molecular structure and target biology are the causal drivers of approval. The failures cluster into three named mechanisms: modality/chemical OOD (imetelstat, isoflurane), information the features cannot encode (endpoint stringency for vebicorvir, regulatory pathway for nelarabine, safety-in-context for ticagrelor), and drug-level prior swamping weak indication features (ceftriaxone, methotrexate). That's a limitations section that reads as scientific self-knowledge rather than apology.
