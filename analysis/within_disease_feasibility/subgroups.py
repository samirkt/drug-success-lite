"""Disease-key -> subgroup map (CNS, solid/heme oncology, rare, antibacterial) and the non-specific-key list.

Row-level mesh_condition_tree_numbers is the union over a candidate's trials, so it is noisy ("anemia" rows carry
C04 because their trials also listed a cancer). Oncology and antibacterial labels therefore come from the key's name.
CNS adds the key's OWN MeSH trees (present on >= 50% of its rows). All exclusions below were hand-reviewed against
the printed key lists; disease_subgroups.csv is the audit trail. Labels may overlap (glioma is solid + CNS).
Rare is a proxy: the data has no prevalence or orphan-designation field (see README).
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
MONDO_REFS = REPO / "txgnn/vendor/TxGNN/txgnn/data_splits/mondo_references.csv"
MONDO_NODES = REPO / "txgnn/vendor/TxGNN/txgnn/data_splits/kg_grouped_diseases.csv"

HEME_RE = re.compile(r"leuk[a]?emi|lymphoma|myeloma|myelodysplas|myelofibrosis|polycythemia vera|thrombocythemia"
                     r"|waldenstrom|hodgkin|myeloproliferative|hematologic neoplasm|hematological malignan|bone marrow neoplasm"
                     r"|blast crisis|refractory, with excess of blasts|plasmacytoma|neoplasms, plasma cell|mycosis fungoides|sezary"
                     r"|mastocytosis|plasmacytoid dendritic|interdigitating|immunoblastic lymphadenopathy")
SOLID_RE = re.compile(r"carcinoma|cancer|neoplasm|tumou?r|sarcoma|melanoma|gliom|glioblastoma|blastoma|mesothelioma"
                      r"|metasta|astrocytoma|chordoma|thymoma|malignan")
CNS_RE = re.compile(r"alzheimer|parkinson|epilep|seizure|schizophren|bipolar|depressi|anxiety|multiple sclerosis|migraine"
                    r"|\bstroke\b|dementia|huntington|amyotrophic|autis|adhd|attention deficit|psychos|psychotic|insomnia|narcolep"
                    r"|delirium|tourette|ischemic attack|traumatic brain|brain injur|spinal cord injur|spinal muscular|cerebral|encephal"
                    r"|meningitis|opioid use|cocaine|alcohol use|substance use|obsessive|panic|ptsd|post-traumatic|anhedonia"
                    r"|psychomotor agitation|behavior, addictive|glioblastoma|gliom|brain neoplasm|central nervous system neoplasm")
BACT_RE = re.compile(r"bacter|tubercul|gonorrh|chlamyd|syphilis|staphylo|streptoc|pseudomonas|e\. ?coli|escherichia|helicobacter"
                     r"|clostridi|c\. ?difficile|mrsa|anthrax|leprosy|lyme|borreli|typhoid|cholera|legionell|mycoplasma|acinetobacter"
                     r"|klebsiella|enterococ|mycobacter|impetigo|pertussis|shigell|salmonell|gram-negative|gram-positive|listeri"
                     r"|pneumococ|meningococ|burkholderia|bartonella|plague|diphtheria|dysentery, bacillary|yaws|trachoma|relapsing fever"
                     r"|enterocolitis, pseudomembranous|erysipelas|furunculosis|folliculitis|tuberculoma")
BACT_SYNDROME_RE = re.compile(r"sepsis|septic|urinary tract infection|pyelonephritis|pneumonia|cellulitis|skin and skin structure|skin infection"
                              r"|intra-?abdominal infection|peritonitis|endocarditis|osteomyelitis|otitis media|surgical wound infection"
                              r"|cross infection|community-acquired infection|joint infection|arthritis, infectious|prosthe.*infection|abscess|appendicitis")
ANTIBACTERIAL_DRUG_RE = re.compile(r"bacterial|penicillin-binding|dna gyrase|topoisomerase iv|peptidoglycan|mycobacteri|mycolic"
                                   r"|\b30s\b|\b50s\b|cillin\b|\bcef|\bceph|penem\b|floxacin\b|cycline\b|\bsulfa|mycin\b|linezolid|tedizolid"
                                   r"|bedaquiline|isoniazid|rifamp|rifapent|rifabut|rifaxim|pyrazinamide|ethambutol|colistin|polymyxin"
                                   r"|metronidazole|fidaxomicin|aztreonam|bactam\b|trimethoprim|nitrofurantoin|fosfomycin")

NOT_HEME: set[str] = {"mast cell activation disorders"}
ONC_UNSPECIFIED = {"neoplasms", "cancer", "neoplasm metastasis", "malignant disease", "neoplasm, residual", "neoplastic cells, circulating",
                   "lymphatic metastasis", "neoplasm", "malignancy", "malignant neoplasm", "tumor", "tumors", "cancers"}
NOT_SOLID = {"cancer pain", "pleural effusion, malignant", "malignant ascites", "giant cell tumor of tendon sheath",
             "benign neoplasm of pancreas", "tumor lysis syndrome", "hyperthermia, malignant", "cancer survivors", "neoplasms, radiation-induced",
             "hypertension, malignant", "tumor necrosis", "paraneoplastic syndromes"}
NOT_CNS = {"erectile dysfunction", "premature ejaculation", "acromegaly", "glycogen storage disease type ii", "fabry disease", "gaucher disease",
           "hyperprolactinemia", "recurrence", "abdominal neoplasms", "multiple endocrine neoplasia type 1", "giant cell arteritis",
           "hypotension, orthostatic", "aortic valve disease", "medication adherence", "antipsychotic", "antipsychotics", "carotid stenosis",
           "carotid artery diseases", "hepatic insufficiency", "chemical and drug induced liver injury", "end stage liver disease", "cyclopia sequence",
           "bone resorption", "disease attributes", "acute disease", "amblyopia", "bardet-biedl syndrome", "toxoplasmosis, congenital",
           "pituitary acth hypersecretion", "acth syndrome, ectopic", "nelson syndrome", "pituitary neoplasms", "hyperpituitarism",
           "hepatitis, infectious canine", "choroidal effusions", "aneurysm, ruptured", "disorders of sex development", "enuresis", "nocturnal enuresis",
           "dyspareunia", "encopresis", "elimination disorders", "sexual dysfunctions, psychological", "neurogenic bowel", "hyperacusis", "asthenia",
           "lethargy", "fatigue syndrome, chronic", "phenylketonurias", "urea cycle disorders, inborn", "ornithine carbamoyltransferase deficiency disease",
           "homocystinuria", "galactosemias", "peroxisome biogenesis disorders", "peroxisomal disorders", "mitochondrial diseases", "niemann-pick disease, type a",
           "digeorge syndrome", "hyperammonemia", "birth injuries", "asphyxia neonatorum", "cerebral palsy (non-spastic)", "post-traumatic headache (non-brain)",
           "autonomic dysreflexia", "brain death", "disruptive", "leigh disease", "kearns-sayre syndrome", "melas syndrome", "lesch-nyhan syndrome",
           "cerebral adrenoleukodystrophy (metabolic)", "antipsychotic drug", "depression, chemical", "respiratory depression", "myocardial depression",
           "bone marrow depression", "post-traumatic osteoarthritis", "disease"}
NOT_BACT_STRICT = {"intestinal failure", "hidradenitis suppurativa", "neglected diseases", "chemical and drug induced liver injury", "elephantiasis, filarial",
                   "arachnoiditis", "rheumatic fever", "community-acquired infections", "mycetoma", "acquired immunodeficiency syndrome"}
NOT_BACT_BROAD = {"pneumonia, viral", "sars pneumonia", "candida sepsis", "lymphoid interstitial pneumonia", "idiopathic interstitial pneumonias",
                  "pneumonia, aspiration"}
NOT_RARE = {"arthritis, rheumatoid", "lymphoma", "lymphoma, non-hodgkin", "tuberculosis", "essential hypertension", "acute lung injury", "malaria", "cystitis, interstitial",
            "alopecia", "arthritis, psoriatic", "cardiomyopathy, hypertrophic", "cardiomyopathy, dilated", "spondylitis, ankylosing", "barrett esophagus", "carcinoma, hepatocellular",
            "non-alcoholic fatty liver disease", "essential tremor", "leishmaniasis", "lymphedema", "central serous chorioretinopathy", "asperger syndrome", "vasculitis",
            "celiac disease", "leprosy", "polymyalgia rheumatica", "endophthalmitis", "enterocolitis, necrotizing", "glioma", "hemorrhagic fever, ebola", "serotonin syndrome",
            "meniere disease", "cleft palate", "postural orthostatic tachycardia syndrome", "pouchitis", "bronchopulmonary dysplasia", "coccidioidomycosis", "typhoid fever",
            "filariasis", "rabies", "oral submucous fibrosis", "aspergillosis", "loiasis", "hellp syndrome", "cholestasis, intrahepatic", "respiratory distress syndrome, newborn",
            "encephalitis, viral", "schistosomiasis", "cryptosporidiosis", "stevens-johnson syndrome", "relapsing fever", "osteonecrosis", "rheumatic fever", "placental insufficiency",
            "plague", "tourette syndrome", "cysticercosis", "colitis, microscopic", "colitis, lymphocytic", "colitis, collagenous", "chondromalacia patellae", "cholera",
            "burning mouth syndrome", "asphyxia neonatorum", "arachnoiditis", "ancylostomiasis", "diphtheria", "elephantiasis, filarial", "mycetoma", "mucocutaneous lymph node syndrome",
            "meningitis, pneumococcal", "meningitis, meningococcal", "glomerular disease", "toxoplasmosis, congenital", "retinopathy of prematurity", "lymphangioma", "neurofibroma",
            "hydatidiform mole", "nasopharyngeal carcinoma", "acute-graft-versus-host disease"}
EXTRA_RARE = {"multiple myeloma", "myelodysplastic syndromes", "polycythemia vera", "leukemia, myelogenous, chronic, bcr-abl positive", "hemoglobinuria, paroxysmal",
              "lymphohistiocytosis, hemophagocytic", "mesothelioma", "neurofibromatosis 1", "neurofibromatosis 2", "tuberous sclerosis", "lymphangioleiomyomatosis",
              "cholangitis, sclerosing", "pemphigus", "purpura, thrombocytopenic, idiopathic", "muscular atrophy, spinal", "muscular dystrophies", "scleroderma, systemic", "scleroderma, diffuse",
              "epidermolysis bullosa", "hereditary sensory and autonomic neuropathies", "adrenoleukodystrophy", "hepatolenticular degeneration", "glycogen storage disease type ii",
              "hepatitis d", "graft vs host disease", "amyloidosis", "immunoglobulin light-chain amyloidosis", "cerebral adrenoleukodystrophy", "carcinoma, merkel cell", "gastrointestinal stromal tumors",
              "phenylketonurias", "urea cycle disorders, inborn", "ornithine carbamoyltransferase deficiency disease", "homocystinuria", "galactosemias",
              "peroxisome biogenesis disorders", "leigh disease", "kearns-sayre syndrome", "lymphoma, t-cell, peripheral", "lymphoma, t-cell, cutaneous", "lymphoma, extranodal nk-t-cell",
              "amyloidosis, hereditary, transthyretin-related", "amyloid neuropathies, familial", "mucopolysaccharidoses", "mucopolysaccharidosis i", "mucopolysaccharidosis iv",
              "severe combined immunodeficiency", "limb-girdle muscular dystrophy, type 2c", "muscular dystrophies, limb-girdle", "dysautonomia, familial", "thalassemia",
              "cryopyrin-associated periodic syndromes", "behcet syndrome", "hermanski-pudlak syndrome", "systemic carnitine deficiency", "camurati-engelmann syndrome",
              "baetz-greenwalt syndrome", "glycogen storage disease id", "myopathies, nemaline", "mitochondrial myopathies", "familial primary pulmonary hypertension",
              "telomeric 22q13 monosomy syndrome", "congenital methemoglobinemia", "sickle cell disease without crisis", "nephritis, hereditary", "bronchiolitis obliterans syndrome",
              "factor 8 deficiency, acquired"}

# Keys that are not a specific disease: procedures, generic/administrative terms, organ-system or tumor umbrellas.
# A comparison inside one of these is not a same-disease comparison. Sensitivity definition D_specific drops them.
NON_SPECIFIC = {"disease", "neoplasms", "cancer", "carcinoma", "infections", "communicable diseases", "inflammation", "safety", "treatment", "health", "elderly", "pediatric",
                "effect of drug", "drug effect", "drug use", "complication", "surgery", "fasting", "body weight", "death", "behavior", "motor activity", "agnosia", "critical illness",
                "chronic disease", "disease progression", "disease attributes", "heart rate", "recurrence", "emergencies", "all", "ad", "breast feeding", "pregnancy", "pregnancy related",
                "sleep", "hysterectomy", "cesarean section", "cardiac surgery", "sedation", "contraception", "wounds and injuries", "fibrosis", "acute disease", "heparin", "tracheostomy",
                "hemodialysis", "kidney transplant", "stem cell transplantation", "hematopoietic stem cell transplantation", "virus diseases", "cardiovascular diseases",
                "digestive system diseases", "lung diseases", "liver diseases", "kidney diseases", "heart diseases", "autoimmune diseases", "hematologic diseases", "genital diseases, female",
                "genital diseases, male", "musculoskeletal diseases", "endocrine system diseases", "mental disorders", "central nervous system diseases", "brain diseases",
                "connective tissue diseases", "joint diseases", "spinal diseases", "immune system diseases", "neglected diseases", "malignant disease", "neoplasm metastasis",
                "hematologic neoplasms", "congenital abnormalities", "chromosome aberrations", "other infectious diseases", "medication adherence", "bone diseases", "anus diseases",
                "colonic diseases", "pleural diseases", "lymphatic diseases", "hemic and lymphatic diseases", "skin diseases", "eye diseases", "nervous system diseases", "metabolic diseases",
                "respiratory tract diseases", "gastrointestinal diseases", "vascular diseases", "urologic diseases", "ischemia", "syndrome", "drug", "drugs", "patients", "healthy", "volunteers",
                "healthy volunteers", "healthy participants", "normal", "adult", "children", "aged", "pharmacokinetics", "bioequivalence", "tolerance", "drug tolerance", "drug interactions",
                "antipsychotic", "antipsychotics", "cicatrix", "edema", "hypoxia", "fever", "emergence", "anesthesia"}
NON_SPECIFIC_RE = re.compile(r"anesthesia|anaesthesia|transplant")


# Antitumor/immunosuppressant "-mycin" names and sulfasalazine match ANTIBACTERIAL_DRUG_RE but are not antibacterials.
NOT_ANTIBACTERIAL_DRUG_RE = re.compile(r"rapamycin|mitomycin|bleomycin|dactinomycin|plicamycin|doxorubicin|daunomycin|sulfasalazine|streptozocin|ascomycin")


def is_specific(key: str) -> bool:
    return key not in NON_SPECIFIC and not NON_SPECIFIC_RE.search(key)


def _tokens(s: str) -> str:
    return " ".join(sorted(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()))


def orphanet_keys(keys) -> set[str]:
    """Keys whose name matches (token-sorted, exact) a MONDO disease with an Orphanet xref in TxGNN's vendored files."""
    refs = pd.read_csv(MONDO_REFS, dtype=str)
    orph = set(refs.loc[refs.ontology == "Orphanet", "mondo_id"].str.lstrip("0"))
    nodes = pd.read_csv(MONDO_NODES, dtype=str)
    nodes = nodes[~nodes.node_id.str.contains("_")]
    hit = {_tokens(n) for n, i in zip(nodes.node_name, nodes.node_id) if i.lstrip("0") in orph}
    return {k for k in keys if _tokens(k) in hit}


def build(df: pd.DataFrame) -> pd.DataFrame:
    """df needs dis, mesh_condition_tree_numbers. One row per key with boolean subgroup columns."""
    orph = orphanet_keys(df["dis"].unique())
    rows = []
    for k, trees in df.groupby("dis")["mesh_condition_tree_numbers"]:
        c = Counter(t for v in trees if v is not None for t in set(v))
        own = sorted(t for t, n in c.items() if n / len(trees) >= 0.5)
        tree_cns = any(t.startswith(("C10.228", "F03")) for t in own)
        heme = bool(HEME_RE.search(k)) and k not in NOT_HEME
        unspec = k in ONC_UNSPECIFIED
        solid = bool(SOLID_RE.search(k)) and not heme and not unspec and k not in NOT_SOLID
        cns = (bool(CNS_RE.search(k)) or tree_cns) and k not in NOT_CNS
        strict = (bool(BACT_RE.search(k)) or any(t.startswith("C01.252") for t in own)) and k not in NOT_BACT_STRICT
        broad = strict or (bool(BACT_SYNDROME_RE.search(k)) and k not in NOT_BACT_BROAD)
        rare_raw = k in orph
        rare = (rare_raw and k not in NOT_RARE) or k in EXTRA_RARE
        rows.append(dict(dis=k, rows=len(trees), own_trees=";".join(own), specific=is_specific(k), cns=cns, solid_onc=solid, heme_onc=heme,
                         onc_unspecified=unspec, rare_curated=rare, rare_nononc=rare and not (heme or solid), rare_orphanet_raw=rare_raw,
                         antibacterial_strict=strict, antibacterial_broad=broad))
    return pd.DataFrame(rows)
