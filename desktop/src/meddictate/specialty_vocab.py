"""Specialty-specific clinical vocabularies, phonetic fixes, and ASR prompts.

Each specialty pack provides:
- `prompt`: concise clinical context prompt for Whisper models
- `phonetic_fixes`: multi-word / spoken-abbreviation / common mishearing fixes
- `terms`: specialty-specific drugs, diagnoses, procedures, labs, and anatomy
  used by the <1 ms fuzzy matcher in `MedicalVocabCorrector`
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SpecialtyPack:
    name: str
    prompt: str
    phonetic_fixes: dict[str, str]
    terms: tuple[str, ...]


SPECIALTY_PACKS: dict[str, SpecialtyPack] = {
    "general": SpecialtyPack(
        name="general",
        prompt=(
            "Clinical dictation note. Chief complaint, HPI, PMH, ROS, physical exam, assessment and plan. "
            "Medications: lisinopril, metformin, atorvastatin, apixaban, metoprolol, omeprazole, albuterol, levothyroxine. "
            "Labs: CBC, BMP, CMP, HbA1c, TSH, eGFR, SpO2, BP, HR, RR."
        ),
        phonetic_fixes={},
        terms=(),
    ),
    "nephrology": SpecialtyPack(
        name="nephrology",
        prompt=(
            "Nephrology clinical note. CKD stage 3b, CKD stage 4, ESRD on hemodialysis, peritoneal dialysis, CRRT, "
            "AKI, ATN, AIN, IgA nephropathy, FSGS, membranous nephropathy, lupus nephritis, ADPKD, "
            "hyperkalemia, hyponatremia, metabolic acidosis, secondary hyperparathyroidism, uremia, proteinuria, albuminuria. "
            "Labs: creatinine, eGFR, BUN, cystatin C, UACR, UPCR, FENa, PTH, TSAT, ferritin, bicarbonate. "
            "Medications: furosemide, bumetanide, torsemide, metolazone, finerenone, sevelamer, patiromer, Lokelma, "
            "calcitriol, paricalcitol, cinacalcet, epoetin, darbepoetin, tacrolimus, mycophenolate, dapagliflozin, empagliflozin."
        ),
        phonetic_fixes={
            # Acronyms & labs
            "c k d": "CKD",
            "e s r d": "ESRD",
            "e s k d": "ESKD",
            "a k i": "AKI",
            "a t n": "ATN",
            "a i n": "AIN",
            "f s g s": "FSGS",
            "m p g n": "MPGN",
            "a d p k d": "ADPKD",
            "c r r t": "CRRT",
            "f e n a": "FENa",
            "feena": "FENa",
            "f e urea": "FEUrea",
            "u a c r": "UACR",
            "u p c r": "UPCR",
            "p t h": "PTH",
            "b u n": "BUN",
            "t s a t": "TSAT",
            "r t a": "RTA",
            "h u s": "HUS",
            "t m a": "TMA",
            "a n c a": "ANCA",
            "a v fistula": "AV fistula",
            "a v graft": "AV graft",
            "a v f": "AVF",
            "a v g": "AVG",
            "k t over v": "Kt/V",
            "k t v": "Kt/V",
            "i g a nephropathy": "IgA nephropathy",
            "iga nephropathy": "IgA nephropathy",
            "sis tatin c": "cystatin C",
            "cystatin sea": "cystatin C",
            # Conditions & symptoms
            "nephro logy": "nephrology",
            "nefferology": "nephrology",
            "nephro pathy": "nephropathy",
            "nephro sclerosis": "nephrosclerosis",
            "nephro lithiasis": "nephrolithiasis",
            "nephro tic": "nephrotic",
            "nephri tic": "nephritic",
            "glomerulo nephritis": "glomerulonephritis",
            "glomerular nephritis": "glomerulonephritis",
            "glomerulo sclerosis": "glomerulosclerosis",
            "pyelo nephritis": "pyelonephritis",
            "hydro nephrosis": "hydronephrosis",
            "poly cystic": "polycystic",
            "protein uria": "proteinuria",
            "albumin uria": "albuminuria",
            "hemat uria": "hematuria",
            "oligo uria": "oliguria",
            "olig uria": "oliguria",
            "an uria": "anuria",
            "poly uria": "polyuria",
            "noct uria": "nocturia",
            "azo temia": "azotemia",
            "hyper kalemia": "hyperkalemia",
            "hypo kalemia": "hypokalemia",
            "hypo natremia": "hyponatremia",
            "hyper natremia": "hypernatremia",
            "hyper phosphatemia": "hyperphosphatemia",
            "hypo calcemia": "hypocalcemia",
            "hyper calcemia": "hypercalcemia",
            "hyper parathyroidism": "hyperparathyroidism",
            "calci phylaxis": "calciphylaxis",
            "hepato renal": "hepatorenal",
            "cardio renal": "cardiorenal",
            "tubulo interstitial": "tubulointerstitial",
            "crea tinine": "creatinine",
            "creatine in": "creatinine",
            # Dialysis & transplant
            "hemo dialysis": "hemodialysis",
            "peritoneal dialysis": "peritoneal dialysis",
            "ultra filtration": "ultrafiltration",
            "perm cath": "Permcath",
            "plasma pheresis": "plasmapheresis",
            "allo graft": "allograft",
            "podo cytes": "podocytes",
            # Nephrology drugs
            "bumeta nide": "bumetanide",
            "torse mide": "torsemide",
            "meto lazone": "metolazone",
            "chlorthali done": "chlorthalidone",
            "finer enone": "finerenone",
            "fin erenone": "finerenone",
            "eple renone": "eplerenone",
            "aceta zolamide": "acetazolamide",
            "tol vaptan": "tolvaptan",
            "seve lamer": "sevelamer",
            "several amer": "sevelamer",
            "pati romer": "patiromer",
            "patty romer": "patiromer",
            "lo kelma": "Lokelma",
            "low kelma": "Lokelma",
            "cina calcet": "cinacalcet",
            "sin a calcet": "cinacalcet",
            "etel calcetide": "etelcalcetide",
            "calci triol": "calcitriol",
            "pari calcitol": "paricalcitol",
            "epo etin": "epoetin",
            "darbe poetin": "darbepoetin",
            "erythro poietin": "erythropoietin",
            "tacro limus": "tacrolimus",
            "tack roll imus": "tacrolimus",
            "myco phenolate": "mycophenolate",
            "micro phenolate": "mycophenolate",
            "cyclo sporine": "cyclosporine",
            "siro limus": "sirolimus",
            "evero limus": "everolimus",
            "bela tacept": "belatacept",
            "rituxi mab": "rituximab",
            "cyclo phosphamide": "cyclophosphamide",
            "spar sentan": "sparsentan",
            "ipta copan": "iptacopan",
            "tar peyo": "Tarpeyo",
        },
        terms=(
            # Conditions & syndromes
            "nephrology", "nephropathy", "nephrosclerosis", "nephrolithiasis", "urolithiasis",
            "nephrotic", "nephritic", "glomerulonephritis", "glomerulosclerosis", "glomerular",
            "membranous", "membranoproliferative", "pyelonephritis", "hydronephrosis",
            "polycystic", "proteinuria", "albuminuria", "microalbuminuria", "hematuria",
            "oliguria", "anuria", "polyuria", "nocturia", "azotemia", "uremia", "uremic",
            "hyperkalemia", "hypokalemia", "hyponatremia", "hypernatremia", "hyperphosphatemia",
            "hypocalcemia", "hypercalcemia", "hypomagnesemia", "hyperparathyroidism",
            "calciphylaxis", "amyloidosis", "vasculitis", "granulomatosis", "polyangiitis",
            "goodpasture", "alport", "hepatorenal", "cardiorenal", "tubulointerstitial",
            "interstitial", "microangiopathy", "thrombotic", "hemolytic", "acidosis",
            "alkalosis", "bicarbonate", "creatinine", "cystatin", "osmolality", "osmolarity",
            # Dialysis, transplant & anatomy
            "hemodialysis", "peritoneal", "dialysate", "dialyzer", "ultrafiltration",
            "arteriovenous", "fistula", "permcath", "plasmapheresis", "allograft",
            "transplant", "rejection", "biopsy", "podocytes", "mesangial", "nephron",
            "juxtaglomerular", "arteriole", "afferent", "efferent", "tubular", "necrosis",
            # Nephrology medications
            "furosemide", "bumetanide", "torsemide", "metolazone", "hydrochlorothiazide",
            "chlorthalidone", "indapamide", "spironolactone", "eplerenone", "finerenone",
            "amiloride", "triamterene", "acetazolamide", "tolvaptan", "sevelamer",
            "lanthanum", "sucroferric", "oxyhydroxide", "patiromer", "cyclosilicate",
            "lokelma", "polystyrene", "sulfonate", "calcitriol", "paricalcitol",
            "cinacalcet", "etelcalcetide", "epoetin", "darbepoetin", "erythropoietin",
            "vadadustat", "tacrolimus", "cyclosporine", "mycophenolate", "mofetil",
            "sirolimus", "everolimus", "belatacept", "rituximab", "cyclophosphamide",
            "dapagliflozin", "empagliflozin", "canagliflozin", "irbesartan", "losartan",
            "valsartan", "lisinopril", "sparsentan", "iptacopan", "calcineurin",
            "ferritin", "transferrin", "parathyroid",
        ),
    ),
    "cardiology": SpecialtyPack(
        name="cardiology",
        prompt=(
            "Cardiology clinical note. ECG normal sinus rhythm, atrial fibrillation with RVR, STEMI, NSTEMI, "
            "LBBB, RBBB, QTc prolongation, LVEF, diastolic dysfunction, mitral regurgitation, aortic stenosis, "
            "pericardial effusion. Meds: apixaban, rivaroxaban, clopidogrel, ticagrelor, sacubitril-valsartan, "
            "empagliflozin, carvedilol, amiodarone, furosemide, spironolactone, nitroglycerin."
        ),
        phonetic_fixes={
            "stem e": "STEMI",
            "n stem e": "NSTEMI",
            "l v e f": "LVEF",
            "l b b b": "LBBB",
            "r b b b": "RBBB",
            "r v r": "RVR",
            "q t c": "QTc",
            "t a v r": "TAVR",
            "p c i": "PCI",
            "c a b g": "CABG",
            "i c d": "ICD",
            "aortic sten osis": "aortic stenosis",
            "mitral regurg": "mitral regurgitation",
            "cardio myopathy": "cardiomyopathy",
            "peri carditis": "pericarditis",
            "endo carditis": "endocarditis",
        },
        terms=(
            "arrhythmia", "bradycardia", "tachycardia", "fibrillation", "flutter",
            "cardiomyopathy", "pericarditis", "endocarditis", "myocarditis", "ischemia",
            "infarction", "atherosclerosis", "stenosis", "regurgitation", "echocardiogram",
            "electrocardiogram", "angiography", "angioplasty", "catheterization",
            "pacemaker", "defibrillator", "ablation", "troponin", "apixaban", "rivaroxaban",
            "clopidogrel", "ticagrelor", "prasugrel", "sacubitril", "valsartan", "carvedilol",
            "metoprolol", "amiodarone", "flecainide", "dofetilide", "ranolazine", "ivabradine",
            "nitroglycerin", "isosorbide", "empagliflozin", "dapagliflozin", "atorvastatin",
            "rosuvastatin", "ezetimibe", "evolocumab", "alirocumab", "inclisiran",
        ),
    ),
    "orthopedics": SpecialtyPack(
        name="orthopedics",
        prompt=(
            "Orthopedic surgery note. Range of motion, Lachman test, McMurray test, anterior drawer, "
            "rotator cuff tear, supraspinatus tendinopathy, labral tear, medial meniscus, osteoarthritis, "
            "osteophytes, subchondral sclerosis, ORIF, arthroplasty, AP and lateral radiographs, MRI."
        ),
        phonetic_fixes={
            "o r i f": "ORIF",
            "a c l": "ACL",
            "p c l": "PCL",
            "m c l": "MCL",
            "l c l": "LCL",
            "r o m": "ROM",
            "t k a": "TKA",
            "t h a": "THA",
            "supra spinatus": "supraspinatus",
            "infra spinatus": "infraspinatus",
            "sub scapularis": "subscapularis",
            "sub chondral": "subchondral",
        },
        terms=(
            "arthroplasty", "arthroscopy", "osteoarthritis", "osteophytes", "osteopenia",
            "osteoporosis", "osteomyelitis", "subchondral", "sclerosis", "meniscus",
            "meniscal", "ligament", "supraspinatus", "infraspinatus", "subscapularis",
            "tendinopathy", "tendinitis", "bursitis", "epicondylitis", "fasciitis",
            "spondylosis", "spondylolisthesis", "radiculopathy", "stenosis", "herniation",
            "acetabulum", "femoral", "tibial", "fibular", "humeral", "olecranon",
            "scaphoid", "patellofemoral", "glenohumeral", "acromioclavicular", "labral",
            "lachman", "mcmurray", "orthotics", "radiographs",
        ),
    ),
    "radiology": SpecialtyPack(
        name="radiology",
        prompt=(
            "Radiology report. Technique, Comparison, Findings, Impression. "
            "No acute intracranial hemorrhage, mass effect, or midline shift. "
            "Cardiomediastinal silhouette unremarkable. No pneumothorax or pleural effusion. "
            "Hepatic steatosis, cholelithiasis, hydronephrosis, lymphadenopathy, ground-glass opacities."
        ),
        phonetic_fixes={
            "cardio mediastinal": "cardiomediastinal",
            "intra cranial": "intracranial",
            "paren chyma": "parenchyma",
            "ground glass": "ground-glass",
            "p e": "PE",
            "d v t": "DVT",
        },
        terms=(
            "cardiomediastinal", "intracranial", "hemorrhage", "parenchyma", "parenchymal",
            "pneumothorax", "effusion", "atelectasis", "consolidation", "opacities",
            "steatosis", "cholelithiasis", "cholecystitis", "hydronephrosis",
            "lymphadenopathy", "hepatomegaly", "splenomegaly", "diverticulosis",
            "diverticulitis", "appendicitis", "pancreatitis", "aneurysm", "dissection",
            "thrombosis", "embolism", "calcification", "attenuation", "enhancement",
            "hyperintense", "hypointense", "radiolucent", "radiopaque", "osseous",
            "trabecular", "unremarkable",
        ),
    ),
    "emergency": SpecialtyPack(
        name="emergency",
        prompt=(
            "Emergency department note. HPI, MDM, differential diagnosis, critical care time, disposition. "
            "Sepsis bundle, lactate, blood cultures, IV crystalloid bolus, ceftriaxone, vancomycin, "
            "piperacillin-tazobactam, ondansetron, ketorolac, morphine, FAST exam, GCS 15."
        ),
        phonetic_fixes={
            "m d m": "MDM",
            "g c s": "GCS",
            "f a s t exam": "FAST exam",
            "d k a": "DKA",
            "r s i": "RSI",
            "c p r": "CPR",
            "r o s c": "ROSC",
        },
        terms=(
            "anaphylaxis", "sepsis", "septic", "lactate", "crystalloid", "vasopressor",
            "norepinephrine", "epinephrine", "intubation", "laryngoscopy", "defibrillation",
            "cardioversion", "thoracostomy", "pericardiocentesis", "laceration",
            "ceftriaxone", "vancomycin", "piperacillin", "tazobactam", "meropenem",
            "ondansetron", "ketorolac", "fentanyl", "hydromorphone", "morphine",
            "lorazepam", "ketamine", "etomidate", "rocuronium", "succinylcholine",
            "naloxone", "ketoacidosis", "rhabdomyolysis", "pneumothorax", "tamponade",
        ),
    ),
    "neurology": SpecialtyPack(
        name="neurology",
        prompt=(
            "Neurology clinical note. Cranial nerves II through XII intact, dysarthria, aphasia, "
            "hemiparesis, ataxia, nystagmus, paresthesia, neuropathy, seizure, migraine, stroke, TIA, "
            "multiple sclerosis, Parkinson disease, EEG, MRI brain. Meds: levetiracetam, lamotrigine, "
            "topiramate, sumatriptan, gabapentin, pregabalin, carbidopa-levodopa."
        ),
        phonetic_fixes={
            "t i a": "TIA",
            "c v a": "CVA",
            "e e g": "EEG",
            "e m g": "EMG",
            "m s": "MS",
            "l p": "LP",
            "leveti racetam": "levetiracetam",
            "kep pra": "Keppra",
            "lamo trigine": "lamotrigine",
            "topira mate": "topiramate",
            "carbi dopa": "carbidopa",
            "levo dopa": "levodopa",
        },
        terms=(
            "aphasia", "dysarthria", "dysphagia", "hemiparesis", "hemiplegia", "ataxia",
            "nystagmus", "paresthesia", "neuropathy", "radiculopathy", "myelopathy",
            "encephalopathy", "meningitis", "encephalitis", "epilepsy", "seizure",
            "migraine", "aura", "photophobia", "phonophobia", "vertigo", "syncope",
            "parkinsonism", "bradykinesia", "dystonia", "fasciculations", "hyperreflexia",
            "babinski", "romberg", "levetiracetam", "lamotrigine", "lacosamide",
            "topiramate", "valproate", "carbamazepine", "oxcarbazepine", "phenytoin",
            "sumatriptan", "rizatriptan", "erenumab", "rimegepant", "gabapentin",
            "pregabalin", "duloxetine", "carbidopa", "levodopa", "pramipexole",
            "ropinirole", "donepezil", "memantine", "alteplase", "tenecteplase",
        ),
    ),
    "pulmonology": SpecialtyPack(
        name="pulmonology",
        prompt=(
            "Pulmonology clinical note. COPD exacerbation, asthma, interstitial lung disease, "
            "pulmonary hypertension, sleep apnea, CPAP, BiPAP, PFTs, FEV1, FVC, DLCO, bronchoscopy, "
            "dyspnea, wheezing, rhonchi, crackles. Meds: albuterol, ipratropium, tiotropium, "
            "budesonide, fluticasone, formoterol, montelukast, prednisone, pirfenidone, nintedanib."
        ),
        phonetic_fixes={
            "c o p d": "COPD",
            "i l d": "ILD",
            "o s a": "OSA",
            "c pap": "CPAP",
            "b pap": "BiPAP",
            "bi pap": "BiPAP",
            "p f t s": "PFTs",
            "f e v 1": "FEV1",
            "f v c": "FVC",
            "d l c o": "DLCO",
            "tiotro pium": "tiotropium",
            "ipratro pium": "ipratropium",
            "bude sonide": "budesonide",
            "fluti casone": "fluticasone",
            "monte lukast": "montelukast",
        },
        terms=(
            "pulmonology", "bronchitis", "bronchiectasis", "bronchospasm", "bronchoscopy",
            "emphysema", "asthma", "pneumonia", "pneumothorax", "atelectasis", "effusion",
            "fibrosis", "sarcoidosis", "mesothelioma", "dyspnea", "tachypnea", "orthopnea",
            "hypoxemia", "hypercapnia", "hemoptysis", "wheezing", "rhonchi", "stridor",
            "spirometry", "plethysmography", "oximetry", "albuterol", "levalbuterol",
            "ipratropium", "tiotropium", "umeclidinium", "budesonide", "fluticasone",
            "mometasone", "formoterol", "salmeterol", "vilanterol", "montelukast",
            "roflumilast", "pirfenidone", "nintedanib", "omalizumab", "dupilumab",
            "mepolizumab", "benralizumab", "sildenafil", "bosentan", "macitentan",
        ),
    ),
    "endocrinology": SpecialtyPack(
        name="endocrinology",
        prompt=(
            "Endocrinology clinical note. Type 1 diabetes mellitus, Type 2 diabetes mellitus, DKA, HHS, "
            "hypoglycemia, HbA1c, CGM, Dexcom, FreeStyle Libre, time in range, basal-bolus insulin. "
            "Thyroid: hypothyroidism, hyperthyroidism, Graves disease, Hashimoto thyroiditis, thyroid nodule, "
            "TSH, free T4, free T3, TPO antibodies, FNA. Adrenal and pituitary: Cushing syndrome, Addison disease, "
            "pheochromocytoma, prolactinoma, acromegaly, SIADH, PCOS, osteoporosis, DEXA T-score. "
            "Meds: semaglutide, Ozempic, tirzepatide, Mounjaro, empagliflozin, dapagliflozin, metformin, "
            "insulin glargine, insulin lispro, insulin aspart, levothyroxine, methimazole, propylthiouracil, "
            "hydrocortisone, fludrocortisone, alendronate, denosumab, teriparatide, cabergoline."
        ),
        phonetic_fixes={
            # Acronyms, labs & devices
            "endo crinology": "endocrinology",
            "endocronology": "endocrinology",
            "t 1 d m": "T1DM",
            "t 2 d m": "T2DM",
            "d k a": "DKA",
            "h h s": "HHS",
            "p c o s": "PCOS",
            "s i a d h": "SIADH",
            "t s h": "TSH",
            "free t 4": "free T4",
            "free t 3": "free T3",
            "t p o": "TPO",
            "t s i": "TSI",
            "a c t h": "ACTH",
            "i g f 1": "IGF-1",
            "f s h": "FSH",
            "l h": "LH",
            "s h b g": "SHBG",
            "d h e a s": "DHEA-S",
            "p t h": "PTH",
            "p t u": "PTU",
            "c g m": "CGM",
            "t i r": "TIR",
            "f n a": "FNA",
            "dex a scan": "DEXA scan",
            "dexa scan": "DEXA scan",
            "t score": "T-score",
            "z score": "Z-score",
            "c peptide": "C-peptide",
            "sea peptide": "C-peptide",
            "g a d 65": "GAD65",
            "d d a v p": "DDAVP",
            # Conditions
            "hashi moto": "Hashimoto",
            "hashi motos": "Hashimoto's",
            "pheo chromocytoma": "pheochromocytoma",
            "fio chromocytoma": "pheochromocytoma",
            "prolacti noma": "prolactinoma",
            "acro megaly": "acromegaly",
            "myx edema": "myxedema",
            "mix edema": "myxedema",
            "hypo pituitarism": "hypopituitarism",
            "hyper aldosteronism": "hyperaldosteronism",
            "hyper parathyroidism": "hyperparathyroidism",
            "hypo parathyroidism": "hypoparathyroidism",
            "hyper triglyceridemia": "hypertriglyceridemia",
            "hyper cholesterolemia": "hypercholesterolemia",
            "dys lipidemia": "dyslipidemia",
            "hypo gonadism": "hypogonadism",
            "gyneco mastia": "gynecomastia",
            "osteo porosis": "osteoporosis",
            "osteo penia": "osteopenia",
            "thyroid itis": "thyroiditis",
            "thyro globulin": "thyroglobulin",
            "meta nephrines": "metanephrines",
            "cossin tropin": "cosyntropin",
            # Medications & brands
            "oh zempic": "Ozempic",
            "o zempic": "Ozempic",
            "moon jaro": "Mounjaro",
            "moun jaro": "Mounjaro",
            "zep bound": "Zepbound",
            "we govy": "Wegovy",
            "ry belsus": "Rybelsus",
            "jar diance": "Jardiance",
            "far xiga": "Farxiga",
            "sin throid": "Synthroid",
            "glar gine": "glargine",
            "deglu dec": "degludec",
            "lis pro": "lispro",
            "lira glutide": "liraglutide",
            "dula glutide": "dulaglutide",
            "pio glitazone": "pioglitazone",
            "glime piride": "glimepiride",
            "methima zole": "methimazole",
            "propyl thio uracil": "propylthiouracil",
            "lio thyronine": "liothyronine",
            "fludro cortisone": "fludrocortisone",
            "hydro cortisone": "hydrocortisone",
            "caber goline": "cabergoline",
            "bromo criptine": "bromocriptine",
            "octreo tide": "octreotide",
            "lanreo tide": "lanreotide",
            "desmo pressin": "desmopressin",
            "alen dronate": "alendronate",
            "rise dronate": "risedronate",
            "zole dronic": "zoledronic",
            "deno sumab": "denosumab",
            "teri paratide": "teriparatide",
            "abalo paratide": "abaloparatide",
            "romo sozumab": "romosozumab",
            "chole calciferol": "cholecalciferol",
            "ergo calciferol": "ergocalciferol",
            "cypio nate": "cypionate",
        },
        terms=(
            # Conditions & labs
            "endocrinology", "diabetes", "mellitus", "ketoacidosis", "hyperosmolar",
            "hyperglycemic", "hypoglycemia", "hyperglycemia", "hypothyroidism",
            "hyperthyroidism", "thyroiditis", "hashimoto", "thyrotoxicosis", "myxedema",
            "goiter", "multinodular", "papillary", "medullary", "follicular", "carcinoma",
            "thyroglobulin", "cushing", "addison", "adrenal", "insufficiency",
            "hyperaldosteronism", "pheochromocytoma", "pituitary", "adenoma",
            "prolactinoma", "acromegaly", "insipidus", "hypopituitarism",
            "hyperparathyroidism", "hypoparathyroidism", "osteoporosis", "osteopenia",
            "hypogonadism", "gynecomastia", "dyslipidemia", "hypertriglyceridemia",
            "hypercholesterolemia", "fructosamine", "cortisol", "cosyntropin",
            "metanephrines", "aldosterone", "renin", "prolactin", "estradiol",
            "testosterone", "progesterone", "bethesda", "dexcom", "freestyle",
            # Medications
            "insulin", "glargine", "detemir", "degludec", "lispro", "aspart", "glulisine",
            "lantus", "toujeo", "tresiba", "humalog", "novolog", "metformin",
            "semaglutide", "ozempic", "wegovy", "rybelsus", "tirzepatide", "mounjaro",
            "zepbound", "liraglutide", "victoza", "dulaglutide", "trulicity",
            "empagliflozin", "jardiance", "dapagliflozin", "farxiga", "canagliflozin",
            "invokana", "sitagliptin", "januvia", "linagliptin", "saxagliptin",
            "pioglitazone", "glipizide", "glimepiride", "glyburide", "levothyroxine",
            "synthroid", "liothyronine", "cytomel", "methimazole", "propylthiouracil",
            "hydrocortisone", "fludrocortisone", "dexamethasone", "prednisone",
            "spironolactone", "cabergoline", "bromocriptine", "octreotide", "lanreotide",
            "desmopressin", "alendronate", "risedronate", "zoledronic", "denosumab",
            "prolia", "teriparatide", "abaloparatide", "romosozumab", "cinacalcet",
            "calcitriol", "cholecalciferol", "ergocalciferol", "cypionate",
        ),
    ),
}
