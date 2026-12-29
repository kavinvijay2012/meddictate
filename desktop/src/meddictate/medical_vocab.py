"""Fast (<1 ms) local medical phonetic & fuzzy vocabulary corrector.

Fixes common general-ASR mishearings of prescription drugs, clinical diagnoses,
anatomy, and abbreviations without slowing down Parakeet-TDT or Whisper.
Also loads clinic/doctor-specific overrides from `~/.meddictate/custom_terms.txt`.
"""

from __future__ import annotations

import re
from pathlib import Path

from .endocrine_words import ENDO_ALL
from .nephrology_words import NEPH_ALL
from .sound_match import SoundMatcher, is_ordinary
from .specialty_vocab import SPECIALTY_PACKS

# Full word lists that get a bonus when the clinician picks that specialty
FOCUS_WORDS = {"endocrinology": ENDO_ALL, "nephrology": NEPH_ALL}

# Common multi-word & phonetic ASR mishearings of tricky clinical terms
PHONETIC_FIXES: dict[str, str] = {
    # Cardiovascular & anticoagulants
    "a picks a ban": "apixaban",
    "a pixel ban": "apixaban",
    "epixaban": "apixaban",
    "rivaro xaban": "rivaroxaban",
    "clopi dogrel": "clopidogrel",
    "listen april": "lisinopril",
    "listen o pril": "lisinopril",
    "lysinopril": "lisinopril",
    "met pro lol": "metoprolol",
    "metro pro lol": "metoprolol",
    "metoprol": "metoprolol",
    "carve dilol": "carvedilol",
    "amio darone": "amiodarone",
    "amlodi pine": "amlodipine",
    "losar tan": "losartan",
    "at or va statin": "atorvastatin",
    "a torva statin": "atorvastatin",
    "rosuva statin": "rosuvastatin",
    "furosa mide": "furosemide",
    "fur os amide": "furosemide",
    "spiro no lactone": "spironolactone",
    "hydro chloro thiazide": "hydrochlorothiazide",
    "sacubitril valsartan": "sacubitril-valsartan",
    # Endocrine & GI
    "met for min": "metformin",
    "empa gliflozin": "empagliflozin",
    "dapa gliflozin": "dapagliflozin",
    "sema glutide": "semaglutide",
    "tirze patide": "tirzepatide",
    "sita gliptin": "sitagliptin",
    "levo thyroxine": "levothyroxine",
    "omepra zole": "omeprazole",
    "panto prazole": "pantoprazole",
    "ondan setron": "ondansetron",
    # Antibiotics, pain, neuro, pulm
    "a mox a cillin": "amoxicillin",
    "amoxycillin": "amoxicillin",
    "amoxicillin clavulanate": "amoxicillin-clavulanate",
    "piperacillin tazobactam": "piperacillin-tazobactam",
    "trimethoprim sulfamethoxazole": "trimethoprim-sulfamethoxazole",
    "ceftri axone": "ceftriaxone",
    "vanco mycin": "vancomycin",
    "azithro mycin": "azithromycin",
    "doxy cycline": "doxycycline",
    "gabba pentin": "gabapentin",
    "keto rolac": "ketorolac",
    "albuter ol": "albuterol",
    # Clinical symptoms, exam, imaging & diagnoses
    "dis knee a": "dyspnea",
    "dispnea": "dyspnea",
    "dyspnoea": "dyspnea",
    "die a foresis": "diaphoresis",
    "diaforesis": "diaphoresis",
    "tack a cardia": "tachycardia",
    "tachy cardia": "tachycardia",
    "brady cardia": "bradycardia",
    "atrial fib": "AFib",
    "a fib": "AFib",
    "new mo thorax": "pneumothorax",
    "pneumo thorax": "pneumothorax",
    "plural effusion": "pleural effusion",
    "sub cutaneous": "subcutaneous",
    "intra venous": "intravenous",
    "echo cardiogram": "echocardiogram",
    "electro cardiogram": "electrocardiogram",
    "osteo arthritis": "osteoarthritis",
    "hyper tension": "hypertension",
    "hyper lipidemia": "hyperlipidemia",
    "hypo thyroidism": "hypothyroidism",
    "hyper thyroidism": "hyperthyroidism",
    "chole lithiasis": "cholelithiasis",
    "chole cystitis": "cholecystitis",
    "hepato megaly": "hepatomegaly",
    "spleno megaly": "splenomegaly",
    "lymph adeno pathy": "lymphadenopathy",
}

# High-value clinical vocabulary for the sound matcher
CLINICAL_TERMS: tuple[str, ...] = (
    # Drugs
    "acetaminophen", "albuterol", "allopurinol", "amiodarone", "amlodipine",
    "amoxicillin", "apixaban", "aspirin", "atorvastatin", "azithromycin",
    "buprenorphine", "bupropion", "carvedilol", "cefazolin", "ceftriaxone",
    "cephalexin", "ciprofloxacin", "clindamycin", "clopidogrel", "colchicine",
    "cyclobenzaprine", "dapagliflozin", "dexamethasone", "diltiazem", "doxycycline",
    "duloxetine", "empagliflozin", "enoxaparin", "epinephrine", "escitalopram",
    "esomeprazole", "famotidine", "fentanyl", "finasteride", "fluconazole",
    "fluoxetine", "fluticasone", "furosemide", "gabapentin", "glipizide",
    "heparin", "hydralazine", "hydrochlorothiazide", "hydrocortisone", "hydromorphone",
    "ibuprofen", "insulin", "ipratropium", "ketorolac", "labetalol",
    "levetiracetam", "levofloxacin", "levothyroxine", "lidocaine", "lisinopril",
    "lorazepam", "losartan", "meloxicam", "meropenem", "metformin",
    "methotrexate", "methylprednisolone", "metoclopramide", "metoprolol", "metronidazole",
    "montelukast", "morphine", "naproxen", "nifedipine", "nitrofurantoin",
    "nitroglycerin", "norepinephrine", "olanzapine", "omeprazole", "ondansetron",
    "oxycodone", "pantoprazole", "piperacillin", "pravastatin", "prednisone",
    "pregabalin", "propranolol", "quetiapine", "ramipril", "rivaroxaban",
    "rosuvastatin", "sacubitril", "semaglutide", "sertraline", "sildenafil",
    "simvastatin", "sitagliptin", "spironolactone", "sumatriptan", "tamsulosin",
    "ticagrelor", "tiotropium", "tirzepatide", "tramadol", "trazodone",
    "triamcinolone", "valacyclovir", "valsartan", "vancomycin", "venlafaxine",
    "verapamil", "warfarin", "zolpidem",
    # Clinical conditions, anatomy, labs & exam terms
    "adenocarcinoma", "anaphylaxis", "aneurysm", "angina", "appendicitis",
    "arrhythmia", "arthroplasty", "ascites", "atelectasis", "atherosclerosis",
    "auscultation", "bacteremia", "bilateral", "bradycardia", "bronchiectasis",
    "bronchitis", "cardiomegaly", "cardiomyopathy", "cellulitis", "cerebrovascular",
    "cholecystitis", "cholelithiasis", "cirrhosis", "coagulopathy", "colonoscopy",
    "conjunctivitis", "creatinine", "cyanosis", "dehydration", "dermatitis",
    "diaphoresis", "diverticulitis", "dysarthria", "dysphagia", "dyspnea",
    "dysuria", "ecchymosis", "echocardiogram", "electrocardiogram", "embolism",
    "emphysema", "encephalopathy", "endocarditis", "endoscopy", "epistaxis",
    "erythema", "esophagitis", "exacerbation", "fibrillation", "fibromyalgia",
    "gastritis", "gastroenteritis", "glomerulonephritis", "hematemesis", "hematochezia",
    "hematoma", "hematuria", "hemiparesis", "hemoptysis", "hemorrhage",
    "hepatitis", "hepatomegaly", "herniation", "hydronephrosis", "hyperglycemia",
    "hyperkalemia", "hyperlipidemia", "hypertension", "hyperthyroidism", "hypertrophy",
    "hypoglycemia", "hypokalemia", "hyponatremia", "hypotension", "hypothyroidism",
    "hypoxemia", "ileus", "immunocompromised", "infarction", "ischemia",
    "jaundice", "ketoacidosis", "laceration", "laparoscopic", "leukocytosis",
    "lymphadenopathy", "malignancy", "meningitis", "meniscus", "metastasis",
    "myalgia", "myocardial", "nephrolithiasis", "nephropathy", "neuropathy",
    "neutropenia", "normocephalic", "nystagmus", "orthopnea", "osteoarthritis",
    "osteomyelitis", "osteopenia", "osteoporosis", "otitis", "palpitations",
    "pancreatitis", "pancytopenia", "paresthesia", "pericarditis", "peritonitis",
    "pharyngitis", "photophobia", "pneumonia", "pneumothorax", "polyuria",
    "prostatitis", "pruritus", "psoriasis", "pulmonary", "pyelonephritis",
    "radiculopathy", "regurgitation", "retinopathy", "rhabdomyolysis", "rhinorrhea",
    "sarcoidosis", "schizophrenia", "sclerosis", "sepsis", "sinusitis",
    "splenomegaly", "spondylosis", "steatosis", "stenosis", "stridor",
    "subcutaneous", "supraspinatus", "syncope", "tachycardia", "tachypnea",
    "tendinopathy", "thrombocytopenia", "thrombosis", "tinnitus", "tonsillitis",
    "troponin", "ulcerative", "uremia", "urticaria", "vasculitis",
    "ventricular", "vertigo", "wheezing",
)

DEFAULT_CUSTOM_TERMS_PATH = Path.home() / ".meddictate" / "custom_terms.txt"


class MedicalVocabCorrector:
    """Applies known mishearing fixes, then corrects words that sound like a medical term."""

    def __init__(self, specialty: str = "general", custom_terms_path: Path | None = None) -> None:
        self.specialty = specialty
        self.custom_terms_path = custom_terms_path or DEFAULT_CUSTOM_TERMS_PATH
        self._phonetic_patterns: list[tuple[re.Pattern[str], str]] = []
        self.reload()

    def set_specialty(self, specialty: str) -> None:
        if specialty in SPECIALTY_PACKS and specialty != self.specialty:
            self.specialty = specialty
            self.reload()

    def reload(self) -> None:
        fixes = dict(PHONETIC_FIXES)
        # Any specialty's drugs and conditions can come up in any note
        terms = [*CLINICAL_TERMS, *(term for p in SPECIALTY_PACKS.values() for term in p.terms)]
        custom: list[str] = []

        pack = SPECIALTY_PACKS.get(self.specialty)
        if pack is not None:
            fixes.update(pack.phonetic_fixes)

        self._ensure_custom_file()
        try:
            if self.custom_terms_path.exists():
                for raw_line in self.custom_terms_path.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=>" in line:
                        src, dst = (p.strip() for p in line.split("=>", 1))
                        if src and dst:
                            fixes[src.lower()] = dst
                    else:
                        custom.append(line)
        except OSError:
            pass

        # Longer phonetic phrases first so multi-word fixes match before single words
        self._phonetic_patterns = [
            (re.compile(rf"\b{re.escape(src)}\b", re.IGNORECASE), dst)
            for src, dst in sorted(fixes.items(), key=lambda kv: len(kv[0]), reverse=True)
        ]
        self._matcher = SoundMatcher(terms, custom)

    def _ensure_custom_file(self) -> None:
        try:
            if not self.custom_terms_path.exists():
                self.custom_terms_path.parent.mkdir(parents=True, exist_ok=True)
                self.custom_terms_path.write_text(
                    "# MedDictate Custom Clinical Vocabulary\n"
                    "# Add one drug/term per line, or explicit mishearing fixes with `=>`:\n"
                    "#   ozempic\n"
                    "#   oh zempic => Ozempic\n",
                    encoding="utf-8",
                )
        except OSError:
            pass

    def is_real_word(self, word: str) -> bool:
        """True for ordinary English and known medical words, False for sound-alike nonsense."""
        return word.lower() in self._matcher.known or (word.isalpha() and is_ordinary(word.lower()))

    def is_medical(self, word: str) -> bool:
        return word.lower() in self._matcher.known

    def similar(self, word: str) -> list[tuple[str, float]]:
        return self._matcher.similar(word)

    def in_focus(self, term: str) -> bool:
        """True when the term belongs to the specialty the clinician picked."""
        return term in FOCUS_WORDS.get(self.specialty, ())

    def correct(self, text: str) -> str:
        if not text:
            return text

        # 1. Exact/phonetic multi-word & known-mishearing replacements
        for pattern, replacement in self._phonetic_patterns:
            text = pattern.sub(replacement, text)

        # 2. Near misses such as "bromocryptine" or "cardio megally"
        return self._matcher.correct(text)
