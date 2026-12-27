"""Medical dictation post-processor.

Converts spoken clinician commands ("period", "comma", "new paragraph", "colon",
"next line") and normalizes common clinical units, vitals, and abbreviations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .medical_vocab import MedicalVocabCorrector


# Spoken punctuation & formatting commands clinicians use in Dragon Medical / Nuance
SPOKEN_COMMANDS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:new|next)\s+paragraph\b[.,:;?!]?", re.IGNORECASE), "\n\n"),
    (re.compile(r"\b(?:new|next)\s+line\b[.,:;?!]?", re.IGNORECASE), "\n"),
    (re.compile(r"\bfull stop\b\.?", re.IGNORECASE), "."),
    (re.compile(r"\bperiod\b\.?", re.IGNORECASE), "."),
    (re.compile(r"\bcomma\b,?", re.IGNORECASE), ","),
    (re.compile(r"\bcolon\b:?", re.IGNORECASE), ":"),
    (re.compile(r"\bsemicolon\b;?", re.IGNORECASE), ";"),
    (re.compile(r"\bquestion mark\b\??", re.IGNORECASE), "?"),
    (re.compile(r"\bexclamation point\b!?", re.IGNORECASE), "!"),
    (re.compile(r"\bopen paren(?:thesis)?\b", re.IGNORECASE), "("),
    (re.compile(r"\bclose paren(?:thesis)?\b", re.IGNORECASE), ")"),
    (re.compile(r"\bhyphen\b", re.IGNORECASE), "-"),
    (re.compile(r"\bslash\b", re.IGNORECASE), "/"),
]

# Common spoken unit & clinical shorthand normalizations
MEDICAL_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(\d+(?:\.\d+)?)\s+milligrams?\b", re.IGNORECASE), r"\1 mg"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s+micrograms?\b", re.IGNORECASE), r"\1 mcg"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s+milliliters?\b", re.IGNORECASE), r"\1 mL"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s+grams?\b", re.IGNORECASE), r"\1 g"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s+milliequivalents?\b", re.IGNORECASE), r"\1 mEq"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s+millimeters?\b", re.IGNORECASE), r"\1 mm"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s+centimeters?\b", re.IGNORECASE), r"\1 cm"),
    (re.compile(r"\b(\d{2,3})\s+over\s+(\d{2,3})\b", re.IGNORECASE), r"\1/\2"),
    (re.compile(r"\bhemoglobin a1c\b", re.IGNORECASE), "HbA1c"),
    (re.compile(r"\bh b a 1 c\b", re.IGNORECASE), "HbA1c"),
    (re.compile(r"\bs p o 2\b", re.IGNORECASE), "SpO2"),
    (re.compile(r"\bspo2\b", re.IGNORECASE), "SpO2"),
    (re.compile(r"\be g f r\b", re.IGNORECASE), "eGFR"),
    (re.compile(r"\bb i d\b", re.IGNORECASE), "BID"),
    (re.compile(r"\bt i d\b", re.IGNORECASE), "TID"),
    (re.compile(r"\bq i d\b", re.IGNORECASE), "QID"),
    (re.compile(r"\bp r n\b", re.IGNORECASE), "PRN"),
    (re.compile(r"\bp o\b", re.IGNORECASE), "PO"),
    (re.compile(r"\bi v\b", re.IGNORECASE), "IV"),
    (re.compile(r"\bc t scan\b", re.IGNORECASE), "CT scan"),
    (re.compile(r"\bm r i\b", re.IGNORECASE), "MRI"),
    (re.compile(r"\be k g\b", re.IGNORECASE), "EKG"),
    (re.compile(r"\be c g\b", re.IGNORECASE), "ECG"),
    (re.compile(r"\bh p i\b", re.IGNORECASE), "HPI"),
    (re.compile(r"\bp m h\b", re.IGNORECASE), "PMH"),
    (re.compile(r"\br o s\b", re.IGNORECASE), "ROS"),
]


@dataclass
class MedicalFormatter:
    """Applies spoken clinical punctuation, phonetic medical fixes, and unit formatting."""

    custom_replacements: dict[str, str] = field(default_factory=dict)
    vocab_corrector: MedicalVocabCorrector = field(default_factory=MedicalVocabCorrector)

    def set_specialty(self, specialty: str) -> None:
        self.vocab_corrector.set_specialty(specialty)

    def format(
        self,
        raw_text: str,
        *,
        strip_auto_trailing_period: bool = False,
        capitalize_start: bool = True,
    ) -> str:
        text = raw_text.strip()
        if not text:
            return ""

        explicit_end_punct = bool(
            re.search(r"\b(period|full stop|question mark|exclamation point)\b\.?\s*$", text, re.IGNORECASE)
        )

        # 1. Replace spoken punctuation commands
        for pattern, replacement in SPOKEN_COMMANDS:
            text = pattern.sub(replacement, text)

        # 2. Apply clinical unit / abbreviation normalizations
        for pattern, replacement in MEDICAL_REPLACEMENTS:
            text = pattern.sub(replacement, text)

        # 3. Apply phonetic & fuzzy medical vocabulary corrections (<1 ms)
        text = self.vocab_corrector.correct(text)

        # 4. Apply clinic/doctor-specific macros & custom terminology fixes
        for src, dst in self.custom_replacements.items():
            text = re.sub(rf"\b{re.escape(src)}\b", dst, text, flags=re.IGNORECASE)

        # 5. Clean spacing around punctuation and newlines (preserve intentional \n / \n\n!)
        text = re.sub(r"[ \t]+([.,:;?!\)])", r"\1", text)
        text = re.sub(r"(\()[ \t]+", r"\1", text)
        text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
        text = re.sub(r"([.,:;?!])(?=[A-Za-z])", r"\1 ", text)
        text = re.sub(r"([:;?!])(?=[0-9])", r"\1 ", text)
        text = re.sub(r"\.\.+", ".", text)
        text = re.sub(r"[ \t]{2,}", " ", text).strip(" \t")

        # 6. Strip ASR-inserted trailing period on mid-sentence pauses unless user spoke "period"
        if strip_auto_trailing_period and not explicit_end_punct and text.endswith("."):
            text = text[:-1].rstrip(" \t")

        # 7. Capitalize sentences (or keep lowercase when continuing mid-sentence after a pause)
        if not capitalize_start and text:
            first_word = text.split(" ", 1)[0]
            # Preserve acronyms/pronoun "I" (e.g., "HbA1c", "BID", "BP", "I")
            if len(first_word) > 1 and first_word[0].isupper() and first_word[1:].islower():
                text = text[0].lower() + text[1:]

        text = self._capitalize_sentences(text, start_capitalized=capitalize_start)
        return text.strip(" \t")

    @staticmethod
    def _capitalize_sentences(text: str, start_capitalized: bool = True) -> str:
        chars = list(text)
        capitalize_next = start_capitalized
        for i, ch in enumerate(chars):
            if capitalize_next and ch.isalpha():
                chars[i] = ch.upper()
                capitalize_next = False
            elif ch in ".!?\n:":
                capitalize_next = True
            elif not ch.isspace():
                capitalize_next = False
        return "".join(chars)
