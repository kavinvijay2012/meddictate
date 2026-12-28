"""Settle a misheard medical word by asking the speech model which real term fits the audio.

The sound matcher only sees text. When the text is too mangled for it ("Tressie butt"),
each similar-sounding term is scored against the recording itself. Strong evidence fixes
the word; weaker evidence only suggests it, so the clinician decides.

Numbers and negatives are never part of what is replaced, so a dose cannot disappear.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from .medical_vocab import MedicalVocabCorrector
from .sound_match import CAPITALIZED, TITLES, is_ordinary

# Measured on synthetic endocrinology speech; see HANDOFF.md
FIX_SCORE = -4.0
FIX_GAP = 8.0
SUGGEST_SCORE = -16.0
SUGGEST_GAP = 3.0
MAX_SPAN = 4
MAX_CANDIDATES = 5
_KEEP = set("no not without denies denied negative never left right".split())
_COMMANDS = set("period comma colon semicolon hyphen slash paragraph".split())

# (words before, options to compare, words after) -> log-probability of each option
Scorer = Callable[[list[str], list[str], list[str]], list[float]]


@dataclass
class Finding:
    start: int  # first word replaced
    end: int  # one past the last
    term: str
    certain: bool


def _bare(word: str) -> str:
    return word.strip(".,;:?!").lower()


def suspicious(words: list[str], unsure: set[str], vocabulary: MedicalVocabCorrector) -> list[int]:
    """Words that are not English or medical terms, or that the model was unsure about."""
    found = []
    for position, word in enumerate(words):
        bare = _bare(word)
        if not bare or not re.fullmatch(r"[a-z'-]+", bare) or bare in _KEEP | _COMMANDS or vocabulary.is_medical(bare):
            continue
        if bare in unsure or not all(is_ordinary(p) for p in re.findall("[a-z]+", bare)):
            found.append(position)
    return found


def _spans(words: list[str], suspects: list[int]) -> list[tuple[int, int]]:
    def usable(position: int) -> bool:
        bare = _bare(words[position])
        after_title = position > 0 and _bare(words[position - 1]) in TITLES
        return bool(re.fullmatch(r"[a-z'-]+", bare)) and bare not in _KEEP | _COMMANDS and not after_title

    spans = []
    for start in range(len(words)):
        for end in range(start + 1, min(start + MAX_SPAN, len(words)) + 1):
            if not usable(end - 1) or (end - 1 > start and words[end - 2][-1] in ".,;:?!"):
                break
            if any(start <= s < end for s in suspects):
                spans.append((start, end))
    return spans


def find_terms(words: list[str], unsure: set[str], vocabulary: MedicalVocabCorrector, score: Scorer) -> list[Finding]:
    suspects = suspicious(words, unsure, vocabulary)
    if not suspects or len(suspects) > 6:
        return []
    # The best place for each similar-sounding term
    places: dict[str, tuple[float, int, int]] = {}
    for start, end in _spans(words, suspects):
        for term, likeness in vocabulary.similar("".join(_bare(w) for w in words[start:end])):
            if likeness > places.get(term, (0.0,))[0]:
                places[term] = (likeness, start, end)

    findings: list[Finding] = []
    remaining = dict(places)
    while remaining:
        # Terms that compete for the same words are compared with each other
        _, start, end = max(remaining.values())
        rivals = {t: p for t, p in remaining.items() if p[1] < end and p[2] > start}
        remaining = {t: p for t, p in remaining.items() if t not in rivals}
        finding = _settle(words, dict(sorted(rivals.items(), key=lambda r: -r[1][0])[:MAX_CANDIDATES]), vocabulary, score)
        if finding:
            findings.append(finding)
    return sorted(findings, key=lambda f: f.start)


def _settle(words: list[str], rivals: dict[str, tuple[float, int, int]], vocabulary: MedicalVocabCorrector,
            score: Scorer) -> Finding | None:
    ranked = []
    for start, end in {(p[1], p[2]) for p in rivals.values()}:
        terms = [t for t, p in rivals.items() if (p[1], p[2]) == (start, end)]
        ending = re.search(r"[.,;:?!]*$", words[end - 1])[0]
        written = [t[0].upper() + t[1:] if t in CAPITALIZED or start == 0 else t for t in terms]
        heard, *fits = score(words[:start], [" ".join(words[start:end]), *(w + ending for w in written)], words[end:])
        for term, text, fit in zip(terms, written, fits):
            total = fit - heard + 40 * (rivals[term][0] - 0.85) + (4 if vocabulary.in_focus(term) else 0)
            ranked.append((total, start, end, text))
    ranked.sort(reverse=True)
    total, start, end, text = ranked[0]
    gap = total - ranked[1][0] if len(ranked) > 1 else 99.0
    if total >= FIX_SCORE and gap >= FIX_GAP:
        return Finding(start, end, text, certain=True)
    if total >= SUGGEST_SCORE and gap >= SUGGEST_GAP:
        return Finding(start, end, text, certain=False)
    return None
