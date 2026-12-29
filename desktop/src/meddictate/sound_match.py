"""Match a misspelled medical word to the term it sounds like.

Speech models usually get an unfamiliar drug name nearly right ("bromocryptine",
"octreatide"). Comparing sounds finds those without a hand-written rule for each one.

Safety comes first: ordinary English words and real terms are never changed, and a word
that sounds like two different terms is left alone for the clinician to see.
"""

from __future__ import annotations

import re

import numpy as np

from .common_words import COMMON_WORDS
from .endocrine_words import ENDO_BRANDS, ENDO_DRUGS, ENDO_NAMES, ENDO_TERMS
from .medical_words import APP_DRUGS, OTHER_DRUGS, OTHER_TERMS, PROPER_NAMES
from .nephrology_words import NEPH_BRANDS, NEPH_DRUGS, NEPH_NAMES, NEPH_TERMS

CAPITALIZED = PROPER_NAMES | ENDO_BRANDS | ENDO_NAMES | NEPH_BRANDS | NEPH_NAMES

_SOUNDS = [
    (r"[^a-z]", ""), (r"ph", "f"), (r"gh", "g"), (r"rh", "r"), (r"^x", "z"), (r"^p(?=[nst])", ""), (r"^(?:gn|kn)", "n"),
    (r"sc(?=[eiy])", "s"), (r"ch", "k"), (r"ck", "k"), (r"qu", "kw"), (r"c(?=[eiy])", "s"), (r"c", "k"), (r"q", "k"),
    (r"x", "ks"), (r"z", "s"), (r"th", "t"), (r"j", "g"), (r"ae|oe|ea|ee", "e"), (r"[iy]", "i"),
    (r"(?<=[bdfgklmnprstv])e$", ""), (r"(.)\1+", r"\1"),
]
_SOUNDS = [(re.compile(pattern), replacement) for pattern, replacement in _SOUNDS]
_VOWELS = set("aeiou")
# Consonants that speech models often confuse
_CLOSE = {frozenset(pair) for pair in ("bp", "dt", "gk", "fv", "mn", "sk")}


def sound_key(text: str) -> str:
    key = text.lower()
    for pattern, replacement in _SOUNDS:
        key = pattern.sub(replacement, key)
    return key


def _swap_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if a in _VOWELS and b in _VOWELS:
        return 0.35
    return 0.6 if frozenset((a, b)) in _CLOSE else 1.0


def similarity(a: str, b: str) -> float:
    """1.0 for the same sound; vowel differences count less than consonants."""
    row = [0.0]
    for char in b:
        row.append(row[-1] + (0.5 if char in _VOWELS else 1.0))
    for x in a:
        drop = 0.5 if x in _VOWELS else 1.0
        previous, row[0] = row[0], row[0] + drop
        for j, y in enumerate(b, 1):
            add = 0.5 if y in _VOWELS else 1.0
            previous, row[j] = row[j], min(row[j] + drop, row[j - 1] + add, previous + _swap_cost(x, y))
    return 1.0 - row[-1] / max(len(a), len(b), 1)


def is_ordinary(word: str) -> bool:
    """True for everyday English words, including simple endings (walk, walked, walking)."""
    if len(word) < 4 or word in COMMON_WORDS:
        return True
    for ending, replacements in (("ies", ("y",)), ("ied", ("y",)), ("ing", ("", "e")), ("ed", ("", "e")),
                                 ("es", ("", "e")), ("er", ("", "e")), ("ly", ("",)), ("s", ("",)), ("ness", ("",))):
        if word.endswith(ending):
            stem = word[: -len(ending)]
            stems = [stem + extra for extra in replacements]
            if len(stem) > 2 and stem[-1] == stem[-2]:
                stems.append(stem[:-1])  # stopped -> stop
            if any(len(s) >= 4 and s in COMMON_WORDS for s in stems):
                return True
    return False


# Letters that may be swapped cheaply count as one, which gives a tighter filter
_FOLD = str.maketrans("ptvnks", "bdfmgg")
_ENDINGS = ("itis osis emia uria oma pathy megaly penia algia plegia paresis ectomy otomy ostomy plasty scopy graphy gram "
            "centesis pril sartan statin olol dipine gliflozin gliptin glutide xaban mab prazole triptan cillin mycin "
            "floxacin cycline azole vir sone solone").split()


def _consonants(key: str) -> list[int]:
    folded = key.translate(_FOLD)
    return [folded.count(char) for char in "bcdfghjlmqrwxyz"]


def _family(word: str) -> tuple[str, str]:
    """Parts that decide the meaning: hypo/hyper and endings such as -itis or -ectomy."""
    start = next((p for p in ("hypo", "hyper", "intra", "inter", "brady", "tachy") if word.startswith(p)), "")
    return start, max((e for e in _ENDINGS if word.endswith(e)), key=len, default="")


def _different_meaning(heard: str, term: str) -> bool:
    return any(a and b and a != b for a, b in zip(_family(heard), _family(term)))


# A term split by the speech model rarely ends in one of these
# The word after one of these is a person's name
TITLES = set("mr mrs ms miss mister dr doctor".split())
_JOINERS = set("a an and at by for from in is of on or the to was with".split())


class SoundMatcher:
    def __init__(self, terms: list[str], custom: list[str] | None = None, threshold: float = 0.82, strict: float = 0.92, margin: float = 0.06) -> None:
        # Drug names are distinctive. Conditions share the same roots (hypervolemia,
        # hyperkalemia), so they must sound almost identical before being changed.
        self.threshold, self.strict, self.margin = threshold, strict, margin
        # Words the clinician added are matched as readily as drug names
        custom_words = {c.lower(): c for c in custom or [] if re.fullmatch(r"[A-Za-z]+", c)}
        self._spelling = custom_words
        self.known = {t.lower() for t in terms} | set(custom_words) | OTHER_DRUGS | OTHER_TERMS
        self.known |= ENDO_DRUGS | ENDO_BRANDS | ENDO_NAMES | ENDO_TERMS
        self.known |= NEPH_DRUGS | NEPH_BRANDS | NEPH_NAMES | NEPH_TERMS
        self._drugs = APP_DRUGS | OTHER_DRUGS | ENDO_DRUGS | ENDO_BRANDS | NEPH_DRUGS | NEPH_BRANDS | set(custom_words)
        self._words = sorted(self.known)
        self._keys = [sound_key(word) for word in self._words]
        self._lengths = np.array([len(key) for key in self._keys])
        self._counts = np.array([_consonants(key) for key in self._keys])
        self._cache: dict[str, tuple[str | None, float]] = {}

    def correct(self, text: str) -> str:
        """Replace misheard terms, including ones split into two or three words."""
        pieces = re.split(r"([A-Za-z]+)", text)  # odd positions are words
        position = 1
        while position < len(pieces):
            if position > 1 and pieces[position - 2].lower() in TITLES:
                position += 2
                continue
            best_score, best_term, best_end = 0.0, None, position
            for end in range(position, min(position + 5, len(pieces)), 2):
                if end > position and pieces[end - 1] != " ":
                    break
                words = [w.lower() for w in pieces[position : end + 1 : 2]]
                if words[-1] in self.known:
                    break
                if all(is_ordinary(w) for w in words):
                    continue
                term, score = self.find("".join(words))
                if words[-1] in _JOINERS and score < self.strict:
                    continue  # "Lysodrin at" is not one word
                # Joining words must be clearly better than correcting one of them
                if term and score > best_score + (0.03 if best_term else 0.0):
                    best_score, best_term, best_end = score, term, end
            if best_term is None:
                position += 2
                continue
            starts_sentence = position == 1 and pieces[1][0].isupper()
            fixed = self._spelling.get(best_term, best_term)
            fixed = fixed[0].upper() + fixed[1:] if starts_sentence or best_term in CAPITALIZED else fixed
            pieces[position : best_end + 1] = [fixed]
            position += 2
        return "".join(pieces)

    def find(self, word: str) -> tuple[str | None, float]:
        """Return the one term this word clearly sounds like and its score, or (None, 0)."""
        low = word.lower()
        if low not in self._cache:
            if len(self._cache) > 5000:
                self._cache.clear()
            self._cache[low] = self._search(low)
        return self._cache[low]

    def similar(self, word: str, least: float = 0.62, count: int = 8) -> list[tuple[str, float]]:
        """Medical terms that loosely resemble these sounds, best first."""
        key = sound_key(word)
        if len(key) < 3:
            return []
        difference = self._counts - np.array(_consonants(key))
        unpaired = np.maximum(np.maximum(difference, 0).sum(axis=1), np.maximum(-difference, 0).sum(axis=1))
        possible = 1.0 - unpaired / np.maximum(self._lengths, len(key))
        scored = [(self._words[i], similarity(key, self._keys[i])) for i in np.flatnonzero(possible >= least)]
        return sorted((s for s in scored if s[1] >= least and not is_ordinary(s[0])), key=lambda s: -s[1])[:count]

    def closest(self, low: str) -> tuple[str | None, float, float]:
        """Best term, its score, and the runner-up's score."""
        key = sound_key(low)
        # Cheap filter: consonants that cannot be paired up already cost this much
        difference = self._counts - np.array(_consonants(key))
        unpaired = np.maximum(np.maximum(difference, 0).sum(axis=1), np.maximum(-difference, 0).sum(axis=1))
        best_possible = 1.0 - unpaired / np.maximum(self._lengths, max(len(key), 1))
        best, best_score, second = None, 0.0, 0.0
        for index in np.flatnonzero(best_possible >= self.threshold - self.margin):
            score = similarity(key, self._keys[index])
            if score > best_score:
                best, best_score, second = self._words[index], score, best_score
            elif score > second:
                second = score
        return best, best_score, second

    def _search(self, low: str) -> tuple[str | None, float]:
        if len(low) < 6 or low in self.known:
            return None, 0.0
        best, best_score, second = self.closest(low)
        needed = self.threshold if best in self._drugs else self.strict
        if best_score < needed or best_score - second < self.margin or _different_meaning(low, best):
            return None, 0.0
        return best, best_score
