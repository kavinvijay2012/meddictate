"""The "correct word" voice command: settle the last unclear word that was typed.

"Correct word" takes the best guess. "Correct word Tresiba" uses the word that was said.
"Correct word second one" picks from the list. Saying it again settles the one before.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .medical_vocab import MedicalVocabCorrector
from .note_cleanup import UNCLEAR, parse_options
from .sound_match import CAPITALIZED

_COMMAND = re.compile(r"^\W*correct (?:the |that )?words?\b[\s,.:;-]*(?P<said>.*)$", re.IGNORECASE | re.DOTALL)
# Said in the same breath as the sentence. "The correct word" is ordinary dictation.
_AT_END = re.compile(r"^(?P<before>.*\w\W*?)\s+correct (?:the |that )?words?\W*$", re.IGNORECASE | re.DOTALL)
_ORDINARY_LEAD = re.compile(r"\b(?:the|a|an|is|was|not|no|this|that|one|to|and)\W*$", re.IGNORECASE)
# The whole utterance is the command, but the last word was misheard
_MISHEARD = re.compile(
    r"^\W*correct(?:ed|ing)?\W+(?:(?:the|that|this|last|unclear)\W+)*(?:words?|world|work|ward|wort|were)\W*$", re.IGNORECASE
)
_PLACES = {"first": 0, "second": 1, "third": 2, "one": 0, "two": 1, "three": 2, "1": 0, "2": 1, "3": 2}
_PICK = re.compile(r"^(?:the )?(?:(first|second|third)(?: one)?|number (one|two|three|1|2|3))$", re.IGNORECASE)

NOTHING_UNCLEAR = "There is no unclear word to correct."
NO_GUESS = "I don't have a good guess. Say \"correct word\", then the word."
NOT_CHANGED = "I couldn't change it: {}. Click right after the unclear word and say it again."


@dataclass
class FixCommand:
    before: str  # dictation said just before the command
    said: str  # the replacement, or "" to use the best guess


def parse_command(text: str) -> FixCommand | None:
    if _MISHEARD.match(text):
        return FixCommand("", "")
    match = _COMMAND.match(text)
    if match:
        return FixCommand("", match["said"].strip())
    match = _AT_END.match(text)
    if match and not _ORDINARY_LEAD.search(match["before"]):
        return FixCommand(match["before"].strip(), "")
    return None


def last_mark(typed: str) -> re.Match | None:
    matches = list(UNCLEAR.finditer(typed))
    return matches[-1] if matches else None


def choose_word(mark: str, said: str, vocabulary: MedicalVocabCorrector) -> str | None:
    """The text to put in place of the mark, or None when there is nothing sensible."""
    options = parse_options(mark)
    said = said.strip().strip(".,;:?!").strip() if not said.strip().endswith("]") else said.strip()
    if not said:
        # Never settle on a word that was only a garbled sound
        real = [o for o in options if _is_real(o, vocabulary)]
        medical = [o for o in real if any(vocabulary.is_medical(w) for w in o.split())]
        if real:
            return (medical or real)[0]
        # Only a clear winner: "Ocytoma" is as close to asthma as to azotemia
        close: dict[str, float] = {}
        for option in options:
            for term, score in vocabulary.similar(option.replace(" ", "")):
                close[term] = max(score, close.get(term, 0.0))
        ranked = sorted(close.items(), key=lambda pair: -pair[1])
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        if ranked and ranked[0][1] >= 0.78 and ranked[0][1] - runner_up >= 0.05:
            return _capitals(ranked[0][0])
        return None
    pick = _PICK.match(said)
    if pick:
        place = _PLACES[(pick[1] or pick[2]).lower()]
        return options[place] if place < len(options) else None
    heard = parse_options(said)
    if heard and set(map(str.lower, heard)) <= set(map(str.lower, options)):
        return heard[0]  # said again and heard the same way, such as a surname
    if heard:
        return said  # unclear again: the new mark shows what it could be
    same = next((o for o in options if o.lower() == said.lower()), None)
    if same:
        return same
    if not _is_real(said, vocabulary):
        return f"[unclear: {said}?]"  # saying it once more keeps it, for names and rare words
    return _capitals(said)


def _capitals(text: str) -> str:
    return " ".join(w[0].upper() + w[1:] if w.lower() in CAPITALIZED else w for w in text.split())


def _is_real(option: str, vocabulary: MedicalVocabCorrector) -> bool:
    return all(w.replace(".", "").isdigit() or vocabulary.is_real_word(w) for w in option.split())
