"""Decide whether a grammar cleanup is safe to use, even with nobody reviewing it.

A language model may fix wording but must never change what was said. Each cleaned
sentence must have the same meaningful words in the same order as the original: only
endings, small joining words and punctuation may differ. Order matters because "no fever
but has pain" and "has fever but no pain" use the same words. Changes between past and
present are rejected too: "takes lisinopril" and "took lisinopril" are different facts.
"""

from __future__ import annotations

import re

from .sound_match import is_ordinary

_WORD = re.compile(r"\[unclear:[^\]]*\]|\d+(?:[./]\d+)*%?|[A-Za-z]+(?:'[A-Za-z]+)?")
# Words grammar needs; adding or dropping them does not change the facts. Words that do
# carry meaning ("or", "if", "may", "should", "no", "left") are deliberately not here.
_GLUE = set(
    "a an the and so then also that which who whom whose this these those it its he him his she her hers they them "
    "their i me my we us our you your is are was were be been being am has have had having do does did "
    "of in on at for from with by as there since patient um uh er ah like okay well".split()
)
_MALE, _FEMALE = {"he", "him", "his"}, {"she", "her", "hers"}
_PAST = {"had", "was", "were", "did"}
_PRESENT = {"has", "have", "is", "are", "am", "do", "does"}
_BE = {"is", "are", "was", "were", "be", "been", "being"}
_PAST_FORMS = set("took felt went came began gave said told got saw fell woke ate slept kept grew ran had".split())
_PARTICIPLES = set("taken gone begun given said told seen fallen eaten kept grown known shown done".split())
# With one of these the event is clearly past, so "start yesterday" may become "started"
_PAST_TIME = set("yesterday ago last previously since".split())


def _stem(word: str) -> str:
    word = re.sub(r"'s$", "", word)
    for ending in ("ing", "ied", "ies", "ed", "es", "s", "e", "y"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            word = word[: -len(ending)]
            break
    return word[:-1] if len(word) > 3 and word[-1] == word[-2] else word


_IRREGULAR = {"took": "take", "taken": "take", "felt": "feel", "went": "go", "gone": "go", "goes": "go", "came": "come",
              "began": "begin", "begun": "begin", "gave": "give", "given": "give", "said": "say", "told": "tell",
              "got": "get", "saw": "see", "seen": "see", "fell": "fall", "fallen": "fall", "woke": "wake", "ate": "eat",
              "eaten": "eat", "grew": "grow", "grown": "grow", "ran": "run", "feet": "foot", "slept": "sleep", "kept": "keep", "left": "left", "men": "man", "women": "woman"}


def _meaning(text: str) -> tuple[list[str], set[str]]:
    """The meaningful words in order, and the small words used."""
    meaning: list[str] = []
    glue: set[str] = set()
    for token in _WORD.findall(text.lower()):
        negative = token.endswith("n't") or token == "cannot"
        if negative:
            meaning.append("not")
            token = "can" if token in ("can't", "cannot") else "will" if token == "won't" else token[:-3]
        if token in _GLUE:
            glue.add(token)
            continue
        # Numbers, unclear marks and medical words must match exactly
        exact = not token[0].isalpha() or not is_ordinary(token)
        word = token if exact else _stem(_IRREGULAR.get(token, token))
        if not meaning or meaning[-1] != word:  # a stutter ("the pain pain") may be cleaned up
            meaning.append(word)
    return meaning, glue


def _is_past(word: str) -> bool:
    return word in _PAST_FORMS or (word.endswith("ed") and len(word) > 4 and word not in ("need", "speed", "bleed"))


def _content_words(text: str) -> list[tuple[str, str]]:
    """Each meaningful plain word with the word before it."""
    tokens = _WORD.findall(text.lower())
    kept: list[tuple[str, str]] = []
    for before, token in zip(["", *tokens], tokens):
        if token[0].isalpha() and token not in _GLUE and not (kept and _root(kept[-1][0]) == _root(token)):
            kept.append((token, before))
    return kept


def _root(word: str) -> str:
    return _stem(_IRREGULAR.get(word, word))


def _tense_changed(before: str, after: str) -> bool:
    old, new = _content_words(before), _content_words(after)
    happened = bool(_PAST_TIME & set(before.lower().split()))
    old_forms = {word for word, _ in old}
    for (was, was_after), (now, now_after) in zip(old, new):
        if was == now:
            continue
        # "was not took" -> "was not taken" turns who did it around
        be_before = now_after in _BE or (now_after == "not" and bool(_BE & set(after.lower().split())))
        if be_before and (now in _PARTICIPLES or _is_past(now)) and now not in old_forms:
            return True
        if _is_past(now) and not _is_past(was) and not happened and now_after not in ("has", "have", "had", "not"):
            return True
        helpers = ("to", "not", "did", "does", "do", "will", "may", "should", "can", "could", "would", "might", "must")
        if _is_past(was) and not _is_past(now) and now not in _PARTICIPLES and now_after not in helpers:
            return True
    return False


_NUMBER_LINK = re.compile(r"\b(from|to|by|at|below|above|under|over)\s+(\d+(?:[./]\d+)*)")


def why_unsafe(before: str, after: str) -> str | None:
    """Return the reason a cleaned sentence must be rejected, or None if it is safe."""
    old, old_glue = _meaning(before)
    new, new_glue = _meaning(after)
    if old != new:
        added, removed = [w for w in new if w not in old], [w for w in old if w not in new]
        if added:
            return "it added: " + ", ".join(added)
        if removed:
            return "it removed: " + ", ".join(removed)
        return "it changed the order of the facts"
    for gender in (_MALE, _FEMALE):
        if new_glue & gender and not old_glue & gender:
            return "it changed or guessed he/she"
    if old_glue & _PAST and not new_glue & _PAST:
        return "it changed the past into the present"
    if new_glue & _PAST and not old_glue & _PAST and old_glue & _PRESENT and not new_glue & {"has", "have"}:
        return "it changed the present into the past"
    if _tense_changed(before, after):
        return "it changed when something happened"
    if _NUMBER_LINK.findall(before.lower()) != _NUMBER_LINK.findall(after.lower()):
        return "it changed how a number is used"
    return None
