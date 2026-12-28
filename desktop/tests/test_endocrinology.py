"""Endocrinology vocabulary, spoken lab formats, and checking terms against the audio."""

from __future__ import annotations

import pytest

from meddictate.audio_match import find_terms
from meddictate.cohere_engine import Doubt
from meddictate.endocrine_words import ENDO_ALL
from meddictate.medical_formatter import MedicalFormatter
from meddictate.medical_vocab import MedicalVocabCorrector


@pytest.fixture(scope="module")
def fmt(tmp_path_factory) -> MedicalFormatter:
    vocabulary = MedicalVocabCorrector("endocrinology", tmp_path_factory.mktemp("terms") / "custom.txt")
    return MedicalFormatter(vocab_corrector=vocabulary)


def test_every_endocrine_word_is_left_alone(fmt) -> None:
    for word in sorted(ENDO_ALL):
        assert fmt.vocab_corrector.correct(f"Note {word} now") == f"Note {word} now"


@pytest.mark.parametrize(
    ("spoken", "written"),
    [
        ("A 1C is 8.4%, up from 7.2%.", "A1c is 8.4%, up from 7.2%."),
        ("Hemoglobin A1c is 8.4%.", "HbA1c is 8.4%."),
        ("Basal rate from midnight to 6 a.m.", "Basal rate from midnight to 6 AM."),
        ("Check at 6 a.m. and 9 p.m. daily.", "Check at 6 AM and 9 PM daily."),
        ("A 6, mm, microadenoma.", "A 6 mm, microadenoma."),
        ("DEXA shows a T score of minus 2.7 today.", "DEXA shows a T-score of -2.7 today."),
        ("Give one unit per 10 grams.", "Give 1 unit per 10 g."),
        ("She was started on Zig Duo last month.", "She was started on Xigduo last month."),
        ("The patient Mr. Lantos is better.", "The patient Mr. Lantos is better."),
        ("Continue Lantos 18 units.", "Continue Lantus 18 units."),
    ],
)
def test_endocrine_dictation(fmt, spoken, written) -> None:
    assert fmt.format(spoken) == written


def _scorer(best: str, by: float):
    """Pretend the audio fits one term, and everything else much worse."""
    return lambda before, options, after: [0.0, *(-by if best in o.lower() else -60.0 for o in options[1:])]


def test_strong_audio_evidence_fixes_and_medium_evidence_only_suggests(fmt) -> None:
    words = "He is taking Tressie butt every day.".split()
    strong = find_terms(words, set(), fmt.vocab_corrector, _scorer("tresiba", 1.0))
    assert [(f.term, f.certain, words[f.start]) for f in strong] == [("Tresiba", True, "Tressie")]
    medium = find_terms(words, set(), fmt.vocab_corrector, _scorer("tresiba", 14.0))
    assert [(f.term, f.certain) for f in medium] == [("Tresiba", False)]
    assert find_terms(words, set(), fmt.vocab_corrector, _scorer("tresiba", 50.0)) == []


@pytest.mark.parametrize("text", ["Start Lef Amir 8 units.", "Start no Lef Amir."])
def test_dose_and_negatives_are_never_replaced(fmt, text) -> None:
    words = text.split()
    for finding in find_terms(words, set(), fmt.vocab_corrector, lambda b, options, a: [0.0] * len(options)):
        assert not {"8", "no", "units."} & set(words[finding.start : finding.end])


def test_names_and_plain_english_are_not_checked(fmt) -> None:
    def never(*_):
        raise AssertionError("should not be scored")

    assert find_terms("I spoke with Dr. Januzewski about her results.".split(), set(), fmt.vocab_corrector, never) == []


def test_suggestion_covering_several_words_is_marked_once(fmt) -> None:
    out = fmt.format("He is taking Tressie butt every day.", doubts=[Doubt(3, "Tressie butt", ["Tresiba"], length=2)])
    assert out == "He is taking [unclear: Tresiba? Tressie butt?] every day."
