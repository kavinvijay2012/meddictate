"""Nephrology vocabulary and spoken kidney-clinic shorthand."""

from __future__ import annotations

import pytest

from meddictate.medical_formatter import MedicalFormatter
from meddictate.medical_vocab import MedicalVocabCorrector
from meddictate.nephrology_words import NEPH_ALL, NEPH_BRANDS, NEPH_DRUGS, NEPH_NAMES
from meddictate.voice_setup import PHRASES


@pytest.fixture(scope="module")
def fmt(tmp_path_factory) -> MedicalFormatter:
    vocabulary = MedicalVocabCorrector("nephrology", tmp_path_factory.mktemp("terms") / "custom.txt")
    return MedicalFormatter(vocab_corrector=vocabulary)


def test_every_nephrology_word_is_left_alone(fmt) -> None:
    for word in sorted(NEPH_ALL):
        # Only the capitals may change (PhosLo, CellCept)
        assert fmt.vocab_corrector.correct(f"Note {word} now").lower() == f"note {word} now"


def test_generic_drugs_are_not_written_as_brands() -> None:
    assert not NEPH_DRUGS & (NEPH_BRANDS | NEPH_NAMES)


@pytest.mark.parametrize(
    ("spoken", "written"),
    [
        ("Continue sevelamir 800 milligrams with meals.", "Continue sevelamer 800 mg with meals."),
        ("Start velfora with meals.", "Start Velphoro with meals."),
        ("She takes care endia 10 mg daily.", "She takes Kerendia 10 mg daily."),
        ("Continue cell cept 500 mg.", "Continue CellCept 500 mg."),
        ("Please continue Quinn April for now.", "Please continue quinapril for now."),
        ("The note describes protein uric disease.", "The note describes proteinuric disease."),
        ("K T over V is 1.4.", "Kt/V is 1.4."),
        ("CKD stage 3 b with proteinuria.", "CKD stage 3b with proteinuria."),
        ("Start c v v h d f today.", "Start CVVHDF today."),
        ("Start c v v h today.", "Start CVVH today."),
        ("Likely barter syndrome.", "Likely Bartter syndrome."),
        ("Tank off catheter is clean.", "Tenckhoff catheter is clean."),
    ],
)
def test_nephrology_dictation(fmt, spoken, written) -> None:
    assert fmt.format(spoken) == written


@pytest.mark.parametrize(
    "text",
    [
        "The patient Mr. Wilson is better.",
        "Potassium is 5.9 and sodium is 128.",
        "She has hypokalemia, not hyperkalemia.",
        "Hypovolemic hyponatremia, not hypervolemic.",
        "Oliguria without anuria.",
        "Check urine protein uric acid and phosphate.",
        "Return in 3 months for stage 3 a week after labs.",
    ],
)
def test_nephrology_leaves_correct_text_alone(fmt, text) -> None:
    assert fmt.format(text) == text


def test_picking_nephrology_favours_its_terms(tmp_path) -> None:
    vocabulary = MedicalVocabCorrector("nephrology", tmp_path / "custom.txt")
    assert vocabulary.in_focus("sevelamer") and not vocabulary.in_focus("tresiba")
    vocabulary.set_specialty("endocrinology")
    assert vocabulary.in_focus("tresiba") and not vocabulary.in_focus("sevelamer")
    vocabulary.set_specialty("general")
    assert not vocabulary.in_focus("sevelamer")


def test_voice_setup_has_nephrology_sentences() -> None:
    assert len(PHRASES["nephrology"]) == len(PHRASES["general"])
