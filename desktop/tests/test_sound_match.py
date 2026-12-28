"""Tests for correcting medical words by sound, and above all for what must not change."""

from __future__ import annotations

import pytest

from meddictate.medical_vocab import MedicalVocabCorrector
from meddictate.medical_words import APP_DRUGS, OTHER_DRUGS, OTHER_TERMS, PROPER_NAMES


@pytest.fixture(scope="module")
def corrector(tmp_path_factory) -> MedicalVocabCorrector:
    return MedicalVocabCorrector(custom_terms_path=tmp_path_factory.mktemp("terms") / "custom.txt")


@pytest.mark.parametrize(
    ("heard", "expected"),
    [
        ("Start Lysinapril 10 mg twice daily.", "Start lisinopril 10 mg twice daily."),
        ("Increase apazaban to 2.5 mg.", "Increase apixaban to 2.5 mg."),
        ("Increase bromocryptine to 20 mg.", "Increase bromocriptine to 20 mg."),
        ("Allergic to Genuvia.", "Allergic to Januvia."),
        ("Hold a meodoron before the procedure.", "Hold amiodarone before the procedure."),
        ("Further work up for cardio megally.", "Further work up for cardiomegaly."),
    ],
)
def test_near_misses_are_corrected(corrector, heard, expected) -> None:
    assert corrector.correct(heard) == expected


def test_real_drugs_and_conditions_are_never_changed(corrector) -> None:
    for word in sorted(OTHER_DRUGS | OTHER_TERMS | APP_DRUGS):
        assert corrector.correct(f"Note {word} today") == f"Note {word} today"


@pytest.mark.parametrize("word", ["prednisolone", "hydroxyzine", "hypervolemia", "hypophosphatemia", "dysphasia"])
def test_known_dangerous_lookalikes_stay_as_dictated(corrector, word) -> None:
    assert corrector.correct(f"Note {word} today") == f"Note {word} today"


def test_ordinary_english_is_left_alone(corrector) -> None:
    text = (
        "The information was transparent and the creation of a similar reflection was centered. She was rushing "
        "through the clutter, invoking merits. Please continue walking, avoid slipping, and call if anything changes. "
        "We discussed her granddaughter's birthday, her neighbors, and the weather in September."
    )
    assert corrector.correct(text) == text


def test_custom_words_are_used_with_their_spelling(tmp_path) -> None:
    path = tmp_path / "custom.txt"
    path.write_text("Kerendia\nzorble => Zoloft\n", encoding="utf-8")
    fixed = MedicalVocabCorrector(custom_terms_path=path).correct("Start karendia and zorble.")
    assert fixed == "Start Kerendia and Zoloft."


def test_training_word_lists_match_the_app() -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[2] / "training"))
    import make_dataset

    assert make_dataset.PROPER == PROPER_NAMES and make_dataset.DRUGS <= APP_DRUGS
