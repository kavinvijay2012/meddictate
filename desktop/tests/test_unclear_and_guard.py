"""Tests for marking unsure words and for the lock on grammar changes."""

from __future__ import annotations

import pytest

from meddictate.cohere_engine import Doubt
from meddictate.medical_formatter import MedicalFormatter
from meddictate.note_guard import why_unsafe


@pytest.fixture(scope="module")
def fmt() -> MedicalFormatter:
    return MedicalFormatter()


def test_unsure_word_is_marked_with_what_else_it_could_be(fmt) -> None:
    doubts = [Doubt(3, "bonsai", ["appendix", "bonsai"])]
    out = fmt.format("She asked about bonsai, period.", doubts=doubts, strip_auto_trailing_period=True)
    # Real words come first, with the raw sound kept as a hint
    assert out.startswith("She asked about [unclear: appendix? bonsai?]") and out.endswith(".")


def test_word_recognised_as_a_drug_and_spoken_commands_are_not_marked(fmt) -> None:
    out = fmt.format("Start Lysinapril 10 mg period.", doubts=[Doubt(1, "Lysinapril", []), Doubt(4, "period", [])])
    assert out == "Start lisinopril 10 mg."


def test_exact_drug_name_is_only_marked_when_very_unsure(fmt) -> None:
    text = "Stop cefazolin today."
    assert fmt.format(text, doubts=[Doubt(1, "cefazolin", [], confidence=0.55)]) == text
    assert "[unclear: cefazolin?]" in fmt.format(text, doubts=[Doubt(1, "cefazolin", [], confidence=0.2)])


def test_marking_keeps_capitals_and_repeated_words_right(fmt) -> None:
    out = fmt.format("Pain in the pain clinic.", doubts=[Doubt(3, "pain", ["spine"])])
    assert out == "Pain in the [unclear: pain? spine?] clinic."
    assert fmt.format("bonsai was seen", doubts=[Doubt(0, "bonsai", [])]).startswith("[unclear: ")


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("patient have chest pain since two day", "The patient has had chest pain for two days."),
        ("she feel shaky when her sugar drop below 60", "She feels shaky when her sugar drops below 60."),
        ("she take lisinopril 10 mg daily and feel good", "She takes lisinopril 10 mg daily and feels good."),
        ("he do not have fever", "He doesn't have fever."),
        ("the pain start yesterday and it getting worse", "The pain started yesterday and it is getting worse."),
        ("patient were told to stopped the glipizide", "The patient was told to stop the glipizide."),
        ("the nodule have grew from 1.2 to 1.8 cm", "The nodule has grown from 1.2 to 1.8 cm."),
        ("start [unclear: lisinopril? amlodipine?] today", "Start [unclear: lisinopril? amlodipine?] today."),
    ],
)
def test_grammar_fixes_are_allowed(before, after) -> None:
    assert why_unsafe(before, after) is None


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("start lisinopril 10 mg", "Start lisinopril 100 mg."),
        ("start prednisone", "Start prednisolone."),
        ("no chest pain", "Chest pain."),
        ("she denies fever", "She has fever."),
        ("he does not have pain", "He has pain."),
        ("pain in left knee", "Pain in the right knee."),
        ("has cough", "Has a severe cough."),
        ("has cough and headache", "Has a cough."),
        ("blood pressure 128/78", "Blood pressure 128/87."),
        ("take [unclear: aspirin?] daily", "Takes aspirin daily."),
        ("no fever but has pain", "Has fever but no pain."),
        ("two days of pain", "Three days of pain."),
        ("he takes aspirin", "She takes aspirin."),
        ("patient takes aspirin", "He takes aspirin."),
        ("may have pneumonia", "Has pneumonia."),
        ("aspirin or ibuprofen", "Aspirin and ibuprofen."),
        ("she had chest pain", "She has chest pain."),
        ("he can take aspirin", "He can't take aspirin."),
        ("stop aspirin start apixaban", "Start aspirin, stop apixaban."),
        ("has cough", ""),
        ("he was not took his insulin", "He was not taken his insulin."),
        ("she take lisinopril", "She took lisinopril."),
        ("stop the metformin", "Stopped the metformin."),
        ("he has diabetes", "He had diabetes."),
        ("she stopped aspirin", "She stops aspirin."),
        ("increase from 18 to 22", "Increase to 18 from 22."),
    ],
)
def test_changes_to_the_facts_are_rejected(before, after) -> None:
    assert why_unsafe(before, after)


def test_note_is_split_without_breaking_numbers_or_unclear_marks() -> None:
    from meddictate.note_cleanup import split_note

    note = "Creatinine is 2.1 today. Start [unclear: lisinopril? amlodipine?] 10 mg. Better?\n\nPlan: rest."
    assert split_note(note) == [
        ["Creatinine is 2.1 today.", "Start [unclear: lisinopril? amlodipine?] 10 mg.", "Better?"], [], ["Plan: rest."],
    ]


@pytest.mark.parametrize("reply", ["Start lisinopril 100 mg.", "Start lisinopril 10 mg.\nAlso rest.", ""])
def test_unsafe_model_reply_leaves_the_sentence_as_dictated(reply) -> None:
    from meddictate.note_cleanup import NoteCleaner

    cleaner = NoteCleaner.__new__(NoteCleaner)
    cleaner._rewrite = lambda _: reply
    result = cleaner.clean_sentence("start lisinopril 10 mg")
    assert result.after == "start lisinopril 10 mg" and result.rejected


def test_clean_up_button_opens_the_review_with_the_dictated_note(monkeypatch, tmp_path) -> None:
    from meddictate import tray_gui
    from meddictate.config import Settings

    opened = []
    monkeypatch.setattr(tray_gui, "ReviewWindow", lambda root, note, models, make: opened.append(note))
    monkeypatch.setattr(tray_gui, "model_folder", lambda models: tmp_path)
    app = tray_gui.MedDictateTrayApp.__new__(tray_gui.MedDictateTrayApp)
    app.root, app.settings, app._note = None, Settings(), "Patient have cough. "
    app.clean_up_note()
    assert opened == ["Patient have cough. "]
