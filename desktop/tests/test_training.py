"""Checks for the training scripts that do not need a GPU."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

TRAINING = Path(__file__).parents[2] / "training"
sys.path.insert(0, str(TRAINING))

import build_notebook  # noqa: E402
import evaluate_parakeet as evaluate  # noqa: E402
import make_dataset as dataset  # noqa: E402
import train_parakeet_nemo as training  # noqa: E402


def test_every_word_is_practised_and_tested_with_different_voices_and_sentences() -> None:
    words = build_notebook.app_words()
    train, test = dataset.plan_clips(words, per_word=8)
    assert {c["word"] for c in train} == {c["word"] for c in test} == set(words)
    assert not {c["voice"] for c in train} & {c["voice"] for c in test}
    assert not {c["text"] for c in train} & {c["text"] for c in test}
    assert all(c["word"].lower() in c["text"].lower() for c in train + test)
    assert not any("milligram" in c["text"] or re.search(r"\d", c["spoken"]) for c in train + test)


def test_word_list_accepts_custom_terms_format(tmp_path) -> None:
    path = tmp_path / "words.txt"
    path.write_text("# note\nlisten april => lisinopril\nOzempic\nozempic\n\n", encoding="utf-8")
    assert dataset.load_words(path) == ["lisinopril", "Ozempic"]


def test_scoring_counts_word_errors_and_missed_medical_words() -> None:
    rows = [{"text": "Start lisinopril 2.5 mg daily.", "word": "lisinopril"}, {"text": "Rule out sepsis.", "word": "sepsis"}]
    result = evaluate.score(rows, ["Start licinopril 2.5 mg daily", "rule out sepsis"])
    assert result["word_error_percent"] == 12.5
    assert result["medical_words_right_percent"] == 50.0
    assert [m["word"] for m in result["missed"]] == ["lisinopril"]


@pytest.mark.parametrize(
    ("medical", "real", "expected"), [(90, 10.0, True), (90, 11.0, False), (50, 10.0, False)]
)
def test_new_model_must_improve_without_getting_worse(medical, real, expected) -> None:
    def results(right, errors):
        return {"medical": {"medical_words_right_percent": right}, "real": {"word_error_percent": errors}}

    assert evaluate.verdict(results(50, 10.0), results(medical, real))[0] is expected


def test_whole_speakers_are_held_out() -> None:
    rows = [{"speaker": f"dr{i % 5}", "n": i} for i in range(50)]
    train, test = training.split_recordings(rows)
    assert test and not {r["speaker"] for r in train} & {r["speaker"] for r in test}


def test_notebook_is_up_to_date_and_valid_python() -> None:
    saved = json.loads((TRAINING / "MedDictate_Train.ipynb").read_text(encoding="utf-8"))
    assert saved == build_notebook.build(), "Run training/build_notebook.py again"
    for cell in saved["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and not source.startswith("%%writefile words.txt"):
            compile(re.sub(r"^%%writefile .*\n", "", source), "cell", "exec")
