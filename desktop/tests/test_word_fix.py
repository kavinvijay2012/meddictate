"""The "correct word" voice command."""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from meddictate.asr_engine import TranscriptionResult
from meddictate.cohere_engine import Doubt
from meddictate.config import Settings
from meddictate.medical_vocab import MedicalVocabCorrector
from meddictate.pairing import PairingSession
from meddictate.server import DictationServer
from meddictate.word_fix import NO_GUESS, NOTHING_UNCLEAR, choose_word, parse_command


@pytest.fixture(scope="module")
def vocabulary(tmp_path_factory) -> MedicalVocabCorrector:
    return MedicalVocabCorrector("endocrinology", tmp_path_factory.mktemp("t") / "custom.txt")


@pytest.mark.parametrize(
    ("heard", "before", "said"),
    [
        ("Correct word.", "", ""),
        ("Correct words", "", ""),
        ("Correct. Word.", "", ""),
        ("Correct world.", "", ""),
        ("Corrected word.", "", ""),
        ("Correct the last unclear word.", "", ""),
        ("Correct word, Tresiba.", "", "Tresiba."),
        ("correct the word lisinopril", "", "lisinopril"),
        ("Start Tresiba 10 units. Correct word.", "Start Tresiba 10 units.", ""),
    ],
)
def test_command_is_recognised(heard, before, said) -> None:
    command = parse_command(heard)
    assert (command.before, command.said) == (before, said)


@pytest.mark.parametrize(
    "heard",
    ["That is the correct word.", "She could not find the correct word.", "Correct dose.", "Correct the sodium slowly."],
)
def test_ordinary_dictation_is_not_a_command(heard) -> None:
    assert parse_command(heard) is None


@pytest.mark.parametrize(
    ("mark", "said", "word"),
    [
        ("[unclear: Tresiba? Tressie butt?]", "", "Tresiba"),
        ("[unclear: Sharko? sarcoma?]", "", "sarcoma"),
        ("[unclear: Zzgrbl?]", "", None),
        ("[unclear: Ocytoma?]", "", None),
        ("[unclear: Sharko?]", "", None),
        ("[unclear: karandiya?]", "", "Kerendia"),
        ("[unclear: big? Biguanide?]", "", "Biguanide"),
        ("[unclear: Sharko?]", "Charcot.", "Charcot"),
        ("[unclear: clinic? cleaning?]", "second one", "cleaning"),
        ("[unclear: clinic? cleaning?]", "number two", "cleaning"),
        ("[unclear: clinic?]", "third", None),
        ("[unclear: Kowalski?]", "[unclear: Kowalski?]", "Kowalski"),
        ("[unclear: lantis?]", "[unclear: Lantus? lantis?]", "[unclear: Lantus? lantis?]"),
        ("[unclear: 70? 17?]", "", "70"),
        ("[unclear: Viola?]", "toujeo", "Toujeo"),
        ("[unclear: Viola?]", "sharko", "[unclear: sharko?]"),
        ("[unclear: sharko?]", "sharko", "sharko"),
    ],
)
def test_word_choice(vocabulary, mark, said, word) -> None:
    assert choose_word(mark, said, vocabulary) == word


class _ASR:
    status_info = {"loaded": True}

    def __init__(self, results) -> None:
        self.results = results

    def transcribe_pcm16(self, pcm, sample_rate=16000, context_tail=""):
        text, doubts = self.results.pop(0)
        return TranscriptionResult(text=text, duration_sec=1.0, inference_ms=1.0, doubts=doubts)


class _Page:
    """A text box with the cursor at the end, that can be told the cursor moved."""

    def __init__(self) -> None:
        self.text, self.moved = "", False

    def type_text(self, text, append_space=True) -> None:
        self.text += text + (" " if append_space and not text.endswith(("\n", " ")) else "")

    def replace_mark(self, mark, word, distance) -> str:
        start = len(self.text) - distance - len(mark)
        if self.moved or self.text[start : start + len(mark)] != mark:
            return "moved"
        self.text = self.text[:start] + word + self.text[start + len(mark) :]
        return ""


def _say(results, moved=False):
    rng = np.random.default_rng(1)
    sound = np.r_[rng.normal(0, 2600, 19200), rng.normal(0, 30, 8000)].astype(np.int16).tobytes()
    page = _Page()
    page.moved = moved
    count = sum("orrect word" in text for text, _ in results)
    server = DictationServer(Settings(), PairingSession("127.0.0.1", 8765, "k"), asr=_ASR(list(results)), typer=page)
    server.formatter.set_specialty("endocrinology")
    replies = []
    with TestClient(server.app).websocket_connect("/ws/dictate?token=k") as ws:
        ws.send_text(json.dumps({"type": "start"}))
        for _ in results:
            ws.send_bytes(sound)
        while len(replies) < count:
            message = ws.receive_json()
            if message["type"] == "correction":
                replies.append(message)
    return page.text, replies


UNCLEAR = ("Start Tressie butt 10 units.", [Doubt(1, "Tressie butt", ["Tresiba"], length=2)])


def test_best_guess_replaces_the_mark_and_keeps_the_dose() -> None:
    text, replies = _say([UNCLEAR, ("Correct word.", [])])
    assert text == "Start Tresiba 10 units " and replies[0]["word"] == "Tresiba"


def test_spoken_word_replaces_the_mark() -> None:
    assert _say([UNCLEAR, ("Correct word, Toujeo.", [])])[0] == "Start Toujeo 10 units "


def test_repeating_it_settles_the_one_before() -> None:
    earlier = ("She takes glorbin now.", [Doubt(2, "glorbin", ["glargine"])])
    text, _ = _say([earlier, UNCLEAR, ("Correct word.", []), ("Correct word.", [])])
    assert "[unclear" not in text and "glargine" in text and "Tresiba" in text


def test_nothing_changes_when_the_cursor_moved_or_nothing_is_unclear() -> None:
    text, replies = _say([UNCLEAR, ("Correct word.", [])], moved=True)
    assert "[unclear: Tresiba? Tressie butt?]" in text and "moved" in replies[0]["message"]
    text, replies = _say([("No fever.", []), ("Correct word.", [])])
    assert text == "No fever " and replies[0]["message"] == NOTHING_UNCLEAR
    assert _say([("Seen by Zzgrbl.", [Doubt(2, "Zzgrbl", [])]), ("Correct word.", [])])[1][0]["message"] == NO_GUESS
