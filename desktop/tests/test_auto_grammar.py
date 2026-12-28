"""Automatic grammar: each sentence is fixed before typing, and dictation is never lost."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from meddictate import server as server_module
from meddictate.asr_engine import TranscriptionResult
from meddictate.config import Settings
from meddictate.note_cleanup import NoteCleaner
from meddictate.pairing import PairingSession
from meddictate.server import DictationServer

RATE = 16000


def _sound(seconds: float, level: float) -> bytes:
    noise = np.random.default_rng(3).normal(0, level * 32767, round(RATE * seconds))
    return np.clip(noise, -32768, 32767).astype(np.int16).tobytes()


PHRASE = _sound(1.2, 0.08) + _sound(0.5, 0.001)


class _ASR:
    status_info = {"loaded": True}

    def __init__(self, texts: list[str]) -> None:
        self.texts = texts

    def transcribe_pcm16(self, pcm, sample_rate=16000, context_tail=""):
        return TranscriptionResult(text=self.texts.pop(0), duration_sec=1.0, inference_ms=1.0)


class _Typer:
    def __init__(self) -> None:
        self.typed: list[str] = []

    def type_text(self, text, append_space=True) -> None:
        self.typed.append(text)


class _Cleaner:
    def __init__(self, fix) -> None:
        self.clean_text = fix


def _server(tmp_path, texts, fix):
    settings = Settings(auto_clean=True, models_dir=tmp_path)
    typer = _Typer()
    server = DictationServer(settings, PairingSession("127.0.0.1", 8765, "k"), asr=_ASR(texts), typer=typer)
    server.cleaner = _Cleaner(fix)
    return TestClient(server.app), typer


def _until(ws, kind: str) -> dict:
    while True:
        message = ws.receive_json()
        if message["type"] == kind:
            return message


def test_pauses_inside_a_sentence_are_joined_before_fixing(tmp_path) -> None:
    client, typer = _server(tmp_path, ["patient have.", "chest pain period"], lambda t: t.replace("have", "has"))
    with client.websocket_connect("/ws/dictate?token=k") as ws:
        ws.send_text(json.dumps({"type": "start"}))
        ws.send_bytes(PHRASE + PHRASE)
        shown = _until(ws, "transcript")
    assert typer.typed == ["Patient has chest pain."]
    assert shown["said"] == "Patient have chest pain." and shown["formatted"] == "Patient has chest pain."


def test_text_is_typed_after_a_pause_without_a_spoken_period(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(server_module, "SCRAP_WAIT_SEC", 0.1)
    client, typer = _server(tmp_path, ["no fever"], lambda t: t)
    with client.websocket_connect("/ws/dictate?token=k") as ws:
        ws.send_text(json.dumps({"type": "start"}))
        ws.send_bytes(PHRASE)
        assert "said" not in _until(ws, "transcript")
        assert typer.typed == ["No fever"]


@pytest.mark.parametrize("how", ["stop", "disconnect", "newline"])
def test_held_text_is_never_lost(tmp_path, how) -> None:
    client, typer = _server(tmp_path, ["no fever"], lambda t: t)
    with client.websocket_connect("/ws/dictate?token=k") as ws:
        ws.send_text(json.dumps({"type": "start"}))
        ws.send_bytes(PHRASE)
        while _until(ws, "status")["state"] != "transcribing":
            pass
        _until(ws, "status")
        if how == "stop":
            ws.send_text(json.dumps({"type": "stop"}))
            _until(ws, "transcript")
        elif how == "newline":
            ws.send_text(json.dumps({"type": "command", "action": "newline"}))
            _until(ws, "transcript")
        else:
            ws.close()
            for _ in range(40):  # the server finishes on its own after the phone is gone
                if typer.typed:
                    break
                time.sleep(0.05)
    assert typer.typed == ["No fever"] + (["\n"] if how == "newline" else [])


@pytest.mark.parametrize("problem", ["crash", "slow"])
def test_a_failing_model_types_what_was_heard(tmp_path, monkeypatch, problem) -> None:
    monkeypatch.setattr(server_module, "MAX_CLEAN_SEC", 0.2)

    def fix(text):
        if problem == "crash":
            raise RuntimeError
        time.sleep(0.6)
        return "too late"

    client, typer = _server(tmp_path, ["no fever period"], fix)
    with client.websocket_connect("/ws/dictate?token=k") as ws:
        ws.send_text(json.dumps({"type": "start"}))
        ws.send_bytes(PHRASE)
        _until(ws, "transcript")
    assert typer.typed == ["No fever."]


def _cleaner(reply=None, scores=None) -> NoteCleaner:
    cleaner = NoteCleaner.__new__(NoteCleaner)
    cleaner._rewrite = lambda s: reply or s
    cleaner.score_options = lambda s, m: scores
    return cleaner


def test_live_fix_keeps_line_breaks_and_unfinished_sentences() -> None:
    assert _cleaner("He has pain.").clean_text("he have pain") == "he has pain"
    assert _cleaner().clean_text("No fever today.\n\nPlan: rest at home.") == "No fever today.\n\nPlan: rest at home."


def test_short_headings_are_left_alone() -> None:
    assert _cleaner("Assessment: he has pneumonia.").clean_sentence("Assessment.").after == "Assessment."


def test_best_guess_comes_first_but_the_mark_stays() -> None:
    cleaner = _cleaner(scores=[(9.0, "clinic"), (0.0, "cleaning")])
    text = "Seen in [unclear: cleaning? clinic?] today."
    assert cleaner.clean_text(text) == "Seen in [unclear: clinic? cleaning?] today."
    assert _cleaner(scores=[(0.0, "70")]).clean_text("Below [unclear: 70?] today.") == "Below [unclear: 70?] today."


def test_grammar_looks_past_a_joining_word() -> None:
    fixed = _cleaner("She has low sugars.").clean_text("but she have low sugars")
    assert fixed == "but she has low sugars"


def test_and_lantus_is_not_a_place() -> None:
    from meddictate.medical_formatter import MedicalFormatter

    formatter = MedicalFormatter()
    assert "and Lantus 22 units" in formatter.format("Metformin, Atlantis 22 units at bedtime.")
    assert "Atlantis" in formatter.format("She went to Atlantis on vacation.")
