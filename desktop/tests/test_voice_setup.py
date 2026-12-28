"""Voice setup: loudness profile, background filter and the phone conversation."""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from meddictate.asr_engine import TranscriptionResult
from meddictate.config import Settings
from meddictate.pairing import PairingSession
from meddictate.server import DictationServer
from meddictate.voice_setup import BackgroundFilter, SetupError, VoiceProfile, build_profile, setup_steps

RATE = 16000


def _sound(seconds: float, level: float) -> bytes:
    noise = np.random.default_rng(3).normal(0, level * 32767, round(RATE * seconds))
    return np.clip(noise, -32768, 32767).astype(np.int16).tobytes()


def _spoken(level: float) -> bytes:
    return b"".join(_sound(0.4, level * k) + _sound(0.1, 0.002) for k in (1.0, 0.6, 0.9, 0.4, 1.0, 0.7))


def _profile() -> VoiceProfile:
    return build_profile(_sound(5, 0.002), [_spoken(0.08)] * 7, _spoken(0.03))


def test_profile_sits_between_the_room_and_the_quiet_phrase() -> None:
    p = _profile()
    assert p.room < p.speech_cutoff < p.phrase_gate < 0.03 < p.voice


@pytest.mark.parametrize(
    ("room", "voice", "advice"),
    [(_sound(5, 0.05), 0.08, "room"), (_sound(1, 0.002), 0.08, "too short"), (_sound(5, 0.002), 0.0, "hear you")],
)
def test_unusable_recordings_give_advice_instead_of_a_profile(room, voice, advice) -> None:
    with pytest.raises(SetupError, match=advice):
        build_profile(room, [_spoken(voice) if voice else _sound(3, 0.002)] * 7, _spoken(0.03))


def test_profile_is_saved_as_numbers_only_and_a_damaged_file_is_ignored(tmp_path) -> None:
    path = tmp_path / "p.json"
    _profile().save(path)
    assert VoiceProfile.load(path) == _profile()
    assert path.stat().st_size < 400
    for bad in ("{", "[]", '{"room": 1}', '{"room":"x","voice":0.1,"speech_cutoff":0.1,"phrase_gate":0.1}'):
        path.write_text(bad)
        assert VoiceProfile.load(path) is None


def test_far_away_sound_and_noise_are_ignored() -> None:
    background = BackgroundFilter(_profile())
    assert background.why_ignore(_sound(2, 0.008)) == "too far away or too quiet"
    assert background.why_ignore(_sound(2, 0.08)) == "not a voice"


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


def _setup(tmp_path, texts):
    settings = Settings(voice_profile_path=tmp_path / "p.json")
    typer = _Typer()
    server = DictationServer(settings, PairingSession("127.0.0.1", 8765, "k"), asr=_ASR(texts), typer=typer)
    with TestClient(server.app).websocket_connect("/ws/dictate?token=k") as ws:
        assert ws.receive_json()["voice_setup"] is False
        ws.send_text(json.dumps({"type": "setup_start"}))
        steps = ws.receive_json()["steps"]
        for number, step in enumerate(steps):
            if number:
                ws.send_text(json.dumps({"type": "setup_next"}))
            ws.send_bytes({"room": _sound(5, 0.002), "say": _spoken(0.08), "quiet": _spoken(0.03)}[step["kind"]])
        ws.send_text(json.dumps({"type": "setup_finish"}))
        reply = ws.receive_json()
        if reply["type"] == "setup_done":
            # Noise is reported to the phone, and never typed
            ws.send_text(json.dumps({"type": "start", "mode": "continuous"}))
            assert ws.receive_json()["state"] == "listening"
            ws.send_bytes(_sound(1, 0.08) + _sound(1, 0.002))
            assert ws.receive_json()["type"] == "ignored"
            ws.send_text(json.dumps({"type": "set_filter", "on": False}))
            assert ws.receive_json() == {"type": "filter_updated", "filter": False}
    return server, typer, reply


def test_phone_setup_turns_the_filter_on_and_types_nothing(tmp_path) -> None:
    texts = [s["text"] for s in setup_steps("general") if s["kind"] != "room"]
    server, typer, reply = _setup(tmp_path, texts)
    assert reply["type"] == "setup_done" and reply["understood"] >= 90
    assert typer.typed == []
    assert VoiceProfile.load(tmp_path / "p.json").enabled is False


def test_setup_is_rejected_when_the_phrases_were_not_read(tmp_path) -> None:
    server, typer, reply = _setup(tmp_path, ["something else entirely"] * 8)
    assert reply["type"] == "setup_failed" and server.background is None
    assert not (tmp_path / "p.json").exists() and typer.typed == []
