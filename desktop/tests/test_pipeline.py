"""Unit tests for MedDictate medical formatting, pairing, and WebSocket server."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from meddictate.asr_engine import TranscriptionResult
from meddictate.config import Settings
from meddictate.medical_formatter import MedicalFormatter
from meddictate.pairing import PairingSession
from meddictate.server import DictationServer


class _MockASR:
    status_info = {"loaded": True, "model": "mock-medical", "device": "cpu", "compute_type": "int8"}

    def transcribe_pcm16(self, pcm16_bytes: bytes, sample_rate: int = 16000, context_tail: str = ""):
        return TranscriptionResult(
            text="patient takes 500 milligrams metformin b i d period blood pressure 128 over 78 new paragraph assessment colon stable",
            duration_sec=len(pcm16_bytes) / (sample_rate * 2),
            inference_ms=12.5,
        )


class _MockTyper:
    def __init__(self) -> None:
        self.typed: list[str] = []

    def type_text(self, text: str, append_space: bool = True) -> None:
        self.typed.append(text)


def test_medical_formatter_commands_and_units() -> None:
    fmt = MedicalFormatter()
    raw = (
        "patient presents with chest pain period hemoglobin a1c is 6.8 comma "
        "blood pressure 134 over 82 period start lisinopril 10 milligrams p o daily new paragraph "
        "assessment colon hypertension"
    )
    out = fmt.format(raw)
    assert out == (
        "Patient presents with chest pain. HbA1c is 6.8, "
        "blood pressure 134/82. Start lisinopril 10 mg PO daily\n\n"
        "Assessment: Hypertension"
    )


def test_websocket_dictation_flow() -> None:
    settings = Settings(auto_type_enabled=True, model_name_or_path="tiny.en")
    pairing = PairingSession(host="127.0.0.1", port=8765, token="test-secret-token")
    typer = _MockTyper()
    server = DictationServer(settings=settings, pairing=pairing, asr=_MockASR(), typer=typer)
    client = TestClient(server.app)

    # Health check works
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["ok"] is True

    # Connect with valid token, stream PCM bytes, commit, and verify formatted output + typing
    with client.websocket_connect("/ws/dictate?token=test-secret-token") as ws:
        connected = ws.receive_json()
        assert connected["type"] == "connected"

        ws.send_text(json.dumps({"type": "start", "mode": "manual"}))
        assert ws.receive_json()["state"] == "listening"

        # 0.5s of dummy 16kHz PCM16 audio
        ws.send_bytes(b"\x01\x00" * 8000)
        ws.send_text(json.dumps({"type": "commit"}))

        assert ws.receive_json()["state"] == "transcribing"
        transcript = ws.receive_json()
        assert transcript["type"] == "transcript"
        assert transcript["typed"] is True
        assert "500 mg" in transcript["formatted"]
        assert "BID." in transcript["formatted"]
        assert "128/78" in transcript["formatted"]
        assert "\n\nAssessment: Stable" in transcript["formatted"]
        assert typer.typed == [transcript["formatted"]]


def test_continuous_live_streaming_auto_transcribes_without_stop() -> None:
    import numpy as np

    settings = Settings(auto_type_enabled=True, model_name_or_path="tiny.en")
    pairing = PairingSession(host="127.0.0.1", port=8765, token="live-token", use_tls=False)
    typer = _MockTyper()
    server = DictationServer(settings=settings, pairing=pairing, asr=_MockASR(), typer=typer)
    client = TestClient(server.app)

    # Generate 0.6s of "speech" (loud tone) followed by 0.8s of silence
    t = np.linspace(0, 0.6, int(16000 * 0.6), dtype=np.float32)
    speech_pcm = (np.sin(2 * np.pi * 300 * t) * 8000).astype(np.int16).tobytes()
    silence_pcm = (np.zeros(int(16000 * 0.8), dtype=np.int16)).tobytes()

    with client.websocket_connect("/ws/dictate?token=live-token") as ws:
        assert ws.receive_json()["type"] == "connected"
        ws.send_text(json.dumps({"type": "start", "mode": "continuous"}))
        assert ws.receive_json()["state"] == "listening"

        # Stream speech + natural pause — NO commit or stop message sent!
        ws.send_bytes(speech_pcm)
        ws.send_bytes(silence_pcm)

        assert ws.receive_json()["state"] == "transcribing"
        transcript = ws.receive_json()
        assert transcript["type"] == "transcript"
        assert transcript["typed"] is True
        assert len(typer.typed) == 1
        # Returns automatically to listening for the next sentence!
        assert ws.receive_json()["state"] == "listening"


def test_phone_neural_engine_text_mode() -> None:
    settings = Settings(auto_type_enabled=True, model_name_or_path="phone-ai")
    pairing = PairingSession(host="127.0.0.1", port=8765, token="ane-token", use_tls=False)
    typer = _MockTyper()
    server = DictationServer(settings=settings, pairing=pairing, asr=_MockASR(), typer=typer)
    client = TestClient(server.app)

    with client.websocket_connect("/ws/dictate?token=ane-token") as ws:
        connected = ws.receive_json()
        assert connected["asr"]["device"] == "iphone-ane"

        ws.send_text(
            json.dumps(
                {
                    "type": "text",
                    "text": "start apixaban 5 milligrams b i d period blood pressure 124 over 76",
                    "inference_ms": 118.4,
                }
            )
        )
        msg = ws.receive_json()
        assert msg["type"] == "transcript"
        assert msg["source"] == "iphone-ane"
        assert msg["typed"] is True
        assert msg["formatted"] == "Start apixaban 5 mg BID. Blood pressure 124/76"
        assert typer.typed == ["Start apixaban 5 mg BID. Blood pressure 124/76"]


def test_medical_phonetic_and_fuzzy_corrector() -> None:
    fmt = MedicalFormatter()
    raw = (
        "patient has dis knee a and tack a cardia period "
        "start a picks a ban 5 milligrams and listen april 10 milligrams period "
        "rule out new mo thorax and plural effusion"
    )
    out = fmt.format(raw)
    assert "dyspnea" in out
    assert "tachycardia." in out
    assert "apixaban 5 mg" in out
    assert "lisinopril 10 mg." in out
    assert "pneumothorax" in out
    assert "pleural effusion" in out


def test_continuous_pause_strips_auto_period_and_keeps_case() -> None:
    fmt = MedicalFormatter()
    # Parakeet auto-added a trailing period on a mid-sentence pause
    part1 = fmt.format("Patient is a 64 year old male.", strip_auto_trailing_period=True, capitalize_start=True)
    assert part1 == "Patient is a 64 year old male"
    # Next chunk continues mid-sentence in lowercase and respects spoken "period"
    part2 = fmt.format("With atrial fibrillation period.", strip_auto_trailing_period=True, capitalize_start=False)
    assert part2 == "with atrial fibrillation."


def test_nephrology_specialty_pack() -> None:
    fmt = MedicalFormatter()
    fmt.set_specialty("nephrology")
    raw = (
        "patient with c k d stage 4 and i g a nephropathy period "
        "check b u n comma crea tinine comma u a c r comma and p t h period "
        "start finer enone 10 milligrams and lo kelma for hyper kalemia"
    )
    out = fmt.format(raw)
    assert "CKD stage 4" in out
    assert "IgA nephropathy." in out
    assert "BUN, creatinine, UACR, and PTH." in out
    assert "finerenone 10 mg" in out
    assert "Lokelma" in out
    assert "hyperkalemia" in out


def test_next_line_and_next_paragraph_preserved() -> None:
    fmt = MedicalFormatter()
    assert fmt.format("next line.", strip_auto_trailing_period=True) == "\n"
    assert fmt.format("next paragraph.", strip_auto_trailing_period=True) == "\n\n"
    assert fmt.format("Patient is stable next line.", strip_auto_trailing_period=True) == "Patient is stable\n"
    assert fmt.format("Plan colon continue meds next paragraph.", strip_auto_trailing_period=True) == "Plan: Continue meds\n\n"


def test_endocrinology_specialty_pack() -> None:
    fmt = MedicalFormatter()
    fmt.set_specialty("endocrinology")
    raw = (
        "patient with t 2 d m and hashi moto thyroid itis period "
        "check t s h comma free t 4 comma and c peptide period "
        "start oh zempic or moon jaro and methima zole for pheo chromocytoma workup"
    )
    out = fmt.format(raw)
    assert "T2DM" in out
    assert "Hashimoto thyroiditis." in out
    assert "TSH, free T4, and C-peptide." in out
    assert "Ozempic" in out
    assert "Mounjaro" in out
    assert "methimazole" in out
    assert "pheochromocytoma" in out


@pytest.mark.parametrize("goes_on", [False, True])
def test_transcribing_starts_during_the_pause_and_is_not_repeated(goes_on) -> None:
    import numpy as np

    class Counting(_MockASR):
        def __init__(self) -> None:
            self.heard: list[bytes] = []

        def transcribe_pcm16(self, pcm16_bytes, sample_rate=16000, context_tail=""):
            self.heard.append(pcm16_bytes)
            return super().transcribe_pcm16(pcm16_bytes, sample_rate, context_tail)

    asr, typer = Counting(), _MockTyper()
    pairing = PairingSession(host="127.0.0.1", port=8765, token="live-token", use_tls=False)
    server = DictationServer(settings=Settings(model_name_or_path="tiny.en"), pairing=pairing, asr=asr, typer=typer)
    tone = (np.sin(np.arange(24000) / 8) * 8000).astype(np.int16).tobytes()

    def quiet(seconds: float) -> bytes:
        return bytes(int(16000 * seconds) * 2)

    with TestClient(server.app).websocket_connect("/ws/dictate?token=live-token") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "start", "mode": "continuous"}))
        ws.receive_json()
        ws.send_bytes(tone + quiet(0.14))  # not yet long enough to be sure
        ws.send_bytes((tone if goes_on else b"") + quiet(0.5))
        while ws.receive_json()["type"] != "transcript":
            pass
    # If speech went on, the early result is not used and the whole phrase is transcribed
    assert [len(h) > len(tone) * 1.5 for h in asr.heard] == ([False, True] if goes_on else [False])
    assert len(typer.typed) == 1
