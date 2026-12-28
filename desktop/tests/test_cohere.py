"""Tests for unpacking and selecting the Cohere model (no download needed)."""

from __future__ import annotations

import gzip
import hashlib

import numpy as np
import pytest

from meddictate import cohere_engine
from meddictate.asr_engine import LocalMedicalASR
from meddictate.config import AVAILABLE_MODELS, DEFAULT_MODEL, Settings


def _packed(tmp_path, data: bytes, block: int = 1024):
    shuffled = b""
    for i in range(0, len(data), block):
        part = data[i : i + block]
        aligned = len(part) // 4 * 4
        shuffled += np.frombuffer(part[:aligned], np.uint8).reshape(-1, 4).T.tobytes() + part[aligned:]
    source = tmp_path / "weights.bsgz"
    source.write_bytes(gzip.compress(shuffled))
    return source, {"encoding": "byte-shuffle-gzip-v1", "sha256": hashlib.sha256(data).hexdigest(),
                    "asset_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}


def test_weights_are_restored_exactly(tmp_path) -> None:
    data = np.random.default_rng(0).bytes(2501)
    source, entry = _packed(tmp_path, data)
    cohere_engine._unpack(source, tmp_path / "out" / "weights", entry, 1024)
    assert (tmp_path / "out" / "weights").read_bytes() == data


def test_damaged_download_is_rejected(tmp_path) -> None:
    source, entry = _packed(tmp_path, b"model weights")
    source.write_bytes(source.read_bytes() + b"x")
    with pytest.raises(ValueError, match="damaged"):
        cohere_engine._unpack(source, tmp_path / "weights", entry, 1024)


def test_cohere_is_selectable_and_used(monkeypatch) -> None:
    class Fake:
        speed_sample = same_result = None

        def __init__(self, folder, threads, on_gpu=False) -> None:
            pass

        def recognize_with_doubts(self, audio, vocabulary=None):
            return "Rule out pheochromocytoma.", []

    monkeypatch.setattr(cohere_engine, "ensure_model", lambda models_dir: models_dir)
    monkeypatch.setattr(cohere_engine, "CohereNano", Fake)
    assert "cohere-nano" in AVAILABLE_MODELS and DEFAULT_MODEL == "cohere-nano"

    asr = LocalMedicalASR(Settings())
    asr.load("cohere-nano")
    assert asr.is_loaded and asr.status_info["model"] == "cohere-nano"
    loud = (np.ones(16000) * 5000).astype(np.int16).tobytes()
    assert asr.transcribe_pcm16(loud).text == "Rule out pheochromocytoma."
