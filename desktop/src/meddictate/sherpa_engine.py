"""Instant word-by-word local streaming ASR engine using Sherpa-ONNX (Zipformer Transducer).

Unlike chunk-based Whisper, a streaming transducer decodes audio frame-by-frame
every ~40 ms on CPU and emits each word as soon as it is spoken (~20-50 ms latency).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

SHERPA_REPO_ID = "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26"
SHERPA_FILES = {
    "encoder": "encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
    "decoder": "decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
    "joiner": "joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
    "tokens": "tokens.txt",
}

# Medical acronyms & terms to keep properly cased during live word-by-word streaming
PRESERVE_CASE: dict[str, str] = {
    "i": "I",
    "i'm": "I'm",
    "i've": "I've",
    "bp": "BP",
    "hr": "HR",
    "rr": "RR",
    "spo2": "SpO2",
    "hba1c": "HbA1c",
    "egfr": "eGFR",
    "cbc": "CBC",
    "bmp": "BMP",
    "cmp": "CMP",
    "tsh": "TSH",
    "bnp": "BNP",
    "bid": "BID",
    "tid": "TID",
    "qid": "QID",
    "prn": "PRN",
    "po": "PO",
    "iv": "IV",
    "ct": "CT",
    "mri": "MRI",
    "ekg": "EKG",
    "ecg": "ECG",
    "hpi": "HPI",
    "pmh": "PMH",
    "ros": "ROS",
    "mg": "mg",
    "mcg": "mcg",
    "ml": "mL",
    "meq": "mEq",
    "ed": "ED",
    "icu": "ICU",
    "lvef": "LVEF",
    "afib": "AFib",
    "copd": "COPD",
    "chf": "CHF",
    "cad": "CAD",
    "htn": "HTN",
    "dm": "DM",
}

SPOKEN_WORD_PUNCT: dict[str, str] = {
    "period": ".",
    "comma": ",",
    "colon": ":",
    "semicolon": ";",
}


@dataclass
class StreamDelta:
    text: str
    is_endpoint: bool
    inference_ms: float


def _format_live_word(word: str, capitalize: bool) -> str:
    lower = word.lower()
    if lower in SPOKEN_WORD_PUNCT:
        return SPOKEN_WORD_PUNCT[lower]
    if lower in PRESERVE_CASE:
        return PRESERVE_CASE[lower]
    if capitalize and lower:
        return lower[0].upper() + lower[1:]
    return lower


class SherpaStreamSession:
    """Per-connection incremental streaming decoder that emits words live."""

    def __init__(self, recognizer, lock: threading.Lock) -> None:
        self._recognizer = recognizer
        self._lock = lock
        self._stream = recognizer.create_stream()
        self._emitted_words: int = 0
        self._at_sentence_start: bool = True

    def reset(self) -> None:
        with self._lock:
            self._recognizer.reset(self._stream)
        self._emitted_words = 0
        self._at_sentence_start = True

    def feed_pcm16(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> list[StreamDelta]:
        if not pcm16_bytes:
            return []

        samples = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        deltas: list[StreamDelta] = []

        t0 = time.perf_counter()
        with self._lock:
            self._stream.accept_waveform(sample_rate, samples)
            while self._recognizer.is_ready(self._stream):
                self._recognizer.decode_stream(self._stream)
            raw_text = self._recognizer.get_result(self._stream).strip()
            is_ep = self._recognizer.is_endpoint(self._stream)
            if is_ep:
                self._recognizer.reset(self._stream)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        words = raw_text.split() if raw_text else []

        if is_ep:
            # Flush all remaining words at sentence end
            remaining = words[self._emitted_words :]
            formatted = self._format_words(remaining)
            if formatted:
                if formatted[-1] not in ".!?,;:":
                    formatted = f"{formatted}."
                deltas.append(StreamDelta(text=formatted, is_endpoint=True, inference_ms=elapsed_ms))
            self._emitted_words = 0
            self._at_sentence_start = True
        else:
            # Emit every completed word (all words except the still-in-progress last word)
            stable_count = max(0, len(words) - 1)
            if stable_count > self._emitted_words:
                new_words = words[self._emitted_words : stable_count]
                formatted = self._format_words(new_words)
                self._emitted_words = stable_count
                if formatted:
                    deltas.append(StreamDelta(text=formatted, is_endpoint=False, inference_ms=elapsed_ms))

        return deltas

    def flush(self) -> StreamDelta | None:
        t0 = time.perf_counter()
        with self._lock:
            # Feed 0.4s of trailing silence so the transducer finishes its last word
            tail = np.zeros(int(16000 * 0.4), dtype=np.float32)
            self._stream.accept_waveform(16000, tail)
            while self._recognizer.is_ready(self._stream):
                self._recognizer.decode_stream(self._stream)
            raw_text = self._recognizer.get_result(self._stream).strip()
            self._recognizer.reset(self._stream)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        words = raw_text.split() if raw_text else []
        remaining = words[self._emitted_words :]
        formatted = self._format_words(remaining)
        self._emitted_words = 0
        self._at_sentence_start = True
        if formatted:
            return StreamDelta(text=formatted, is_endpoint=True, inference_ms=elapsed_ms)
        return None

    def _format_words(self, words: list[str]) -> str:
        out: list[str] = []
        for w in words:
            token = _format_live_word(w, capitalize=self._at_sentence_start)
            if token in {".", ",", ":", ";"}:
                if out:
                    out[-1] = out[-1] + token
                else:
                    out.append(token)
                self._at_sentence_start = token == "."
            else:
                out.append(token)
                self._at_sentence_start = False
        return " ".join(out)


class SherpaStreamingEngine:
    """Loads and manages the local Sherpa-ONNX streaming Zipformer transducer."""

    def __init__(self) -> None:
        self._recognizer = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._recognizer is not None

    @property
    def status_info(self) -> dict:
        return {
            "loaded": self.is_loaded,
            "model": "sherpa-instant (Zipformer)",
            "device": "cpu",
            "compute_type": "int8-streaming",
            "specialty": "instant",
        }

    def load(self) -> None:
        if self._recognizer is not None:
            return
        import sherpa_onnx
        from huggingface_hub import hf_hub_download

        t0 = time.perf_counter()
        logger.info("Loading Sherpa-ONNX streaming Zipformer transducer...")
        paths = {
            key: hf_hub_download(repo_id=SHERPA_REPO_ID, filename=fname)
            for key, fname in SHERPA_FILES.items()
        }

        with self._lock:
            self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=paths["tokens"],
                encoder=paths["encoder"],
                decoder=paths["decoder"],
                joiner=paths["joiner"],
                num_threads=min(4, os.cpu_count() or 2),
                sample_rate=16000,
                feature_dim=80,
                enable_endpoint_detection=True,
                rule1_min_trailing_silence=2.0,
                rule2_min_trailing_silence=0.75,
                rule3_min_utterance_length=25.0,
                decoding_method="greedy_search",
                provider="cpu",
            )
        logger.info("Sherpa-ONNX streaming transducer ready in %.0f ms", (time.perf_counter() - t0) * 1000)

    def create_session(self) -> SherpaStreamSession:
        if self._recognizer is None:
            self.load()
        return SherpaStreamSession(self._recognizer, self._lock)
