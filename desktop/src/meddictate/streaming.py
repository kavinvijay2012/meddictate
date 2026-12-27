"""Real-time continuous speech chunker for hands-free live dictation.

Doctors tap ONE button to start dictating and keep speaking naturally.
This chunker watches the continuous 16 kHz PCM16 audio stream, keeps a short
pre-roll buffer so initial syllables are never clipped, and automatically
emits phrase segments on natural pauses (~0.7s) or max phrase length (~6s).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class ChunkerConfig:
    sample_rate: int = 16000
    speech_rms_threshold: float = 0.012
    silence_commit_sec: float = 0.40
    min_speech_sec: float = 0.25
    max_utterance_sec: float = 3.5
    preroll_sec: float = 0.15


class ContinuousSpeechChunker:
    """Segments a continuous PCM16 stream into transcribable phrases."""

    def __init__(self, config: ChunkerConfig | None = None) -> None:
        self.cfg = config or ChunkerConfig()
        self._bytes_per_sec = self.cfg.sample_rate * 2  # 16-bit mono
        self._preroll_max_bytes = int(self.cfg.preroll_sec * self._bytes_per_sec)

        self._preroll: deque[bytes] = deque()
        self._preroll_bytes = 0
        self._active = bytearray()
        self._in_speech = False
        self._speech_sec = 0.0
        self._silence_sec = 0.0

    def reset(self) -> None:
        self._preroll.clear()
        self._preroll_bytes = 0
        self._active.clear()
        self._in_speech = False
        self._speech_sec = 0.0
        self._silence_sec = 0.0

    def feed(self, pcm16_chunk: bytes) -> list[bytes]:
        """Feed a live PCM16 chunk and return 0 or more completed phrases."""
        if not pcm16_chunk:
            return []

        ready: list[bytes] = []
        # Process in ~100 ms sub-slices so pause detection stays snappy even if client sends large chunks
        slice_bytes = int(0.10 * self._bytes_per_sec)
        if slice_bytes % 2 == 1:
            slice_bytes += 1

        for offset in range(0, len(pcm16_chunk), slice_bytes):
            piece = pcm16_chunk[offset : offset + slice_bytes]
            if len(piece) < 2:
                continue
            emitted = self._process_slice(piece)
            if emitted is not None:
                ready.append(emitted)

        return ready

    def flush(self) -> bytes | None:
        """Emit any remaining spoken audio when the user taps Stop."""
        if self._in_speech and self._speech_sec >= self.cfg.min_speech_sec and self._active:
            out = bytes(self._active)
            self.reset()
            return out
        self.reset()
        return None

    def _process_slice(self, piece: bytes) -> bytes | None:
        samples = np.frombuffer(piece, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0
        dur = len(samples) / float(self.cfg.sample_rate)

        is_speech = rms >= self.cfg.speech_rms_threshold

        if not self._in_speech:
            if is_speech:
                self._in_speech = True
                self._speech_sec = dur
                self._silence_sec = 0.0
                for pre in self._preroll:
                    self._active.extend(pre)
                self._preroll.clear()
                self._preroll_bytes = 0
                self._active.extend(piece)
            else:
                self._preroll.append(piece)
                self._preroll_bytes += len(piece)
                while self._preroll_bytes > self._preroll_max_bytes and self._preroll:
                    dropped = self._preroll.popleft()
                    self._preroll_bytes -= len(dropped)
            return None

        # Currently inside an active spoken phrase
        self._active.extend(piece)
        if is_speech:
            self._speech_sec += dur
            self._silence_sec = 0.0
        else:
            self._silence_sec += dur

        total_sec = len(self._active) / float(self._bytes_per_sec)

        # Commit on natural pause or max phrase duration so text flows continuously
        should_commit = (
            self._silence_sec >= self.cfg.silence_commit_sec
            and self._speech_sec >= self.cfg.min_speech_sec
        ) or (total_sec >= self.cfg.max_utterance_sec and self._speech_sec >= self.cfg.min_speech_sec)

        if should_commit:
            out = bytes(self._active)
            self._active.clear()
            self._in_speech = False
            self._speech_sec = 0.0
            self._silence_sec = 0.0
            return out

        return None
