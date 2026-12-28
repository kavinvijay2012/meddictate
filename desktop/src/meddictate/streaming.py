"""Real-time continuous speech chunker for hands-free live dictation.

Doctors tap ONE button to start dictating and keep speaking naturally.
This chunker watches the continuous 16 kHz PCM16 audio stream and emits phrases
for transcription. Each phrase is transcribed on its own, so a cut inside a word
garbles both halves. So it cuts only on a natural pause (longer than the brief
closure inside sounds such as "p", "t" and "k"). If the speaker never pauses, it
cuts at the quietest recent moment and carries the audio after it into the next
phrase.

Audio is never duplicated between phrases, and speech is never dropped at a cut.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class ChunkerConfig:
    sample_rate: int = 16000
    frame_sec: float = 0.02
    speech_rms_threshold: float = 0.012
    # Pause that ends a phrase: shorter once there is enough speech for good context
    silence_commit_sec: float = 0.22
    short_utterance_silence_sec: float = 0.30
    # Blips with less speech than min_speech_sec wait for a longer pause; anything
    # under noise_blip_sec is treated as a click and discarded
    min_speech_sec: float = 0.22
    blip_silence_sec: float = 0.60
    noise_blip_sec: float = 0.06
    # With no pause by max_utterance_sec, cut at the quietest point in the last
    # cut_search_sec, judged over a cut_window_sec average
    max_utterance_sec: float = 5.00
    cut_search_sec: float = 2.00
    cut_window_sec: float = 0.10
    preroll_sec: float = 0.14
    # After voice setup: sound only counts as speech near a moment at least this loud,
    # so quieter voices behind the speaker do not keep a phrase going (0 = off)
    voice_gate: float = 0.0
    voice_near_sec: float = 0.30


class ContinuousSpeechChunker:
    """Segments a continuous PCM16 stream into transcribable phrases."""

    def __init__(self, config: ChunkerConfig | None = None) -> None:
        self.cfg = config or ChunkerConfig()
        self._frame_samples = max(1, int(self.cfg.sample_rate * self.cfg.frame_sec))
        self._frame_bytes = self._frame_samples * 2  # 16-bit mono
        self._preroll: deque[tuple[bytes, float]] = deque(maxlen=max(1, self._frames(self.cfg.preroll_sec)))
        self.reset()

    def _frames(self, seconds: float) -> int:
        return round(seconds / self.cfg.frame_sec)

    @property
    def speaking(self) -> bool:
        """True while a phrase is being collected."""
        return self._speech_frames > 0

    def reset(self) -> None:
        self._likely: bytes | None = None
        self._pending = bytearray()  # partial frame left over from the last feed
        self._preroll.clear()
        self._start_phrase([])

    def likely_phrase(self) -> bytes | None:
        """The phrase that will be emitted if the pause that just began goes on.

        A phrase leaves out the end of its pause, so its audio is complete about 0.1 s before
        the pause is long enough to be sure. Transcribing can start then. Each is given once.
        """
        likely, self._likely = self._likely, None
        return likely

    def _start_phrase(self, frames: list[tuple[bytes, float]]) -> None:
        """Begin a phrase from carried-over frames (empty means wait for speech)."""
        self._active = frames
        self._speech_frames = 0
        self._silence_frames = 0
        self._recent: deque[float] = deque(maxlen=max(1, self._frames(self.cfg.voice_near_sec)))
        for _, rms in frames:
            self._count(rms)

    def _count(self, rms: float) -> None:
        self._recent.append(rms)
        near_voice = max(self._recent) >= self.cfg.voice_gate
        if rms >= self.cfg.speech_rms_threshold and near_voice:
            self._speech_frames += 1
            self._silence_frames = 0
        else:
            self._silence_frames += 1

    def feed(self, pcm16_chunk: bytes) -> list[bytes]:
        """Feed a live PCM16 chunk and return 0 or more completed phrases."""
        self._pending.extend(pcm16_chunk)
        ready: list[bytes] = []
        usable = len(self._pending) - len(self._pending) % self._frame_bytes
        for offset in range(0, usable, self._frame_bytes):
            emitted = self._process_frame(bytes(self._pending[offset : offset + self._frame_bytes]))
            if emitted is not None:
                ready.append(emitted)
        del self._pending[:usable]
        return ready

    def flush(self) -> bytes | None:
        """Emit any remaining spoken audio when the user taps Stop."""
        out = None
        if self._speech_frames >= self._frames(self.cfg.noise_blip_sec):
            tail = self._pending[: len(self._pending) - len(self._pending) % 2]
            out = self._join(self._active) + bytes(tail)
        self.reset()
        return out

    @staticmethod
    def _join(frames: list[tuple[bytes, float]]) -> bytes:
        return b"".join(pcm for pcm, _ in frames)

    def _process_frame(self, pcm: bytes) -> bytes | None:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples)))

        if not self._active:
            if rms < max(self.cfg.speech_rms_threshold, self.cfg.voice_gate):
                self._preroll.append((pcm, rms))
                return None
            self._active = list(self._preroll)
            self._preroll.clear()

        self._active.append((pcm, rms))
        self._count(rms)

        cfg = self.cfg
        if self._speech_frames < self._frames(cfg.min_speech_sec):
            # A very short word ("no") or a click: wait longer, then decide
            if self._silence_frames < self._frames(cfg.blip_silence_sec):
                return None
            keep = self._speech_frames >= self._frames(cfg.noise_blip_sec)
            phrase = self._commit_at_pause()
            return phrase if keep else None

        if self._speech_frames >= self._frames(1.0):
            needed = cfg.silence_commit_sec
        else:
            needed = cfg.short_utterance_silence_sec

        if self._silence_frames >= self._frames(needed):
            self._likely = None
            return self._commit_at_pause()
        if self._silence_frames == self._frames(needed) - self._left_out(self._frames(needed)):
            self._likely = self._join(self._active)
        elif self._silence_frames == 0:
            self._likely = None
        if len(self._active) >= self._frames(cfg.max_utterance_sec):
            return self._commit_at_quietest()
        return None

    def _left_out(self, silence_frames: int) -> int:
        """How much of a pause goes to the next phrase."""
        return min(silence_frames // 2, self._preroll.maxlen or 0)

    def _commit_at_pause(self) -> bytes:
        """Emit the phrase, keeping the end of the pause as pre-roll for the next one."""
        keep = self._left_out(self._silence_frames)
        cut = len(self._active) - keep
        phrase = self._join(self._active[:cut])
        self._preroll.clear()
        self._preroll.extend(self._active[cut:])
        self._start_phrase([])
        return phrase

    def _commit_at_quietest(self) -> bytes:
        """No pause came: split at the quietest recent moment and carry the rest over."""
        window = max(1, self._frames(self.cfg.cut_window_sec))
        search = min(len(self._active) - 1, max(window, self._frames(self.cfg.cut_search_sec)))
        first = len(self._active) - search
        power = np.array([rms * rms for _, rms in self._active[first:]])
        smoothed = np.convolve(power, np.ones(window) / window, mode="valid")
        cut = first + int(np.argmin(smoothed)) + window // 2
        phrase = self._join(self._active[:cut])
        self._start_phrase(self._active[cut:])
        return phrase
