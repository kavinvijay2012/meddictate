"""One-minute voice setup: learn how loud the clinician and the room are.

The clinician stays silent, reads a few phrases, then says one quietly. From that we get a
loudness cutoff for speech and a minimum loudness for a whole phrase, so distant voices are
left out. Phrases that are not a human voice (a door, a cough of static) are left out too.

Only a few loudness numbers are saved, on this PC. The recordings are never written to disk.
"""

from __future__ import annotations

import difflib
import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

RATE = 16000
FRAME = 320  # 20 ms
MAX_CLIP_BYTES = RATE * 2 * 25
QUIET_ROOM = "Stay silent for 5 seconds so I can hear the room."
SAY_QUIETLY = "No chest pain and no shortness of breath today."

PHRASES = {
    "general": [
        "The patient is here today for a follow up visit.",
        "Blood pressure is one twenty eight over seventy eight.",
        "She takes metformin and lisinopril every morning.",
        "He denies fever, chills, nausea, and vomiting.",
        "Lungs are clear and the heart rate is regular.",
        "We will repeat the blood work in three months.",
        "Please call the office if anything gets worse.",
    ],
    "nephrology": [
        "The patient is here today for a kidney follow up.",
        "Her creatinine has been stable since the last visit.",
        "Continue furosemide in the morning and sevelamer with meals.",
        "She has dialysis three times a week.",
        "He denies leg swelling, nausea, and shortness of breath.",
        "The kidney ultrasound shows no blockage.",
        "We will repeat the blood work in three months.",
    ],
    "endocrinology": [
        "The patient is here today for a diabetes follow up.",
        "Her blood sugar has been high in the morning.",
        "Continue Lantus at bedtime and Humalog with meals.",
        "She takes levothyroxine on an empty stomach.",
        "He denies low blood sugar, thirst, and blurred vision.",
        "The thyroid nodule is stable on ultrasound.",
        "We will repeat the blood work in three months.",
    ],
}


TOO_LOUD = "The room is almost as loud as you are. Move closer to the phone or somewhere quieter."


class SetupError(ValueError):
    """The setup could not be used; the message tells the clinician what to try."""


@dataclass
class VoiceProfile:
    room: float  # background loudness
    voice: float  # normal speaking loudness
    speech_cutoff: float  # frames louder than this may be speech
    phrase_gate: float  # a phrase must get at least this loud
    enabled: bool = True

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> VoiceProfile | None:
        try:
            profile = cls(**json.loads(path.read_text(encoding="utf-8")))
            numbers = (profile.room, profile.voice, profile.speech_cutoff, profile.phrase_gate)
            return profile if all(0 <= float(n) < 1 for n in numbers) else None
        except FileNotFoundError:
            return None
        except (OSError, ValueError, TypeError):
            logger.warning("Voice profile could not be read; using the standard settings")
            return None


def setup_steps(specialty: str) -> list[dict]:
    phrases = PHRASES.get(specialty, PHRASES["general"])
    return [
        {"kind": "room", "text": QUIET_ROOM},
        *({"kind": "say", "text": p} for p in phrases),
        {"kind": "quiet", "text": SAY_QUIETLY},
    ]


def loudness(pcm: bytes) -> np.ndarray:
    """Loudness of each 20 ms frame, 0 to 1."""
    samples = np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], "<i2").astype(np.float32) / 32768.0
    frames = samples[: len(samples) // FRAME * FRAME].reshape(-1, FRAME)
    return np.sqrt((frames * frames).mean(axis=1)) if len(frames) else np.zeros(0)


def words_matched(expected: str, heard: str) -> float:
    a, b = (re.findall("[a-z]+", s.lower()) for s in (expected, heard))
    return sum(m.size for m in difflib.SequenceMatcher(None, a, b).get_matching_blocks()) / max(len(a), 1)


def build_profile(room_pcm: bytes, normal: list[bytes], quiet_pcm: bytes) -> VoiceProfile:
    room_frames = loudness(room_pcm)[25:]  # skip the tap on the screen
    if len(room_frames) < 100:
        raise SetupError("The silent part was too short. Please try again.")
    room = float(np.percentile(room_frames, 90))

    def speaking(pcm: bytes) -> np.ndarray:
        frames = loudness(pcm)
        frames = frames[frames > max(room * 1.5, 0.15 * np.percentile(frames, 98))] if len(frames) else frames
        if len(frames) < 25:
            loud_room = room > 0.01
            raise SetupError(TOO_LOUD if loud_room else "I could not hear you well enough. Hold the phone closer and try again.")
        return frames

    clips = [speaking(pcm) for pcm in normal]
    soft = speaking(quiet_pcm)
    voice = float(np.median([np.percentile(c, 90) for c in clips]))
    if voice < room * 3:
        raise SetupError(TOO_LOUD)
    softest = float(min(np.percentile(np.concatenate(clips), 15), np.percentile(soft, 25)))
    cutoff = float(np.clip(np.sqrt(room * softest), room * 1.4, max(softest * 0.8, room * 1.4)))
    # Leave room below the quiet phrase, and never demand near-normal loudness
    gate = float(np.clip(np.percentile(soft, 90) * 0.7, voice * 0.18, voice * 0.5))
    return VoiceProfile(room, voice, max(cutoff, 0.002), max(gate, cutoff))


class BackgroundFilter:
    """Decides whether a finished phrase was the clinician or something in the room."""

    def __init__(self, profile: VoiceProfile) -> None:
        self.profile = profile
        try:
            from faster_whisper.vad import get_vad_model

            self._vad = get_vad_model()
        except Exception:
            logger.exception("Voice detector unavailable; filtering by loudness only")
            self._vad = None

    def why_ignore(self, pcm: bytes) -> str | None:
        frames = loudness(pcm)
        if len(frames) < 3:
            return "too short"
        # The loudest moments count, so a short word inside a long pause is kept
        if np.sort(frames)[-min(8, len(frames)) :].mean() < self.profile.phrase_gate:
            return "too far away or too quiet"
        if self._vad is not None:
            samples = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768.0
            samples = samples * min(20.0, 0.1 / max(self.profile.voice, 1e-4))
            samples = np.pad(samples, (512 * 4, 512 * 4 + -len(samples) % 512))
            if int((np.asarray(self._vad(samples)).ravel() > 0.5).sum()) < 3:  # about 0.1 s of voice
                return "not a voice"
        return None
