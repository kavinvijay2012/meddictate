"""Configuration and clinical vocabulary profiles for MedDictate."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .specialty_vocab import SPECIALTY_PACKS

# Curated clinical prompts derived from specialty_vocab.py
SPECIALTY_PROMPTS: dict[str, str] = {
    name: pack.prompt for name, pack in SPECIALTY_PACKS.items()
}

# Pre-configured local models:
# - "parakeet-v2"    : NVIDIA Parakeet-TDT-0.6B-v2 (int8 ONNX) — ~120 ms on CPU + Whisper-Large accuracy!
# - "base.en"        : Balanced Whisper on PC CPU (~435 ms/phrase)
# - "tiny.en"        : Fast Whisper on PC CPU (~275 ms/phrase)
# - "distil-small.en": Distilled Whisper Small on PC CPU
# - "small.en"       : Stronger clinical accuracy
# - "medium.en"      : High accuracy (best with NVIDIA GPU)
# - "large-v3-turbo" : Best overall accuracy on GPU
# - "sherpa-instant" : Sherpa-ONNX Zipformer streaming transducer
# - "phone-ai"       : AI runs on iPhone Apple Neural Engine (WhisperKit)
# Or pass a local CTranslate2 folder exported from training/export_ct2.py.
PARAKEET_MODEL_ID = "parakeet-v2"
PHONE_AI_MODEL_ID = "phone-ai"
SHERPA_MODEL_ID = "sherpa-instant"
AVAILABLE_MODELS: list[str] = [
    PARAKEET_MODEL_ID,
    "base.en",
    "tiny.en",
    "distil-small.en",
    "small.en",
    "medium.en",
    "large-v3-turbo",
    SHERPA_MODEL_ID,
    PHONE_AI_MODEL_ID,
]
DEFAULT_MODEL = os.environ.get("MEDDICTATE_MODEL", PARAKEET_MODEL_ID)


@dataclass
class Settings:
    host: str = "0.0.0.0"
    port: int = 8765
    model_name_or_path: str = DEFAULT_MODEL
    device: str = "auto"  # "auto", "cuda", "cpu"
    compute_type: str = "auto"  # "auto", "float16", "int8", "int8_float16"
    specialty: str = "general"
    custom_vocabulary: list[str] = field(default_factory=list)
    sample_rate: int = 16000
    # Typing mode: "sendinput" (character-by-character Unicode) or "clipboard" (fast paste)
    typing_mode: str = "sendinput"
    auto_type_enabled: bool = True
    # Auto-disconnect paired phone after this many seconds of inactivity (0 = disabled)
    idle_timeout_sec: int = 900
    # Optional path to a custom doctor-finetuned CTranslate2 model folder
    models_dir: Path = field(default_factory=lambda: Path.home() / ".meddictate" / "models")

    def build_initial_prompt(self) -> str:
        base = SPECIALTY_PROMPTS.get(self.specialty, SPECIALTY_PROMPTS["general"])
        if self.custom_vocabulary:
            vocab = ", ".join(self.custom_vocabulary)
            return f"{base} Custom clinical terms: {vocab}."
        return base
