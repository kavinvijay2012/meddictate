"""Local medical ASR engine built on faster-whisper (CTranslate2).

Runs 100% locally on the clinician's PC with zero cloud audio transmission.
Supports:
- Pre-trained Whisper models (e.g. small.en, medium.en, large-v3-turbo)
- Medical HuggingFace / CTranslate2 models
- Custom doctor-finetuned models exported via training/export_ct2.py
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import COHERE_MODEL_ID, PARAKEET_MODEL_ID, Settings

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    text: str
    duration_sec: float
    inference_ms: float
    language: str = "en"
    doubts: list = field(default_factory=list)  # words the model was unsure about


class LocalMedicalASR:
    """Thread-safe local speech-to-text engine."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model = None
        self._parakeet_model = None
        self._cohere_model = None
        self.vocabulary = None  # lets the Cohere model check medical terms against the audio
        self._lock = threading.Lock()
        self._loaded_model_id: str | None = None
        self._active_device: str = "cpu"
        self._active_compute_type: str = "int8"

    @property
    def is_loaded(self) -> bool:
        return any(m is not None for m in (self._model, self._parakeet_model, self._cohere_model))

    @property
    def status_info(self) -> dict:
        return {
            "loaded": self.is_loaded,
            "model": self._loaded_model_id or self.settings.model_name_or_path,
            "device": self._active_device,
            "compute_type": self._active_compute_type,
            "specialty": self.settings.specialty,
        }

    def _resolve_device_and_compute(self) -> tuple[str, str]:
        device = self.settings.device
        compute_type = self.settings.compute_type

        if device == "auto":
            try:
                import ctranslate2

                if ctranslate2.get_cuda_device_count() > 0:
                    device = "cuda"
                else:
                    device = "cpu"
            except Exception:
                device = "cpu"

        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"

        return device, compute_type

    def load(self, model_name_or_path: str | None = None) -> None:
        """Load (or reload) the local Parakeet-TDT or Whisper/CTranslate2 model."""
        target = model_name_or_path or self.settings.model_name_or_path
        with self._lock:
            t0 = time.perf_counter()

            local_path = Path(target)
            is_local_parakeet = local_path.is_dir() and any(local_path.glob("*encoder*.onnx"))

            if target == COHERE_MODEL_ID:
                from .cohere_engine import CohereNano, ensure_model

                threads = min(4, max(2, (os.cpu_count() or 4) // 2))
                self._cohere_model = CohereNano(ensure_model(self.settings.models_dir), threads)
                self._model = None
                self._parakeet_model = None
                self._loaded_model_id = target
                self._active_device = "cpu"
                self._active_compute_type = "int4-onnx"
                logger.info("Cohere Transcribe 2 Nano ready in %.0f ms", (time.perf_counter() - t0) * 1000)
                return

            if target == PARAKEET_MODEL_ID or is_local_parakeet:
                import onnx_asr
                import onnxruntime as ort

                # Pin ONNX Runtime to physical-core sweet spot (~4 threads) to avoid
                # Windows hyperthread contention (~40% faster on 8-12+ thread CPUs).
                sess_opts = ort.SessionOptions()
                sess_opts.intra_op_num_threads = min(4, max(2, (os.cpu_count() or 4) // 2))
                sess_opts.inter_op_num_threads = 1
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

                if is_local_parakeet:
                    logger.info("Loading custom doctor-trained Parakeet ONNX from '%s'...", local_path)
                    self._parakeet_model = onnx_asr.load_model(
                        "nemo-parakeet-tdt-0.6b-v2",
                        path=str(local_path),
                        quantization="int8",
                        sess_options=sess_opts,
                    )
                else:
                    logger.info("Loading local NVIDIA Parakeet-TDT-0.6B-v2 (int8 ONNX) on CPU...")
                    self._parakeet_model = onnx_asr.load_model(
                        "nemo-parakeet-tdt-0.6b-v2",
                        quantization="int8",
                        sess_options=sess_opts,
                    )

                self._model = None
                self._cohere_model = None
                self._loaded_model_id = target
                self._active_device = "cpu"
                self._active_compute_type = "int8-onnx"
                elapsed = (time.perf_counter() - t0) * 1000
                logger.info("Parakeet-TDT-0.6B-v2 ready in %.0f ms", elapsed)
                return

            from faster_whisper import WhisperModel

            self._parakeet_model = None
            self._cohere_model = None
            device, compute_type = self._resolve_device_and_compute()
            logger.info(
                "Loading local ASR model '%s' on %s (%s)...",
                target,
                device,
                compute_type,
            )

            # Allow loading a local fine-tuned model folder directly
            model_arg = str(local_path) if local_path.exists() else target

            self._model = WhisperModel(
                model_arg,
                device=device,
                compute_type=compute_type,
                cpu_threads=min(8, os.cpu_count() or 4) if device == "cpu" else 0,
            )
            self._loaded_model_id = target
            self._active_device = device
            self._active_compute_type = compute_type
            elapsed = (time.perf_counter() - t0) * 1000
            logger.info("Model '%s' ready in %.0f ms", target, elapsed)

    def transcribe_pcm16(
        self,
        pcm16_bytes: bytes,
        sample_rate: int = 16000,
        context_tail: str = "",
    ) -> TranscriptionResult:
        """Transcribe raw 16-bit signed little-endian mono PCM audio."""
        if not pcm16_bytes:
            return TranscriptionResult(text="", duration_sec=0.0, inference_ms=0.0)

        audio = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        duration_sec = len(audio) / float(sample_rate)

        # Skip near-silent utterances to avoid Whisper hallucinations
        rms = float(np.sqrt(np.mean(audio * audio))) if len(audio) else 0.0
        if duration_sec < 0.15 or rms < 0.003:
            return TranscriptionResult(text="", duration_sec=duration_sec, inference_ms=0.0)

        if not self.is_loaded:
            self.load()

        t0 = time.perf_counter()
        if self._cohere_model is not None:
            if sample_rate != 16000:
                raise ValueError("Cohere Transcribe needs 16 kHz audio")
            with self._lock:
                text, doubts = self._cohere_model.recognize_with_doubts(audio, self.vocabulary)
            return TranscriptionResult(
                text=text,
                duration_sec=duration_sec,
                inference_ms=(time.perf_counter() - t0) * 1000.0,
                doubts=doubts,
            )

        if self._parakeet_model is not None:
            with self._lock:
                raw_out = self._parakeet_model.recognize(audio, sample_rate=sample_rate)
            text = (raw_out if isinstance(raw_out, str) else " ".join(raw_out)).strip()
            inference_ms = (time.perf_counter() - t0) * 1000.0
            return TranscriptionResult(
                text=text,
                duration_sec=duration_sec,
                inference_ms=inference_ms,
                language="en",
            )

        prompt = self.settings.build_initial_prompt()
        if context_tail:
            prompt = f"{prompt} {context_tail[-220:]}"

        with self._lock:
            segments, info = self._model.transcribe(
                audio,
                language="en",
                beam_size=1,
                best_of=1,
                vad_filter=False,
                without_timestamps=True,
                initial_prompt=prompt,
                condition_on_previous_text=False,
                temperature=0.0,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

        inference_ms = (time.perf_counter() - t0) * 1000.0
        return TranscriptionResult(
            text=text,
            duration_sec=duration_sec,
            inference_ms=inference_ms,
            language=getattr(info, "language", "en") or "en",
        )


import os  # noqa: E402
