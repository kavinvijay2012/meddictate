"""Cohere Transcribe 2 Nano (450M, Apache-2.0) with ONNX Runtime.

The model is downloaded once from a pinned Hugging Face revision (~285 MB), checked
against its published SHA-256 sums and unpacked into ~/.meddictate/models. After that
it runs fully offline. Audio never leaves the PC.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import hardware
from .audio_match import find_terms
from .medical_vocab import MedicalVocabCorrector
from .sound_match import is_ordinary

logger = logging.getLogger(__name__)

REPO_ID = "whisperian/cohere-transcribe-2.0-nano-onnx"
REVISION = "0f160e8363f4febc59b4d8524a12239995f25b5f"
SAMPLE_RATE = 16000
# Very short bursts of noise make the model invent words such as "Thank you";
# padding them with silence prevents that and does not affect real short words
MIN_SAMPLES = SAMPLE_RATE

# Below these confidences a word is marked unclear. Names of drugs and conditions are
# held to a higher standard. On muffled test clips this catches roughly half the errors.
DOUBT_ORDINARY = 0.45
DOUBT_OTHER = 0.60
MAX_DOUBTS = 4  # per phrase


@dataclass
class Doubt:
    position: int  # which word of the text, counting from 0
    heard: str
    options: list[str] = field(default_factory=list)
    confidence: float = 0.0
    length: int = 1  # how many words were heard


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _unpack(source: Path, target: Path, entry: dict, block_bytes: int) -> None:
    """Restore one file. Packed weights are gzipped with the bytes of each float grouped."""
    if _sha256(source) != entry["asset_sha256"]:
        raise ValueError(f"Download is damaged: {source.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if entry["encoding"] == "raw":
        shutil.copyfile(source, target)
    elif entry["encoding"] == "byte-shuffle-gzip-v1":
        with gzip.open(source, "rb") as packed, target.open("wb") as out:
            while block := packed.read(block_bytes):
                aligned = len(block) // 4 * 4
                out.write(np.frombuffer(block[:aligned], dtype=np.uint8).reshape(4, -1).T.tobytes())
                out.write(block[aligned:])
    else:
        raise ValueError(f"Unsupported model file encoding: {entry['encoding']}")
    if _sha256(target) != entry["sha256"]:
        raise ValueError(f"Unpacked file is damaged: {target.name}")


def ensure_model(models_dir: Path) -> Path:
    """Return the unpacked model folder, downloading it the first time."""
    final = models_dir / f"cohere-nano-{REVISION[:8]}"
    if final.exists():
        return final

    from huggingface_hub import hf_hub_download

    logger.info("Downloading Cohere Transcribe 2 Nano (about 285 MB, first time only)...")
    models_dir.mkdir(parents=True, exist_ok=True)
    # Build in a temporary folder so an interrupted download never looks complete
    with tempfile.TemporaryDirectory(dir=models_dir, prefix=".cohere-") as tmp:
        packed, ready = Path(tmp) / "packed", Path(tmp) / "ready"

        def fetch(name: str) -> Path:
            return Path(hf_hub_download(REPO_ID, name, revision=REVISION, local_dir=packed))

        ready.mkdir()
        config_path = fetch("config.json")
        bundle = json.loads(config_path.read_text(encoding="utf-8"))["onnx_bundle"]
        for name, entry in bundle["files"].items():
            target = (ready / name).resolve()
            if not target.is_relative_to(ready.resolve()):
                raise ValueError(f"Unsafe path in model: {name}")
            _unpack(fetch(entry["asset"]), target, entry, bundle["storage_block_bytes"])
        for name in ("LICENSE", "NOTICE.md"):
            shutil.copyfile(fetch(name), ready / name)
        shutil.copyfile(config_path, ready / "config.json")
        ready.rename(final)
    return final


def _plain(name: str) -> str:
    return name.removeprefix("input.").removeprefix("output.")


def _run(session, values: dict) -> dict:
    outputs = session.run(None, {i.name: values[_plain(i.name)] for i in session.get_inputs()})
    return {_plain(o.name): value for o, value in zip(session.get_outputs(), outputs)}


class CohereNano:
    def __init__(self, folder: Path, threads: int, on_gpu: bool = False) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))["onnx_bundle"]
        self._prompt = self.cfg["prompts"]["en"]["verbatim"]

        def load(part: str, on_gpu: bool = False):
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            path = str(folder / part / "model.onnx")
            if on_gpu:
                hardware.use_gpu(options)
                return ort.InferenceSession(path, options)
            return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])

        # Only the encoder gains from a graphics card. The decoder makes many tiny steps, and
        # moving its memory back and forth made whole phrases slower (384 ms instead of 260 ms).
        self._encoder, self._cache_init, self._decoder = load("encoder", on_gpu), load("cache_init"), load("decoder")
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))

        tables = np.fromfile(folder / "frontend.f32", dtype="<f4")
        fft, width = self.cfg["fft_size"], self.cfg["window_size"]
        self._window = np.zeros(fft, np.float32)
        start = (fft - width) // 2
        self._window[start : start + width] = tables[:width]
        self._mel = tables[width:].reshape(self.cfg["feature_bins"], -1)

    def _features(self, audio: np.ndarray) -> dict:
        """Normalised log-mel features, matching the original model's preprocessing."""
        hop, fft = self.cfg["hop_size"], self.cfg["fft_size"]
        valid = len(audio) // hop
        noise = np.random.default_rng(len(audio)).standard_normal(len(audio), dtype=np.float32)
        audio = audio + self.cfg["dither"] * noise
        audio = np.concatenate([audio[:1], audio[1:] - self.cfg["preemphasis"] * audio[:-1]])
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(audio, fft // 2), fft)[::hop]
        power = np.abs(np.fft.rfft(frames * self._window, axis=1)) ** 2
        logmel = np.log(power @ self._mel.T + 2**-24)
        mask = np.arange(len(logmel)) < valid
        spoken = logmel[mask]
        logmel = (logmel - spoken.mean(axis=0)) / (spoken.std(axis=0, ddof=1) + 1e-5) * mask[:, None]
        return {"input_features": logmel[None].astype(np.float32), "attention_mask": mask[None]}

    def speed_sample(self) -> list[np.ndarray]:
        """Typical work for the speed test: listen to phrases of 2, 3.5 and 5 seconds."""
        sounds = [hardware.sample_sound(seconds) for seconds in (2, 3.5, 5)]
        return [_run(self._encoder, self._features(sound))["last_hidden_state"] for sound in sounds]

    @staticmethod
    def same_result(a: list[np.ndarray], b: list[np.ndarray]) -> bool:
        """Nearly equal: small rounding differences are normal, a faulty driver is not."""
        return all(
            x.shape == y.shape and float((x * y).sum()) > 0.999 * float(np.linalg.norm(x) * np.linalg.norm(y))
            for x, y in zip(a, b)
        )

    def recognize(self, audio: np.ndarray) -> str:
        """Transcribe 16 kHz mono float audio. Long audio is handled in pieces."""
        return self.recognize_with_doubts(audio)[0]

    def recognize_with_doubts(
        self, audio: np.ndarray, vocabulary: MedicalVocabCorrector | None = None
    ) -> tuple[str, list[Doubt]]:
        """Transcribe, and list the words the model was unsure about.

        With a vocabulary, misheard medical terms are also checked against the audio.
        """
        audio = np.asarray(audio, dtype=np.float32)
        limit = self.cfg["max_chunk_samples"]
        texts: list[str] = []
        doubts: list[Doubt] = []
        for i in range(0, len(audio), limit):
            text, found = self._recognize_piece(audio[i : i + limit], vocabulary)
            if text:
                offset = len(" ".join(texts).split())
                doubts += [Doubt(d.position + offset, d.heard, d.options, d.confidence, d.length) for d in found]
                texts.append(text)
        return " ".join(texts), doubts

    def _step(self, values: dict, tokens: list[int], position: int) -> np.ndarray:
        """Feed tokens to the decoder, update its memory and return next-token probabilities."""
        values["input_ids"] = np.array([tokens], np.int64)
        values["position_ids"] = np.arange(position, position + len(tokens), dtype=np.int64)[None]
        outputs = _run(self._decoder, values)
        for name, value in outputs.items():
            if name.startswith("present."):
                values["past_key_values." + name.removeprefix("present.")] = value
        logits = outputs["logits"][0, -1].astype(np.float64)
        weights = np.exp(logits - logits.max())
        return weights / weights.sum()

    def _forget(self, values: dict) -> dict:
        """The same audio with an empty decoder memory."""
        fresh = dict(values)
        for item in self._decoder.get_inputs():
            if item.name.startswith("past_key_values."):
                fresh[item.name] = np.empty((1, int(item.shape[1]), 0, int(item.shape[3])), np.float32)
        return fresh

    def _recognize_piece(
        self, audio: np.ndarray, vocabulary: MedicalVocabCorrector | None
    ) -> tuple[str, list[Doubt]]:
        if len(audio) < MIN_SAMPLES:
            audio = np.pad(audio, (0, MIN_SAMPLES - len(audio)))
        encoded = _run(self._encoder, self._features(audio))
        mask = encoded["attention_mask"]
        values = _run(
            self._cache_init,
            {"encoder_outputs.last_hidden_state": encoded["last_hidden_state"], "encoder_outputs.attention_mask": mask},
        )
        values["cross_bias"] = np.where(mask[:, None, None, :], np.float32(0), np.float32(-1e4))
        memory = self._forget(values)

        written: list[int] = []
        chances: list[np.ndarray] = []
        tokens, position = self._prompt, 0
        # Nobody speaks 12 tokens a second; the cap stops a runaway repeat
        budget = min(self.cfg["max_length"] - len(tokens), int(len(audio) / SAMPLE_RATE * 12) + 12)
        for _ in range(budget):
            chance = self._step(memory, tokens, position)
            token = int(chance.argmax())
            if token == self.cfg["eos_token_id"]:
                break
            written.append(token)
            chances.append(chance)
            position += len(tokens)
            tokens = [token]
        text, doubts = self._decode(written), self._find_doubts(values, written, chances)
        return self._check_terms(values, text, doubts, vocabulary) if vocabulary and text else (text, doubts)

    def _check_terms(
        self, values: dict, text: str, doubts: list[Doubt], vocabulary: MedicalVocabCorrector
    ) -> tuple[str, list[Doubt]]:
        """Fix or question medical terms the sound matcher could not settle from the text."""
        words = vocabulary.correct(text).split()
        unsure = {d.heard.lower() for d in doubts if not (d.confidence >= DOUBT_ORDINARY and vocabulary.is_medical(d.heard))}
        findings = find_terms(words, unsure, vocabulary, lambda *parts: self._score(values, *parts))
        if not findings:
            return text, doubts
        result: list[str] = []
        questions: list[Doubt] = []
        at = 0
        for finding in findings:
            result += words[at : finding.start]
            heard = " ".join(words[finding.start : finding.end])
            if finding.certain:
                result.append(finding.term + heard[len(heard.rstrip(".,;:?!")) :])
            else:
                length = finding.end - finding.start
                questions.append(Doubt(len(result), heard.rstrip(".,;:?!"), [finding.term], length=length))
                result += words[finding.start : finding.end]
            at = finding.end
        result += words[at:]
        # Keep the other doubts, at their new places
        taken = {i for q in questions for i in range(q.position, q.position + q.length)}
        for doubt in doubts:
            places = [i for i, w in enumerate(result) if w.strip(".,;:?!") == doubt.heard and i not in taken]
            if places:
                doubt.position = min(places, key=lambda i: abs(i - doubt.position))
                taken.add(doubt.position)
                questions.append(doubt)
        return " ".join(result), sorted(questions, key=lambda q: q.position)

    def _encode(self, words: list[str]) -> list[int]:
        return self._tokenizer.encode(" ".join(words), add_special_tokens=False).ids if words else []

    def _score(self, values: dict, before: list[str], options: list[str], after: list[str]) -> list[float]:
        """How well each option fits the audio at this place, including the next few tokens."""
        prefix = self._encode(before)
        start = [*self._prompt, *prefix]
        memory = self._forget(values)
        states = {(): (memory, self._step(memory, start, 0))}
        totals = []
        for option in options:
            full = self._encode([*before, option, *after])
            stop = len(self._encode([*before, option])) + 3
            tokens = full[len(prefix) : stop] + ([self.cfg["eos_token_id"]] if stop >= len(full) else [])
            total, path = 0.0, ()
            for number, token in enumerate(tokens):
                state, chance = states[path]
                total += float(np.log(max(chance[token], 1e-12)))
                if number == len(tokens) - 1:
                    break
                path = (*path, token)
                if path not in states:  # options often share their first pieces
                    copy = dict(state)
                    states[path] = (copy, self._step(copy, [token], len(start) + number))
            totals.append(total)
        return totals

    def _decode(self, tokens: list[int]) -> str:
        return self._tokenizer.decode(tokens, skip_special_tokens=True).strip()

    def _starts_word(self, token: int) -> bool:
        return (self._tokenizer.id_to_token(token) or "").startswith("\u2581")

    def _find_doubts(self, values: dict, written: list[int], chances: list[np.ndarray]) -> list[Doubt]:
        starts = [i for i, token in enumerate(written) if i == 0 or self._starts_word(token)]
        doubts = []
        for number, (start, end) in enumerate(zip(starts, [*starts[1:], len(written)])):
            heard = self._decode(written[start:end])
            core = heard.strip(".,;:?!")
            # Punctuation is often uncertain and does not matter here
            inside = [i for i in range(start, end) if any(c.isalnum() for c in self._decode([written[i]]))]
            if not core or not inside:
                continue
            weakest = min(inside, key=lambda i: chances[i].max())
            limit = DOUBT_ORDINARY if core.isalpha() and is_ordinary(core.lower()) else DOUBT_OTHER
            if chances[weakest].max() >= limit or len(doubts) == MAX_DOUBTS:
                continue
            options = self._other_hearings(values, written, start, weakest, chances[weakest])
            doubts.append(Doubt(number, core, [o for o in options if o.lower() != core.lower()][:2],
                                float(chances[weakest].max())))
        return doubts

    def _other_hearings(self, values: dict, written: list[int], start: int, at: int, chance: np.ndarray) -> list[str]:
        """What else the same sound could be: retry the word from its next most likely pieces."""
        options: list[str] = []
        for token in np.argsort(chance)[::-1][1:4]:
            if chance[token] < 0.05 or int(token) == self.cfg["eos_token_id"]:
                continue
            memory = self._forget(values)
            word = [*written[start:at], int(token)]
            tokens, position = [*self._prompt, *written[:at], int(token)], 0
            for _ in range(8):
                following = int(self._step(memory, tokens, position).argmax())
                if following == self.cfg["eos_token_id"] or self._starts_word(following):
                    break
                word.append(following)
                position += len(tokens)
                tokens = [following]
            option = self._decode(word).strip(".,;:?!")
            if option and option not in options:
                options.append(option)
        return options
