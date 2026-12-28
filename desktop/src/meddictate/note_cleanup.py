"""Optional grammar cleanup of a finished note with a small local language model.

Runs on this PC only (LFM3 1.7B by Liquid AI, through ONNX Runtime). Each sentence is
rewritten on its own and note_guard rejects any rewrite that touches the facts. The
clinician always sees before and after; nothing is typed anywhere automatically.
"""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import hardware
from .lfm_engine import START, LfmModel, ask, turn
from .note_guard import why_unsafe

logger = logging.getLogger(__name__)

REPO_ID = "LiquidAI/LFM3-1.7B-ONNX"
REVISION = "44ce599cf0f10ae75fd573cacc3cf716cad080c4"
DOWNLOAD_SIZE = "1.6 GB"
FILES = {
    "onnx/model_q4.onnx": "20cacb31ad9c25a28ecb0b0a88937f0033b4d0171ba137596a2305b1e66bf00f",
    "onnx/model_q4.onnx_data": "aad5286be89c40c53106bc1ca29d20a2dda57e1806df5244c09da852f77b43e8",
    "tokenizer.json": "41927bd314d17d7d7fadb44e10cd0919f7b71528d7741596d8cbd15c6945ec44",
    "LICENSE": "4d28ca14dedc0b3d0fcc2b3339f0e79931faa33874f3d24f522183a8fc70068c",
}
_JOINER = re.compile(r"(?:and|but|or|so|because|although|while|then)\s+", re.IGNORECASE)
UNCLEAR = re.compile(r"\[unclear: ([^\]]*)\]")
# A sentence ends at . ! ? before a space, but never inside an unclear mark
_SENTENCE = re.compile(r"(?:\[[^\]]*\]|[^.!?\[]|\[|[.!?](?!\s|$))+[.!?]*|[.!?]+")
SPEED_KEY = "grammar"
_SPEED_SAMPLE = ("The patient have a cough since three day.", "She take her inhaler twice daily and she feel better.")
MAX_WORDS = 80
MAX_LIVE_WORDS = 30  # longer sentences would hold up typing for too long

_RULES = (
    "You fix grammar in dictated medical notes. Rewrite the sentence with correct grammar, verb forms, articles and "
    "punctuation.\nRules: keep every fact, number, drug, dose and medical word exactly as written and in the same order. "
    "Do not add information, do not replace words with synonyms, do not guess. Keep short clinical phrases short. Copy "
    "anything in [unclear: ...] exactly. If nothing is wrong, return it unchanged. Reply with the sentence only."
)
_EXAMPLES = [
    ("patient have cough since three day", "The patient has had a cough for three days."),
    ("no fever no chills", "No fever, no chills."),
    ("she was use albuterol inhaler and she feel better when she rest",
     "She was using an albuterol inhaler and she feels better when she rests."),
    ("hold the lasix because potassium are 2.9 and the sodium are 131",
     "Hold the lasix because potassium is 2.9 and the sodium is 131."),
    ("um he he is feel tired", "He is feeling tired."),
    ("he take metformin 500 mg twice daily and [unclear: feel? fill?] fine",
     "He takes metformin 500 mg twice daily and [unclear: feel? fill?] fine."),
    ("Lungs are clear to auscultation bilaterally.", "Lungs are clear to auscultation bilaterally."),
]


def model_folder(models_dir: Path) -> Path:
    return models_dir / f"lfm3-1.7b-{REVISION[:8]}"


def ensure_model(models_dir: Path) -> Path:
    """Return the model folder, downloading and checking it the first time."""
    final = model_folder(models_dir)
    if final.exists():
        return final
    from huggingface_hub import hf_hub_download

    models_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=models_dir, prefix=".lfm-") as tmp:
        ready = Path(tmp) / "ready"
        ready.mkdir()
        for name, expected in FILES.items():
            path = Path(hf_hub_download(REPO_ID, name, revision=REVISION, local_dir=Path(tmp) / "download"))
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Download is damaged or was changed: {name}")
            shutil.move(path, ready / Path(name).name)
        ready.rename(final)
    return final


@dataclass
class Sentence:
    before: str
    after: str
    rejected: str | None = None  # why the model's rewrite was not used


def split_note(note: str) -> list[list[str]]:
    """Lines of the note, each as a list of sentences."""
    return [[s.strip() for s in _SENTENCE.findall(line) if s.strip()] for line in note.strip().splitlines()]


class NoteCleaner:
    @classmethod
    def load(cls, folder: Path, wanted: str = "auto") -> NoteCleaner:
        """Load on the processor or the graphics card, whichever is faster on this PC."""
        def run(cleaner: NoteCleaner) -> list[str]:
            return [cleaner.clean_text(text) for text in _SPEED_SAMPLE]

        return hardware.fastest(SPEED_KEY, wanted, lambda on_gpu: cls(folder, on_gpu=on_gpu), run)[0]

    @property
    def on_gpu(self) -> bool:
        return self._model.on_gpu

    def __init__(self, folder: Path, threads: int = 6, on_gpu: bool = False) -> None:
        self._model = LfmModel(folder, threads, on_gpu)
        # Do not add medical word lists here: with one, the model began adding its own
        # diagnoses. note_guard already keeps every medical word exactly as dictated.
        examples = "".join(ask(before) + after + "<|im_end|>\n" for before, after in _EXAMPLES)
        self._model.set_prompt(START + turn("system", _RULES) + examples)

    def _rewrite(self, sentence: str) -> str:
        # Dictated text must not be able to pose as model control tags
        sentence = sentence.replace("<|", "< |")
        return self._model.reply(sentence, limit=len(self._model.tokens(sentence)) + 40)

    def clean_sentence(self, before: str) -> Sentence:
        if len(before.split()) < 3:
            return Sentence(before, before)  # headings such as "Assessment." have no grammar to fix
        if len(before.split()) > MAX_WORDS:
            return Sentence(before, before, "the sentence is too long to clean safely")
        after = self._rewrite(before)
        if "\n" in after:
            return Sentence(before, before, "the result was not a single sentence")
        reason = why_unsafe(before, after)
        return Sentence(before, before, reason) if reason else Sentence(before, after)

    def clean(self, note: str, progress: Callable[[int, int], None] | None = None) -> list[list[Sentence]]:
        lines = split_note(note)
        total, done = sum(map(len, lines)), 0
        cleaned = []
        for line in lines:
            row = []
            for sentence in line:
                row.append(self.clean_sentence(sentence))
                done += 1
                if progress:
                    progress(done, total)
            cleaned.append(row)
        return cleaned

    def clean_text(self, text: str) -> str:
        """Fix dictated text without review, keeping its line breaks and how it starts and ends."""
        pieces = re.split(r"(\n+)", text)
        for index in range(0, len(pieces), 2):
            sentences = [s.strip() for s in _SENTENCE.findall(pieces[index]) if s.strip()]
            pieces[index] = " ".join(self._fix_live(s) for s in sentences)
        return "".join(pieces)

    def _fix_live(self, before: str) -> str:
        before = self.best_guess_first(before)
        if not 3 <= len(before.split()) <= MAX_LIVE_WORDS:
            return before
        # The model overlooks mistakes in a phrase that opens mid-sentence ("but she have")
        joiner = _JOINER.match(before)
        rest = before[joiner.end() :] if joiner else ""
        if len(rest.split()) >= 3:
            fixed = self.clean_sentence(rest[0].upper() + rest[1:]).after
            if rest[0].islower() and fixed[1:2].islower():
                fixed = fixed[0].lower() + fixed[1:]
            after = before[: joiner.end()] + (fixed or rest)
        else:
            after = self.clean_sentence(before).after
        # A pause is not always the end of a sentence, so the clinician still decides that
        if before[-1] not in ".!?":
            after = after.rstrip(".")
        if before[0].islower() and after[:1].isupper() and after[1:2].islower():
            after = after[0].lower() + after[1:]
        return after or before

    def best_guess_first(self, sentence: str) -> str:
        """Put the option that fits the sentence best first in each unclear mark.

        The mark itself stays: in tests on muffled speech, half the time the word that was
        really said was not among the options, so a silent choice would hide a wrong word.
        """
        for match in list(UNCLEAR.finditer(sentence)):
            options = self.rank_options(sentence, match[0])
            if len(options) > 1:
                sentence = sentence.replace(match[0], "[unclear: " + " ".join(f"{o}?" for o in options) + "]", 1)
        return sentence

    def rank_options(self, sentence: str, mark: str) -> list[str]:
        """The heard options of one unclear mark, best fit for the sentence first."""
        return [option for _, option in self.score_options(sentence, mark)]

    def score_options(self, sentence: str, mark: str) -> list[tuple[float, str]]:
        options = parse_options(mark)
        if len(options) < 2:
            return [(0.0, option) for option in options]
        texts = [UNCLEAR.sub(lambda m: parse_options(m[0])[0], sentence.replace(mark, option, 1)) for option in options]
        fits = [self._model.likelihood("A line from a medical note: " + text) for text in texts]
        return sorted(zip(fits, options), key=lambda pair: -pair[0])


def parse_options(mark: str) -> list[str]:
    """'[unclear: a? b c?]' -> ['a', 'b c']"""
    match = UNCLEAR.fullmatch(mark)
    return [o.strip() for o in match[1].split("?") if o.strip()] if match else []
