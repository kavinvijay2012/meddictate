"""Run LiquidAI's LFM3 1.7B text model with ONNX Runtime."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from . import hardware

logger = logging.getLogger(__name__)
START = "<|startoftext|>"
# How many words to guess ahead (see LfmModel.reply). Reading 4 or more tokens at once is
# suddenly 5 times slower on some graphics cards, so there it is one real token and 2 guesses.
GUESS_CPU, GUESS_GPU = 5, 2
_STOP = ("<|im_end|>", "</think>")


def turn(role: str, text: str) -> str:
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"


def ask(text: str) -> str:
    """A request with the model's thinking step switched off."""
    return turn("user", text) + "<|im_start|>assistant\n<think></think>"


# Memory that only holds the last few tokens -> where the model has all of them (see _rewind)
_CONV_LAYERS = (0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23)
_HISTORY = {f"past_conv.{i}": f"/model/layers.{i}/conv/Conv_Input/output_0" for i in _CONV_LAYERS}


def _with_outputs(model: bytes, names: list[str]) -> bytes:
    """Make an ONNX model also return these internal values.

    An ONNX file is one protobuf message, and protobuf merges whatever is appended to it.
    """
    def field(number: int, content: bytes) -> bytes:
        size, length = len(content), b""
        while size > 127:
            length += bytes([size & 127 | 128])
            size >>= 7
        return bytes([number << 3 | 2]) + length + bytes([size]) + content

    float_tensor = field(2, field(1, b"\x08\x01"))
    outputs = b"".join(field(12, field(1, name.encode()) + float_tensor) for name in names)
    return model + field(7, outputs)


def _accept(guess: list[int], scores: np.ndarray) -> tuple[list[int], int]:
    """The model's own next tokens up to the first that differs from the guess, and how many were right."""
    chosen = [int(token) for token in scores[-len(guess) - 1 :].argmax(axis=1)]
    right = next((i for i, token in enumerate(guess) if token != chosen[i]), len(guess))
    return chosen[: right + 1], right


def _find(source: list[int], written: list[int], start: int) -> int:
    """The place in the source just after the last written token, or 0 if it is not there.

    Searches forward from the previous place, then anywhere.
    """
    for places in (range(start, len(source)), range(start)):
        for i in places:
            if source[i] == written[-1]:
                return i + 1
    return 0


class LfmModel:
    def __init__(self, folder: Path, threads: int = 6, on_gpu: bool = False) -> None:
        self._folder, self._threads, self.on_gpu = folder, threads, on_gpu
        self._model = _with_outputs((folder / "model_q4.onnx").read_bytes(), list(_HISTORY.values()))
        self._lock = threading.Lock()
        self._session = self._open()
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._outputs = [o.name for o in self._session.get_outputs() if o.name not in _HISTORY.values()]
        self._memory_shapes = {
            i.name: [1, *(d if isinstance(d, int) else 0 for d in i.shape[1:])]
            for i in self._session.get_inputs()
            if i.name.startswith("past_")
        }
        self._stop = {self._tokenizer.token_to_id(t) for t in _STOP}
        self._prompt_tokens: list[int] = []
        self._prompt = self._new_memory()

    def _open(self) -> ort.InferenceSession:
        options = ort.SessionOptions()
        options.intra_op_num_threads = self._threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        # The model is given as bytes, so say where its weights file is
        options.add_session_config_entry("session.model_external_initializers_file_folder_path", str(self._folder))
        if self.on_gpu:
            hardware.use_gpu(options)
        return ort.InferenceSession(self._model, options, providers=None if self.on_gpu else ["CPUExecutionProvider"])

    def _safely(self, work: Callable[[], Any]) -> Any:
        """Do some work; if the graphics card fails, do it again on the processor."""
        with self._lock:
            try:
                return work()
            except Exception:
                if not self.on_gpu:
                    raise
                # For example after sleep or a driver update
                logger.exception("The graphics card stopped working; moving the grammar model to the processor")
                self.on_gpu = False
                self._session = self._open()
                self._read_prompt()  # its memory was on the card
                return work()

    def _run(self, values: dict, names: list[str]) -> dict:
        """Run the model. On a graphics card its memory stays there, which saves copying 17 MB per token."""
        if not self.on_gpu:
            return dict(zip(names, self._session.run(names, values)))
        binding = self._session.io_binding()
        for name, value in values.items():
            if isinstance(value, np.ndarray):
                binding.bind_cpu_input(name, value)
            else:
                binding.bind_ortvalue_input(name, value)
        for name in names:
            binding.bind_output(name, "cpu" if name == "logits" else "webgpu")
        self._session.run_with_iobinding(binding)
        outputs = dict(zip(names, binding.get_outputs()))
        return {**outputs, "logits": outputs["logits"].numpy()}

    def _new_memory(self) -> dict[str, np.ndarray]:
        return {name: np.zeros(shape, np.float32) for name, shape in self._memory_shapes.items()}

    def tokens(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=False).ids

    def _step(
        self, memory: dict, tokens: list[int], position: int, keep: int = 1, history: bool = False
    ) -> tuple[np.ndarray, dict]:
        """Read tokens; return scores for the last `keep` of them and the new memory.

        With history, the memory must go through _rewind before it is used again.
        """
        end = position + len(tokens)
        outputs = self._run(
            {
                **memory,
                "input_ids": np.array([tokens], np.int64),
                "attention_mask": np.ones((1, end), np.int64),
                "position_ids": np.arange(position, end, dtype=np.int64)[None],
                "logits_to_keep": np.array([keep], np.int64),
            },
            self._outputs + (list(_HISTORY.values()) if history else []),
        )
        renamed = {
            name: outputs[name.replace("past_key_values.", "present.").replace("past_conv.", "present_conv.")]
            for name in memory
        }
        if history:
            renamed |= {name: outputs[source] for name, source in _HISTORY.items()}
        return outputs["logits"][0], renamed

    def _rewind(self, memory: dict, drop: int) -> dict:
        """The memory as it was before the last `drop` tokens."""
        result = {}
        for name, value in memory.items():
            value = value if isinstance(value, np.ndarray) else value.numpy()
            end = value.shape[2] - drop
            start = end - self._memory_shapes[name][2] if name in _HISTORY else 0
            result[name] = np.ascontiguousarray(value[:, :, start:end])
        return result

    def set_prompt(self, text: str) -> None:
        """Read the shared instructions once; every request continues from them."""
        self._prompt_tokens = self.tokens(text)
        self._safely(self._read_prompt)

    def _read_prompt(self) -> None:
        self._prompt = self._new_memory()
        if self._prompt_tokens:
            _, self._prompt = self._step(self._prompt, self._prompt_tokens, 0)

    def reply(self, text: str, limit: int) -> str:
        return self._safely(lambda: self._reply(text, limit))

    def _reply(self, text: str, limit: int) -> str:
        """Write the answer to a request.

        A corrected sentence is mostly the same as the original, so the next words are guessed
        from it and checked together, which is faster than one by one. Only words the model
        would have chosen itself are kept, so the guesses never change the answer.
        """
        source = self.tokens(text)
        guesses = GUESS_GPU if self.on_gpu else GUESS_CPU
        memory, position = self._prompt, len(self._prompt_tokens)
        pending = self.tokens(ask(text))  # tokens the memory does not contain yet
        # Most of the time goes into starting, so check the whole sentence at once while at it.
        # If there is nothing to fix, that one step is all it takes.
        guess = self._unchanged(text)
        scores, after = self._step(memory, pending + guess, position, keep=len(guess) + 1, history=True)
        written, right = _accept(guess, scores)
        written = self._until_stop(written)
        if written[-1] not in self._stop:
            memory = self._rewind(after, len(guess) - right)
            position += len(pending) + right
        pending, place = written[-1:], 0
        while written[-1] not in self._stop and len(written) < limit:
            place = _find(source, written, place)
            guess = source[place : place + max(0, guesses + 1 - len(pending))] if place else []
            scores, after = self._step(memory, pending + guess, position, keep=len(guess) + 1)
            new, right = _accept(guess, scores)
            written += self._until_stop(new)
            if right == len(guess):
                memory, position, pending = after, position + len(pending) + len(guess), [new[-1]]
            else:
                pending = pending + new  # the new memory contains a wrong guess, so keep the old one
        written = written[:limit]
        if written[-1] in self._stop:
            written.pop()
        return self._tokenizer.decode(written).strip()

    def _until_stop(self, tokens: list[int]) -> list[int]:
        return tokens[: next((i + 1 for i, token in enumerate(tokens) if token in self._stop), len(tokens))]

    def _unchanged(self, text: str) -> list[int]:
        """The answer if there is nothing to fix except the capital and the full stop."""
        text = text[:1].upper() + text[1:]
        return self.tokens(text if text[-1:] in ".!?" else text + ".") + [self._tokenizer.token_to_id(_STOP[0])]

    def likelihood(self, text: str) -> float:
        """Log-probability of a text on its own, for comparing similar sentences."""
        return self._safely(lambda: self._likelihood(text))

    def _likelihood(self, text: str) -> float:
        tokens = [self._tokenizer.token_to_id(START), *self.tokens(text)]
        scores, _ = self._step(self._new_memory(), tokens, 0, keep=len(tokens))
        scores = scores[-len(tokens) : -1].astype(np.float64)
        scores -= scores.max(axis=1, keepdims=True)
        chances = scores - np.log(np.exp(scores).sum(axis=1, keepdims=True))
        return float(chances[np.arange(len(tokens) - 1), tokens[1:]].sum())
