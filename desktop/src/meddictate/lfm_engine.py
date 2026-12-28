"""Run LiquidAI's LFM3 1.7B text model on the CPU with ONNX Runtime."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

START = "<|startoftext|>"
_STOP = ("<|im_end|>", "</think>")


def turn(role: str, text: str) -> str:
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"


def ask(text: str) -> str:
    """A request with the model's thinking step switched off."""
    return turn("user", text) + "<|im_start|>assistant\n<think></think>"


class LfmModel:
    def __init__(self, folder: Path, threads: int = 6) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(
            str(folder / "model_q4.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._outputs = [o.name for o in self._session.get_outputs()]
        self._memory_shapes = {
            i.name: [1, *(d if isinstance(d, int) else 0 for d in i.shape[1:])]
            for i in self._session.get_inputs()
            if i.name.startswith("past_")
        }
        self._stop = {self._tokenizer.token_to_id(t) for t in _STOP}
        self._prompt = self._new_memory()
        self._prompt_length = 0

    def _new_memory(self) -> dict[str, np.ndarray]:
        return {name: np.zeros(shape, np.float32) for name, shape in self._memory_shapes.items()}

    def tokens(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=False).ids

    def _step(self, memory: dict, tokens: list[int], position: int, keep: int = 1) -> tuple[np.ndarray, dict]:
        """Read tokens; return scores for the last `keep` of them and the new memory."""
        end = position + len(tokens)
        values = self._session.run(
            None,
            {
                **memory,
                "input_ids": np.array([tokens], np.int64),
                "attention_mask": np.ones((1, end), np.int64),
                "position_ids": np.arange(position, end, dtype=np.int64)[None],
                "logits_to_keep": np.array([keep], np.int64),
            },
        )
        outputs = dict(zip(self._outputs, values))
        renamed = {
            name: outputs[name.replace("past_key_values.", "present.").replace("past_conv.", "present_conv.")]
            for name in memory
        }
        return outputs["logits"][0], renamed

    def set_prompt(self, text: str) -> None:
        """Read the shared instructions once; every request continues from them."""
        tokens = self.tokens(text)
        _, self._prompt = self._step(self._new_memory(), tokens, 0)
        self._prompt_length = len(tokens)

    def reply(self, text: str, limit: int) -> str:
        tokens = self.tokens(ask(text))
        scores, memory = self._step(self._prompt, tokens, self._prompt_length)
        position = self._prompt_length + len(tokens)
        written: list[int] = []
        while len(written) < limit:
            token = int(scores[-1].argmax())
            if token in self._stop:
                break
            written.append(token)
            scores, memory = self._step(memory, [token], position)
            position += 1
        return self._tokenizer.decode(written).strip()

    def likelihood(self, text: str) -> float:
        """Log-probability of a text on its own, for comparing similar sentences."""
        tokens = [self._tokenizer.token_to_id(START), *self.tokens(text)]
        scores, _ = self._step(self._new_memory(), tokens, 0, keep=len(tokens))
        scores = scores[-len(tokens) : -1].astype(np.float64)
        scores -= scores.max(axis=1, keepdims=True)
        chances = scores - np.log(np.exp(scores).sum(axis=1, keepdims=True))
        return float(chances[np.arange(len(tokens) - 1), tokens[1:]].sum())
