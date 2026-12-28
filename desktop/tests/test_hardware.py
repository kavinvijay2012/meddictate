"""Choosing the processor or the graphics card by timing both."""

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from meddictate import cohere_engine, hardware
from meddictate.asr_engine import LocalMedicalASR
from meddictate.config import Settings
from meddictate.lfm_engine import LfmModel, ask

LOUD = (np.ones(16000) * 5000).astype(np.int16).tobytes()


class Pc:
    """A pretend PC on which a model takes the given seconds on each device."""

    def __init__(self, cpu: float, gpu: float, gpu_result="text", gpu_error: Exception | None = None) -> None:
        self.seconds = {False: cpu, True: gpu}
        self.gpu_result, self.gpu_error = gpu_result, gpu_error
        self.built: list[bool] = []

    def build(self, on_gpu: bool) -> bool:
        self.built.append(on_gpu)
        if on_gpu and self.gpu_error:
            raise self.gpu_error
        return on_gpu

    def run(self, on_gpu: bool) -> str:
        time.sleep(self.seconds[on_gpu])
        return self.gpu_result if on_gpu else "text"

    def load(self, wanted: str = "auto") -> bool:
        engine, on_gpu = hardware.fastest("speech:x", wanted, self.build, self.run)
        assert engine == on_gpu
        return on_gpu


@pytest.fixture
def card(monkeypatch):
    monkeypatch.setattr(hardware, "gpu", lambda: hardware.Gpu("Test Card"))


def test_the_faster_one_is_used(card) -> None:
    assert Pc(cpu=0.03, gpu=0.002).load() is True
    hardware.forget_results()
    assert Pc(cpu=0.002, gpu=0.03).load() is False


def test_result_is_remembered_and_explained(card) -> None:
    Pc(cpu=0.03, gpu=0.002).load()
    again = Pc(cpu=0.002, gpu=0.03)  # would lose now, but it is not tested again
    assert again.load() is True and again.built == [True]
    assert hardware.explain("speech:x").startswith("processor ")
    assert hardware.explain("speech:other") == ""


def test_new_hardware_is_tested_again(card, monkeypatch) -> None:
    Pc(cpu=0.03, gpu=0.002).load()
    monkeypatch.setattr(hardware, "gpu", lambda: hardware.Gpu("Slower Card"))
    assert Pc(cpu=0.002, gpu=0.03).load() is False


def test_no_card_or_processor_wanted_skips_the_test(monkeypatch) -> None:
    pc = Pc(cpu=0.03, gpu=0.002)
    assert pc.load() is False and pc.built == [False]
    monkeypatch.setattr(hardware, "gpu", lambda: hardware.Gpu("Test Card"))
    assert pc.load("cpu") is False and pc.built == [False, False]
    assert pc.load("gpu") is True and hardware.explain("speech:x") == ""


def test_card_with_wrong_results_or_errors_is_not_used(card) -> None:
    assert Pc(cpu=0.03, gpu=0.002, gpu_result="garbage").load() is False
    hardware.forget_results()
    broken = Pc(cpu=0.03, gpu=0.002, gpu_error=RuntimeError("out of memory"))
    assert broken.load() is False
    assert broken.load("gpu") is False


def test_card_that_crashes_the_app_is_given_up(card) -> None:
    class Crash(BaseException):
        pass

    crashing = Pc(cpu=0.002, gpu=0.001, gpu_error=Crash())
    for _ in range(hardware.MAX_CRASHES):
        with pytest.raises(Crash):
            crashing.load()
    assert crashing.load() is False


@pytest.mark.parametrize("content", ["not json", "[]", '{"computer": 1}', '{"models": {"speech:x": 3}}'])
def test_damaged_results_file_is_ignored(card, content) -> None:
    hardware._path().write_text(content, encoding="utf-8")
    assert Pc(cpu=0.03, gpu=0.002).load() is True
    assert json.loads(hardware._path().read_text(encoding="utf-8"))["models"]["speech:x"]["use_gpu"] is True


def test_cohere_results_may_differ_only_by_rounding() -> None:
    a = [np.random.default_rng(1).standard_normal((1, 20, 8), dtype=np.float32)]
    assert cohere_engine.CohereNano.same_result(a, [a[0] + 1e-4])
    assert not cohere_engine.CohereNano.same_result(a, [a[0][:, ::-1]])
    assert not cohere_engine.CohereNano.same_result(a, [np.full_like(a[0], np.nan)])


def test_phrase_survives_a_card_that_stops_working(card, monkeypatch) -> None:
    class Fake:
        def __init__(self, folder, threads, on_gpu=False) -> None:
            self.on_gpu = on_gpu

        def speed_sample(self):
            return []

        same_result = None

        def recognize_with_doubts(self, audio, vocabulary=None):
            if self.on_gpu:
                raise RuntimeError("device lost")
            return "No fever.", []

    monkeypatch.setattr(cohere_engine, "ensure_model", lambda models_dir: models_dir)
    monkeypatch.setattr(cohere_engine, "CohereNano", Fake)
    asr = LocalMedicalASR(Settings(device="gpu"))
    asr.load("cohere-nano")
    assert asr.status_info["device"] == "gpu"
    assert asr.transcribe_pcm16(LOUD).text == "No fever."
    assert asr.status_info["device"] == "cpu"


class Copier(LfmModel):
    """A pretend grammar model that always writes `answer`, with letters as tokens."""

    def __init__(self, answer: str, on_gpu: bool = False) -> None:
        self.answer, self.on_gpu, self.calls = answer + "$", on_gpu, 0
        self._lock, self._stop, self._prompt_tokens = threading.Lock(), {ord("$")}, [1, 2, 3]
        self._tokenizer = SimpleNamespace(
            decode=lambda tokens: "".join(map(chr, tokens)), token_to_id=lambda _: ord("$")
        )
        self._read_prompt()

    def _open(self):
        return None

    def _new_memory(self):
        return []

    def tokens(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def _rewind(self, memory, drop):
        return memory[: len(memory) - drop]

    def _step(self, memory, tokens, position, keep=1, history=False):
        assert len(memory) == position, "the memory holds something else than was said"
        self.calls += 1
        start = len(self._prompt_tokens) + len(ask(self.request)) if position else 0
        seen = [*memory, *tokens]
        scores = np.zeros((keep, 128))
        for row in range(keep):
            length = len(seen) - keep + 1 + row
            written = "".join(map(chr, seen[start:length])) if position else ""
            # After a wrong token the real model would go on differently, so must this one
            right = self.answer.startswith(written)
            scores[row, ord(self.answer[len(written)]) if right and len(written) < len(self.answer) else 7] = 1
        return scores, seen

    def fix(self, request: str, limit: int = 200) -> str:
        self.request, self.calls = request, 0
        return self.reply(request, limit)


@pytest.mark.parametrize("on_gpu", [False, True])
@pytest.mark.parametrize(
    "request_, answer",
    [
        ("no fever today", "no fever today"),
        ("she have pain", "She has pain."),
        ("pain in in the knee", "pain in the knee"),
        ("aaaa", "aaaaaaaa"),
        ("abc", "xyz"),
        ("abc", ""),
    ],
)
def test_guessing_ahead_never_changes_the_answer(on_gpu, request_, answer) -> None:
    assert Copier(answer, on_gpu).fix(request_) == answer
    assert Copier(answer, on_gpu).fix(request_, limit=4) == answer[:4].strip()


def test_guessing_ahead_saves_steps() -> None:
    unchanged = Copier("No fever today.")
    unchanged.fix("no fever today")
    assert unchanged.calls == 1
    corrected = Copier("She has pain in the knee.")
    corrected.fix("she have pain in the knee")
    assert corrected.calls <= 9  # 26 without guessing


def test_memory_can_go_back_to_before_a_wrong_guess() -> None:
    model = LfmModel.__new__(LfmModel)
    model._memory_shapes = {"past_conv.0": [1, 2, 7], "past_key_values.2.key": [1, 4, 0, 8]}
    numbers = np.arange(20, dtype=np.float32)
    memory = {
        "past_conv.0": np.broadcast_to(numbers, (1, 2, 20)),
        "past_key_values.2.key": np.broadcast_to(numbers[:, None], (1, 4, 20, 8)),
    }
    back = model._rewind(memory, drop=3)
    assert back["past_conv.0"][0, 0].tolist() == list(range(10, 17))
    assert back["past_key_values.2.key"][0, 0, :, 0].tolist() == list(range(17))


def test_grammar_model_moves_to_the_processor_when_the_card_stops() -> None:
    model = Copier("No fever.", on_gpu=True)
    works = model._step

    def step(*args, **kwargs):
        if model.on_gpu:
            raise RuntimeError("device lost")
        return works(*args, **kwargs)

    model._step = step
    assert model.fix("no fever") == "No fever." and model.on_gpu is False

    def always_broken(*_, **__):
        raise RuntimeError("broken")

    model._step = always_broken
    with pytest.raises(RuntimeError):
        model.fix("no fever")
