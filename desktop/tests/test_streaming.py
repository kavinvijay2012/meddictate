"""Tests for where the live chunker cuts phrases and what happens to the audio."""

from __future__ import annotations

import numpy as np
import pytest

from meddictate.streaming import ContinuousSpeechChunker

RATE = 16000


def _sound(seconds: float, level: float = 0.08, seed: int = 0) -> bytes:
    noise = np.random.default_rng(seed).normal(0, level * 32767, round(RATE * seconds))
    return np.clip(noise, -32768, 32767).astype(np.int16).tobytes()


def _quiet(seconds: float) -> bytes:
    return _sound(seconds, level=0.001, seed=1)


def _run(pcm: bytes, message_bytes: int = 682) -> tuple[list[bytes], bytes | None]:
    chunker = ContinuousSpeechChunker()
    phrases: list[bytes] = []
    for i in range(0, len(pcm), message_bytes):
        phrases += chunker.feed(pcm[i : i + message_bytes])
    return phrases, chunker.flush()


def test_nonstop_speech_keeps_every_sample_exactly_once() -> None:
    pcm = _sound(13.0)
    phrases, tail = _run(pcm)
    assert len(phrases) >= 2
    assert max(map(len, phrases)) <= 5.0 * RATE * 2
    assert b"".join(phrases) + (tail or b"") == pcm


def test_nonstop_speech_is_cut_at_the_quietest_moment() -> None:
    # A 0.1s dip between words at 4.0s, too short to count as a pause
    pcm = _sound(4.0) + _sound(0.1, level=0.02) + _sound(2.0)
    phrases, tail = _run(pcm)
    assert len(phrases) == 1
    assert 4.0 <= len(phrases[0]) / (RATE * 2) <= 4.1
    assert phrases[0] + tail == pcm


def test_brief_closure_inside_a_word_does_not_end_the_phrase() -> None:
    pcm = _sound(1.7) + _quiet(0.12) + _sound(1.7)
    phrases, tail = _run(pcm)
    assert phrases == []
    assert tail == pcm


def test_natural_pause_ends_the_phrase_without_losing_speech() -> None:
    first, second = _sound(1.5), _sound(1.5, seed=2)
    phrases, tail = _run(first + _quiet(0.3) + second)
    assert len(phrases) == 1
    assert phrases[0].startswith(first)
    assert tail.endswith(second)


@pytest.mark.parametrize("seconds", [0.1, 0.2])
def test_short_word_is_sent_after_a_pause_and_on_stop(seconds: float) -> None:
    word = _sound(seconds)
    phrases, _ = _run(_quiet(0.5) + word + _quiet(1.0))
    assert len(phrases) == 1 and word in phrases[0]

    phrases, tail = _run(_quiet(0.5) + word)
    assert phrases == [] and tail.endswith(word)


def test_click_and_silence_produce_nothing() -> None:
    assert _run(_quiet(1.0) + _sound(0.02) + _quiet(10.0)) == ([], None)


def test_cuts_do_not_depend_on_network_message_size() -> None:
    pcm = _sound(6.0) + _quiet(0.4) + _sound(1.0) + _quiet(0.5)
    assert _run(pcm, 682) == _run(pcm, 4096) == _run(pcm, len(pcm)) == _run(pcm, 333)


@pytest.mark.parametrize("speech", [0.4, 0.9, 1.5, 3.0])
def test_likely_phrase_is_exactly_what_is_sent_later(speech) -> None:
    chunker = ContinuousSpeechChunker()
    pcm = _quiet(0.3) + _sound(speech) + _quiet(0.5)
    guessed_at, guess = None, None
    for offset in range(0, len(pcm), 640):
        sent = chunker.feed(pcm[offset : offset + 640])
        if likely := chunker.likely_phrase():
            assert guess is None, "given once"
            guessed_at, guess = offset, likely
        if sent:
            assert sent == [guess]
            assert (offset - guessed_at) / 32000 >= 0.09
            return
    raise AssertionError("no phrase was sent")


def test_likely_phrase_is_withdrawn_when_speech_goes_on() -> None:
    chunker = ContinuousSpeechChunker()
    assert chunker.feed(_sound(1.5) + _quiet(0.16) + _sound(0.1)) == []
    assert chunker.likely_phrase() is None
