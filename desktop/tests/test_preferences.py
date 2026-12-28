"""Choices made in the window are remembered between starts."""

from __future__ import annotations

import os
from pathlib import Path

from meddictate import cli, preferences


def _started_with(monkeypatch, *args):
    seen = {}

    def stop(settings, pairing):
        seen["settings"] = settings
        raise SystemExit

    monkeypatch.setattr("sys.argv", ["meddictate", "--headless", "--no-tls", *args])
    monkeypatch.setattr(cli, "port_is_free", lambda *_: True)
    monkeypatch.setattr(cli, "DictationServer", stop)
    try:
        cli.main()
    except SystemExit:
        pass
    return seen["settings"]


def test_new_users_start_with_the_new_features(monkeypatch) -> None:
    settings = _started_with(monkeypatch)
    assert (settings.model_name_or_path, settings.specialty) == ("cohere-nano", "general")
    assert settings.auto_clean and settings.mark_unclear


def test_choices_are_remembered_and_flags_win(monkeypatch) -> None:
    preferences.save(specialty="endocrinology", model="parakeet-v2")
    preferences.save(auto_grammar=False)
    settings = _started_with(monkeypatch)
    assert (settings.model_name_or_path, settings.specialty, settings.auto_clean) == ("parakeet-v2", "endocrinology", False)
    assert _started_with(monkeypatch, "--specialty", "cardiology").specialty == "cardiology"


def test_damaged_or_unknown_settings_are_ignored() -> None:
    path = Path(os.environ["MEDDICTATE_SETTINGS"])
    for text in ("{oops", "[]", '{"model": "gone", "specialty": ["x"], "auto_grammar": "yes"}'):
        path.write_text(text, encoding="utf-8")
        assert preferences.load() == {}
