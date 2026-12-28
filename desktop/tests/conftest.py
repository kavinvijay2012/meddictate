import pytest

from meddictate import hardware


@pytest.fixture(autouse=True)
def _no_personal_voice_profile(monkeypatch, tmp_path):
    """Tests must neither use nor overwrite the voice setup saved on this PC."""
    monkeypatch.setenv("MEDDICTATE_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setenv("MEDDICTATE_SPEED_TEST", str(tmp_path / "speed_test.json"))
    monkeypatch.setattr(hardware, "gpu", lambda: None)
    monkeypatch.setenv("MEDDICTATE_VOICE_PROFILE", str(tmp_path / "voice_profile.json"))
