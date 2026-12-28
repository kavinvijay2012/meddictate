import pytest


@pytest.fixture(autouse=True)
def _no_personal_voice_profile(monkeypatch, tmp_path):
    """Tests must neither use nor overwrite the voice setup saved on this PC."""
    monkeypatch.setenv("MEDDICTATE_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setenv("MEDDICTATE_VOICE_PROFILE", str(tmp_path / "voice_profile.json"))
