"""The phone page must never give the pairing code to someone who does not have it."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from meddictate.config import Settings
from meddictate.pairing import PairingSession
from meddictate.server import DictationServer

CODE = "the-real-code"


def _open(path: str, host: str):
    server = DictationServer(Settings(), PairingSession("127.0.0.1", 8765, CODE))
    return TestClient(server.app, client=(host, 5000)).get(path)


@pytest.mark.parametrize("path", ["/phone", "/test", "/phone?token=", "/phone?token=wrong", "/phone?token=\u00e9"])
def test_others_on_the_wifi_get_nothing(path) -> None:
    page = _open(path, "192.0.2.7")
    assert page.status_code == 403 and CODE not in page.text


def test_the_scanned_link_and_this_pc_work() -> None:
    assert CODE in _open(f"/phone?token={CODE}", "192.0.2.7").text
    assert CODE in _open("/test", "127.0.0.1").text
    assert _open("/phone?token=wrong", "127.0.0.1").status_code == 403
