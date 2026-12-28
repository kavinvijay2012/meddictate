"""Tests for the startup check that prevents two copies fighting over one port."""

from __future__ import annotations

import socket

import pytest

from meddictate import cli


def test_second_copy_stops_with_a_clear_message(monkeypatch) -> None:
    with socket.socket() as first_copy:
        first_copy.bind(("0.0.0.0", 0))
        first_copy.listen()
        port = first_copy.getsockname()[1]
        assert not cli.port_is_free("0.0.0.0", port)

        monkeypatch.setattr("sys.argv", ["meddictate", "--headless", "--port", str(port)])
        with pytest.raises(SystemExit, match="already in use"):
            cli.main()

    assert cli.port_is_free("0.0.0.0", port)
