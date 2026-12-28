"""The updater must install only what GitHub published, and never lose the working copy."""

from __future__ import annotations

import hashlib
import io
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import build_exe
import updater_app as u

NEW = b"new program" * 1000


def _answer(**changes) -> dict:
    asset = {
        "name": "MedDictate.exe",
        "size": len(NEW),
        "digest": "sha256:" + hashlib.sha256(NEW).hexdigest(),
        "browser_download_url": u.DOWNLOAD_PREFIX + "v0.7.0/MedDictate.exe",
    }
    return {"tag_name": "v0.7.0", "assets": [{"name": "MedDictateUpdater.exe"}, {**asset, **changes}]}


def _serve(monkeypatch, body: bytes) -> None:
    monkeypatch.setattr(u, "_open", lambda url, timeout: io.BytesIO(body))


def test_release_is_read() -> None:
    release = u.parse_release(_answer())
    assert release.version == (0, 7, 0) and release.size == len(NEW)


@pytest.mark.parametrize(
    "changes",
    [{"digest": None}, {"digest": "md5:abc"}, {"name": "Other.exe"},
     {"browser_download_url": "https://example.com/MedDictate.exe"},
     {"browser_download_url": "http://github.com/kavinvijay2012/meddictate/releases/download/v0.7.0/MedDictate.exe"}],
)
def test_release_that_cannot_be_checked_is_refused(changes) -> None:
    with pytest.raises(u.UpdateError):
        u.parse_release(_answer(**changes))


def test_good_download_is_kept(monkeypatch, tmp_path) -> None:
    _serve(monkeypatch, NEW)
    seen = []
    u.download(u.parse_release(_answer()), tmp_path / "x.new", seen.append)
    assert (tmp_path / "x.new").read_bytes() == NEW and seen[-1] == 100


@pytest.mark.parametrize("body", [NEW[:-1], NEW + b"!", b"X" + NEW[1:], b""])
def test_damaged_download_is_deleted(monkeypatch, tmp_path, body) -> None:
    _serve(monkeypatch, body)
    with pytest.raises(u.UpdateError):
        u.download(u.parse_release(_answer()), tmp_path / "x.new")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("error", [urllib.error.URLError("offline"), TimeoutError(),
                                   urllib.error.HTTPError("", 403, "", None, None), urllib.error.HTTPError("", 500, "", None, None)])
def test_no_connection_gives_advice(monkeypatch, error) -> None:
    def _fail(url, timeout):
        raise error

    monkeypatch.setattr(u, "_open", _fail)
    with pytest.raises(u.UpdateError, match="again"):
        u.latest_release()


def test_swap_keeps_the_old_copy(tmp_path) -> None:
    exe, new = tmp_path / "MedDictate.exe", tmp_path / "MedDictate.exe.new"
    exe.write_bytes(b"old"), new.write_bytes(NEW)
    u.swap(new, exe)
    assert exe.read_bytes() == NEW and (tmp_path / "MedDictate.exe.bak").read_bytes() == b"old" and not new.exists()


def test_failed_swap_puts_the_old_copy_back(tmp_path) -> None:
    exe = tmp_path / "MedDictate.exe"
    exe.write_bytes(b"old")
    with pytest.raises(u.UpdateError, match="still in place"):
        u.swap(tmp_path / "missing.new", exe, wait=0)
    assert exe.read_bytes() == b"old"


def test_locked_file_leaves_the_old_copy(tmp_path) -> None:
    exe, new = tmp_path / "MedDictate.exe", tmp_path / "MedDictate.exe.new"
    exe.write_bytes(b"old"), new.write_bytes(NEW)
    with new.open("rb"), pytest.raises(u.UpdateError):  # Windows refuses to rename an open file
        u.swap(new, exe, wait=0)
    assert exe.read_bytes() == b"old"


def test_only_copies_of_this_exact_file_are_closed(tmp_path) -> None:
    import shutil

    system = Path(r"C:\Windows\System32\PING.EXE")
    mine, other = tmp_path / "a" / "MedDictate.exe", tmp_path / "b" / "MedDictate.exe"
    started = []
    for exe in (mine, other):
        exe.parent.mkdir()
        shutil.copy(system, exe)
        started.append(subprocess.Popen([exe, "-n", "60", "127.0.0.1"], stdout=subprocess.DEVNULL))
    try:
        assert u.running_copies(mine) == [started[0].pid]
        u.close_copies(mine)
        started[0].wait(10)
        assert started[1].poll() is None and u.running_copies(mine) == []
    finally:
        for process in started:
            process.kill()
            process.wait()


def test_version_stamp() -> None:
    from meddictate import __version__

    assert build_exe.app_version() == __version__
    assert u.installed_version(Path(r"C:\Windows\System32\PING.EXE"))[0] >= 10
    assert u.installed_version(Path(__file__)) is None
